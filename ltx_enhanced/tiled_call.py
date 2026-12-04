"""Evaluate one model call tile by tile and blend the x0 predictions (no ComfyUI import).

This is the body of the APPLY_MODEL wrapper (docs/design/architecture.md, "LTXE Tiled Model"). The architecture
follows the behaviour described in docs/re-notes/ltx2-official-tiled-diffusion.md: the sampler keeps one
full-canvas latent and its own loop; each model call is split into spatial tiles, each tile's denoised (x0)
prediction is blended with trapezoid weights, audio (when the latent is a packed audio-video latent) is shared by
every tile and averaged. Guide frames (IC-LoRA / LTXV Add Guide) are latent frames appended to the video at canvas
resolution, so they are cropped with the tile; their per-token pixel coordinates (``keyframe_idxs``) are cropped to the
same cells and shifted to the tile's origin, and each guide's bookkeeping (``guide_attention_entries``,
``generated_keyframes``) is rewritten for the tile's grid (behaviour of core's LTX model: comfy/ldm/lightricks/model.py
``_process_input``; see docs/re-notes/README.md).

The caller passes ``executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs) -> x0`` (ComfyUI
core's next APPLY_MODEL executor) and the keyword arguments core hands to the model.
"""
from __future__ import annotations

import gc
import logging
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch

from .blend import TileAccumulator
from .tiles import TilePlan, plan_tiles

LOG = logging.getLogger("ltx_enhanced")
OOM_ACTIONS = ("shrink tiles", "stop")

# Keyword arguments the LTX models receive at apply_model (comfy/model_base.py LTXV / LTXAV extra_conds).
SHARED_KEYS = frozenset({"frame_rate", "attention_mask", "audio_denoise_mask", "ref_audio"})
CROPPED_KEYS = frozenset({"denoise_mask"})
PACKING_KEY = "latent_shapes"
GUIDE_KEYS = ("keyframe_idxs", "guide_attention_entries", "generated_keyframes")


class TilingUnsupported(ValueError):
    """Raised with a plain-English reason when a call cannot be tiled safely."""


class TilingOutOfMemory(RuntimeError):
    """Raised when a tile still runs out of memory at the smallest allowed tile size."""


def is_oom(exc: BaseException) -> bool:
    """True for a GPU or CPU out-of-memory failure, whatever the torch version calls it."""
    for name in ("OutOfMemoryError",):
        for mod in (torch, getattr(torch, "cuda", None)):
            cls = getattr(mod, name, None) if mod is not None else None
            if isinstance(cls, type) and isinstance(exc, cls):
                return True
    text = str(exc).lower()
    return "out of memory" in text or "not enough memory" in text or "allocation on device" in text


def _default_free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class TileSettings:
    tile_w: int                 # latent cells
    tile_h: int
    min_overlap: int | None = None
    weight: str = "trapezoid"
    var: float = 0.05
    floor: float = 0.0
    spatial: int = 32           # pixels per latent cell: shifts guide coordinates and crops pixel masks
    on_oom: str = "shrink tiles"    # or "stop"
    min_tile: int = 4           # cells: the smallest tile side out-of-memory recovery may reach
    max_retries: int = 6


def disabled() -> bool:
    """LTXE_DISABLE_TILING (set, not "0") wins; else the C2C setting c2c.ltxe.tiling.enabled (L3.02) when the pack
    is loaded as a package (the planning core itself stays free of ComfyUI: the reader is outside ltx_enhanced/)."""
    raw = os.environ.get("LTXE_DISABLE_TILING", "")
    if raw != "":
        return raw.strip() not in ("", "0")
    try:
        from .._c2c_saved_setting import get as _c2c_setting
    except ImportError:          # ltx_enhanced imported on its own (tests, benchmarks): no saved settings
        return False
    return not bool(_c2c_setting("c2c.ltxe.tiling.enabled", True))


def pack(tensors: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Size]]:
    """Flatten [B, ...] tensors into one [B, 1, N] latent (the packed audio-video layout)."""
    shapes = [t.shape for t in tensors]
    return torch.cat([t.reshape(t.shape[0], 1, -1) for t in tensors], dim=-1), shapes


def unpack(packed: torch.Tensor, shapes: list) -> list[torch.Tensor]:
    out, rest = [], packed
    for s in shapes:
        n = math.prod(s[1:])
        out.append(rest[:, :, :n].reshape([rest.shape[0]] + list(s)[1:]))
        rest = rest[:, :, n:]
    return out


def _has_guides(kwargs: dict) -> bool:
    kf = kwargs.get("keyframe_idxs")
    if torch.is_tensor(kf) and kf.ndim >= 3 and kf.shape[2] > 0:
        return True
    return bool(kwargs.get("guide_attention_entries")) or kwargs.get("generated_keyframes") is not None


def _check_kwargs(kwargs: dict, c_concat, control) -> None:
    if control is not None:
        raise TilingUnsupported("LTXE Tiled Model cannot tile a ControlNet; remove the ControlNet or disable tiling.")
    if c_concat is not None:
        raise TilingUnsupported("LTXE Tiled Model cannot tile concat conditioning (c_concat) yet.")
    unknown = [k for k in kwargs if k not in SHARED_KEYS | CROPPED_KEYS | {PACKING_KEY, *GUIDE_KEYS}]
    if unknown:
        raise TilingUnsupported(
            f"LTXE Tiled Model got model inputs it does not know how to tile: {', '.join(sorted(unknown))}. "
            "Tiling them blindly could feed whole-frame data into one tile, so it stops here. Disable tiling, or "
            "report the node that adds them.")


def _tile_guides(kwargs: dict, ys: slice, xs: slice, h: int, w: int, spatial: int) -> dict:
    """Guide bookkeeping for one tile. Returns only the keys that change."""
    out: dict = {}
    th, tw = ys.stop - ys.start, xs.stop - xs.start
    kf = kwargs.get("keyframe_idxs")
    entries = kwargs.get("guide_attention_entries")
    if torch.is_tensor(kf) and kf.ndim == 4 and kf.shape[2] > 0:
        b, axes, n, two = kf.shape
        if axes != 3 or two != 2:
            raise TilingUnsupported(f"LTXE Tiled Model does not recognise guide coordinates of shape {tuple(kf.shape)}.")
        if entries:
            blocks = []
            for e in entries:
                f, gh, gw = (int(v) for v in e["latent_shape"])
                if (gh, gw) != (h, w):
                    raise TilingUnsupported(
                        f"A guide is encoded on a {gw}x{gh} latent grid but the video is {w}x{h}. Downscaled guides "
                        "cannot be tiled yet; attach the guide at full size (downscale factor 1) or disable tiling.")
                blocks.append(f)
        else:
            if n % (h * w):
                raise TilingUnsupported(f"The guide tokens ({n}) are not whole frames of the {w}x{h} latent grid, "
                                        "so they cannot be cut into tiles.")
            blocks = [n // (h * w)]
        if sum(f * h * w for f in blocks) != n:
            raise TilingUnsupported("The guide entries do not add up to the guide tokens; the conditioning is "
                                    "inconsistent, so it cannot be tiled.")
        pieces, tok = [], 0
        for f in blocks:
            blk = kf[:, :, tok:tok + f * h * w, :].reshape(b, 3, f, h, w, 2)[:, :, :, ys, xs, :].clone()
            blk[:, 1] -= ys.start * spatial          # rows: pixel coordinates relative to the tile
            blk[:, 2] -= xs.start * spatial          # columns
            pieces.append(blk.reshape(b, 3, f * th * tw, 2))
            tok += f * h * w
        out["keyframe_idxs"] = torch.cat(pieces, dim=2)
    if entries:
        new_entries = []
        for e in entries:
            f = int(e["latent_shape"][0])
            ne = dict(e)
            ne["latent_shape"] = [f, th, tw]
            ne["pre_filter_count"] = f * th * tw
            pm = e.get("pixel_mask")
            if pm is not None:
                if tuple(pm.shape[-2:]) != (h * spatial, w * spatial):
                    raise TilingUnsupported(f"A guide's attention mask is {pm.shape[-1]}x{pm.shape[-2]} px but the "
                                            f"video is {w * spatial}x{h * spatial} px; it cannot be tiled.")
                ne["pixel_mask"] = pm[..., ys.start * spatial:ys.stop * spatial, xs.start * spatial:xs.stop * spatial]
            new_entries.append(ne)
        out["guide_attention_entries"] = new_entries
    gk = kwargs.get("generated_keyframes")
    if gk is not None:
        if int(gk.get("tokens_per_frame", -1)) != h * w:
            raise TilingUnsupported("The generated keyframes were recorded for a different latent size than the one "
                                    "being sampled, so they cannot be tiled.")
        out["generated_keyframes"] = {**gk, "tokens_per_frame": th * tw}
    return out


def _crop(name: str, t: Any, ys: slice, xs: slice, h: int, w: int) -> Any:
    """Crop a per-cell model input to the tile; refuse one whose grid does not match the latent."""
    if t is None:
        return None
    if torch.is_tensor(t) and t.ndim >= 2 and tuple(t.shape[-2:]) == (h, w):
        return t[..., ys, xs]
    if torch.is_tensor(t) and t.ndim >= 2 and tuple(t.shape[-2:]) == (1, 1):
        return t                                   # broadcast over the frame: the same for every tile
    shape = tuple(t.shape) if torch.is_tensor(t) else type(t).__name__
    raise TilingUnsupported(f"LTXE Tiled Model cannot tile '{name}': its shape {shape} does not match the "
                            f"latent grid {h}x{w}.")


class TiledCall:
    """Holds the settings and a small plan cache; ``__call__`` runs one tiled model evaluation."""

    def __init__(self, settings: TileSettings, free_memory: Callable[[], None] | None = None):
        self.settings = settings
        self.base_settings = settings   # what the node was set to; an out-of-memory shrink lasts one run only
        self._plans: dict[tuple[int, int], TilePlan] = {}
        self.calls = 0            # model evaluations made (tiles), for tests and the log line
        self.oom_retries = 0      # out-of-memory recoveries (each one halves the larger tile side)
        self.last_plan: TilePlan | None = None
        self.last_frames = 0      # latent frames of the last call (a temporal context window passes fewer)
        self._free = free_memory or _default_free_memory

    def plan_for(self, h: int, w: int) -> TilePlan:
        p = self._plans.get((h, w))
        if p is None:
            s = self.settings
            p = plan_tiles(h, w, s.tile_h, s.tile_w, s.min_overlap)
            self._plans[(h, w)] = p
        return p

    def start_run(self) -> None:
        """Called at the start of every sampling run (core OUTER_SAMPLE wrapper): a tile size shrunk after an
        out-of-memory error in an earlier run is dropped, so a cached MODEL samples with the node's tile size again."""
        if self.settings != self.base_settings:
            self.settings = self.base_settings
            self._plans.clear()

    def _shrink(self, h: int, w: int) -> bool:
        """Halve the larger tile side (within the canvas and the minimum). False when nothing can shrink."""
        s = self.settings
        th, tw = min(s.tile_h, h), min(s.tile_w, w)
        if max(th, tw) <= s.min_tile:
            return False
        if th >= tw:
            th = max(s.min_tile, th // 2)
        else:
            tw = max(s.min_tile, tw // 2)
        self.settings = replace(s, tile_h=th, tile_w=tw)
        self._plans.clear()
        return True

    def __call__(self, executor: Callable, x: torch.Tensor, t, c_concat=None, c_crossattn=None, control=None,
                 transformer_options: dict | None = None, **kwargs) -> torch.Tensor:
        transformer_options = {} if transformer_options is None else transformer_options
        if disabled():
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

        shapes = kwargs.get(PACKING_KEY)
        packed = shapes is not None and len(shapes) > 1
        if packed:
            parts = unpack(x, shapes)
            video, others = parts[0], parts[1:]
        else:
            video, others = x, []
        if video.ndim != 5:
            raise TilingUnsupported(f"LTXE Tiled Model expects a 5-D video latent [batch, channels, frames, "
                                    f"height, width]; got shape {tuple(video.shape)}.")
        h, w = video.shape[-2:]
        self.last_frames = int(video.shape[2])
        attempt = 0
        while True:
            plan = self.plan_for(h, w)
            self.last_plan = plan
            try:
                if plan.count == 1:
                    self.calls += 1
                    return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
                return self._run_tiles(executor, plan, video, others, packed, h, w, t, c_concat, c_crossattn,
                                       control, transformer_options, kwargs)
            except Exception as exc:  # noqa: BLE001 - only out-of-memory is handled, everything else re-raises
                if not is_oom(exc) or self.settings.on_oom != "shrink tiles":
                    raise
                old = (self.settings.tile_w, self.settings.tile_h)
                exc_text = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
            # outside the except block, so the failed call's tensors can be freed
            self._free()
            attempt += 1
            if attempt > self.settings.max_retries or not self._shrink(h, w):
                raise TilingOutOfMemory(
                    f"Out of memory even with {old[0] * self.settings.spatial}x{old[1] * self.settings.spatial} px tiles "
                    f"({exc_text}). Lower the resolution or the frame count, free GPU memory, or allow smaller tiles.")
            self.oom_retries += 1
            s = self.settings
            LOG.warning("LTXE Tiled Model: out of memory with %dx%d px tiles; retrying with %dx%d px",
                        old[0] * s.spatial, old[1] * s.spatial, s.tile_w * s.spatial, s.tile_h * s.spatial)

    def _run_tiles(self, executor, plan, video, others, packed, h, w, t, c_concat, c_crossattn, control,
                   transformer_options, kwargs):
        _check_kwargs(kwargs, c_concat, control)
        guides = _has_guides(kwargs)

        s = self.settings
        acc = None
        other_sums: list[torch.Tensor] | None = None
        out_dtype = None
        for i, tile in enumerate(plan.tiles):
            ys, xs = tile.slices()
            v_tile = video[..., ys, xs]
            kw = {k: (_crop(k, v, ys, xs, h, w) if k in CROPPED_KEYS else v) for k, v in kwargs.items()}
            if guides:
                kw.update(_tile_guides(kwargs, ys, xs, h, w, s.spatial))
            if packed:
                x_tile, tile_shapes = pack([v_tile, *others])
                kw[PACKING_KEY] = tile_shapes
            else:
                x_tile = v_tile
            opts = dict(transformer_options)
            opts["ltxe_tile"] = (i, plan.count)
            out = executor(x_tile, t, c_concat, c_crossattn, control, opts, **kw)
            self.calls += 1
            out_dtype = out.dtype
            if packed:
                outs = unpack(out, kw[PACKING_KEY])
                v_out, o_outs = outs[0], outs[1:]
            else:
                v_out, o_outs = out, []
            if acc is None:
                acc = TileAccumulator(video.shape[:-2] + (h, w), plan, device=v_out.device, dtype=torch.float32,
                                      kind=s.weight, var=s.var, floor=s.floor)
                other_sums = [torch.zeros_like(o, dtype=torch.float32) for o in o_outs]
            acc.add(tile, v_out)
            for k, o in enumerate(o_outs):
                other_sums[k] += o.to(torch.float32)
        video_x0 = acc.result().to(out_dtype)
        if not packed:
            return video_x0
        others_x0 = [(o / plan.count).to(out_dtype) for o in other_sums]
        return pack([video_x0, *others_x0])[0]
