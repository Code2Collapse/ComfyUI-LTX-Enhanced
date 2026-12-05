"""Pad frames to the model's aligned canvas and crop them back exactly.

Design: docs/design/architecture.md ("Padding rules"). Never stretch, never crop silently: the source is placed in
an aligned canvas, the offsets are recorded, and ``crop_back`` removes exactly what was added, in space and time.
Core's empty latent floors sizes and its VAE encode centre-crops (docs/re-notes/core-ltx-geometry-and-schedule.md);
padding first avoids both.

IMAGE tensors are [F, H, W, C] floats in 0..1 (ComfyUI layout); MASK tensors are [F, H, W].
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .formats import par_text, square_size
from .geometry import LTXV, LatentGeometry

PAD_MODES = ("reflect", "replicate", "constant")
FITS = ("pad", "fit-inside", "crop-to-fill")
PLACEMENTS = ("center", "top-left")
RASTERS = ("working", "delivery", "source")

# Delivered frame size -> name. The sampled canvas is the aligned size (DCP 2K 1920x1088, DCP 4K 4096x2176).
TARGETS = {
    "DCP 2K (1920x1080)": (1920, 1080),
    "DCP 4K (4096x2160)": (4096, 2160),
    "UHD (3840x2160)": (3840, 2160),
    "source size": None,
    "custom": None,
}


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class PadPlan:
    src_w: int
    src_h: int
    src_frames: int
    fit: str
    scale: float            # resize applied to the source before placement (1.0 for fit="pad")
    scaled_w: int
    scaled_h: int
    crop: Box               # part of the scaled source that is kept (whole source unless fit="crop-to-fill")
    deliver_w: int
    deliver_h: int
    sample_w: int
    sample_h: int
    sample_frames: int
    content: Box            # where the kept source sits in the sampled canvas
    delivery: Box           # where the delivered frame sits in the sampled canvas
    mode: str
    value: float
    placement: str
    # L7.116 (appended, defaults = plans made before formats): pixel aspect of the source and of the delivery
    # raster, the delivery raster in its own PAR (0 = deliver_w / deliver_h) and the chosen format's label.
    # deliver_w / deliver_h above are always the square-pixel working size.
    src_par: float = 1.0
    deliver_par: float = 1.0
    coded_w: int = 0
    coded_h: int = 0
    format_name: str = ""
    # L7.116 part 2 (appended, 0 = plans made before handles): quality handles, frames sampled before and after the
    # source (temporal mirror of the clip) and removed again by crop_back.
    head_frames: int = 0
    tail_frames: int = 0

    @property
    def square_src(self) -> tuple[int, int]:
        return square_size(self.src_w, self.src_h, self.src_par)

    @property
    def frames_after(self) -> int:
        """Frames repeated at the end only to reach 8k+1 (after any tail handle)."""
        return self.sample_frames - self.src_frames - self.head_frames - self.tail_frames

    @property
    def pad_left(self) -> int:
        return self.content.x

    @property
    def pad_top(self) -> int:
        return self.content.y

    @property
    def pad_right(self) -> int:
        return self.sample_w - self.content.x - self.content.w

    @property
    def pad_bottom(self) -> int:
        return self.sample_h - self.content.y - self.content.h

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(frames_after=self.frames_after, pad_left=self.pad_left, pad_top=self.pad_top,
                 pad_right=self.pad_right, pad_bottom=self.pad_bottom)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PadPlan":
        keep = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("crop", "content", "delivery"):
            if isinstance(keep.get(k), dict):
                keep[k] = Box(**keep[k])
        return cls(**keep)


def _place(outer: int, inner: int, placement: str) -> int:
    return (outer - inner) // 2 if placement == "center" else 0


def make_plan(src_w: int, src_h: int, src_frames: int, deliver_w: int | None = None, deliver_h: int | None = None,
              fit: str = "pad", mode: str = "reflect", value: float = 0.0, placement: str = "center",
              geometry: LatentGeometry = LTXV, src_par=1.0, deliver_par=1.0, coded_w: int = 0, coded_h: int = 0,
              format_name: str = "", handle_frames: int = 0) -> PadPlan:
    """Plan how a ``src_w`` x ``src_h`` x ``src_frames`` clip goes into the model's aligned canvas.

    ``deliver_w`` / ``deliver_h`` is the frame size that is delivered after crop-back (None = the source size).
    The sampled canvas is that size rounded up to the geometry's alignment, and the frame count is rounded up to
    the next 8k+1.

    ``src_par`` is the pixel aspect of the source: a non-square source is first resampled to square pixels (PAR 2
    doubles the width) and every fit works on that square raster. ``deliver_w`` / ``deliver_h`` are square-pixel
    sizes; ``deliver_par`` / ``coded_w`` / ``coded_h`` / ``format_name`` only record the delivery raster so that
    crop_back can return to it.

    ``handle_frames`` (quality handles) adds that many frames before and after the source (a temporal mirror of the
    clip); the frame count is then rounded up to 8k+1 as before and crop_back removes all of them. 0 = no handles.
    """
    if fit not in FITS:
        raise ValueError(f"fit must be one of {', '.join(FITS)}; got {fit!r}")
    if mode not in PAD_MODES:
        raise ValueError(f"pad mode must be one of {', '.join(PAD_MODES)}; got {mode!r}")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {', '.join(PLACEMENTS)}; got {placement!r}")
    if min(src_w, src_h, src_frames) < 1:
        raise ValueError(f"the source must have a size and at least one frame, got {src_w}x{src_h}x{src_frames}")
    handle_frames = int(handle_frames or 0)
    if handle_frames < 0:
        raise ValueError(f"handle_frames must be 0 or more, got {handle_frames}")
    sq_w, sq_h = square_size(src_w, src_h, src_par)
    deliver_w = int(deliver_w or sq_w)
    deliver_h = int(deliver_h or sq_h)

    if fit == "pad":
        if sq_w > deliver_w or sq_h > deliver_h:
            raise ValueError(
                f"The source ({sq_w}x{sq_h} in square pixels) is larger than the target frame ({deliver_w}x{deliver_h}). "
                "Choose fit 'fit-inside' to scale it down with its aspect ratio kept, or 'crop-to-fill' to crop it, "
                "or pick a larger target.")
        scale = 1.0
    elif fit == "fit-inside":
        scale = min(deliver_w / sq_w, deliver_h / sq_h)
    else:
        scale = max(deliver_w / sq_w, deliver_h / sq_h)
    scaled_w = sq_w if scale == 1.0 else max(1, round(sq_w * scale))
    scaled_h = sq_h if scale == 1.0 else max(1, round(sq_h * scale))
    if fit == "fit-inside":     # rounding must never push the scaled source past the frame
        scaled_w, scaled_h = min(scaled_w, deliver_w), min(scaled_h, deliver_h)
    if fit == "crop-to-fill":
        scaled_w, scaled_h = max(scaled_w, deliver_w), max(scaled_h, deliver_h)
        crop = Box(_place(scaled_w, deliver_w, placement), _place(scaled_h, deliver_h, placement), deliver_w, deliver_h)
    else:
        crop = Box(0, 0, scaled_w, scaled_h)

    sample_w, sample_h = geometry.aligned_size(deliver_w), geometry.aligned_size(deliver_h)
    delivery = Box(_place(sample_w, deliver_w, placement), _place(sample_h, deliver_h, placement), deliver_w, deliver_h)
    content = Box(delivery.x + _place(deliver_w, crop.w, placement), delivery.y + _place(deliver_h, crop.h, placement),
                  crop.w, crop.h)
    return PadPlan(src_w=int(src_w), src_h=int(src_h), src_frames=int(src_frames), fit=fit, scale=float(scale),
                   scaled_w=scaled_w, scaled_h=scaled_h, crop=crop, deliver_w=deliver_w, deliver_h=deliver_h,
                   sample_w=sample_w, sample_h=sample_h, sample_frames=geometry.aligned_frames(int(src_frames) + 2 * handle_frames),
                   content=content, delivery=delivery, mode=mode, value=float(value), placement=placement,
                   src_par=float(src_par), deliver_par=float(deliver_par), coded_w=int(coded_w or 0),
                   coded_h=int(coded_h or 0), format_name=str(format_name or ""), head_frames=handle_frames,
                   tail_frames=handle_frames)


def _index_map(n: int, before: int, after: int, mode: str, device) -> torch.Tensor:
    """Source index for every output position of an axis padded by ``before`` / ``after`` (any pad size)."""
    idx = torch.arange(-before, n + after, device=device)
    if mode == "replicate" or n == 1:
        return idx.clamp(0, n - 1)
    period = 2 * (n - 1)                       # reflect without repeating the edge sample, for any pad length
    m = idx.remainder(period)
    return torch.where(m < n, m, period - m)


def _pad_spatial(x: torch.Tensor, plan: PadPlan, h_axis: int, w_axis: int, mode: str, value: float) -> torch.Tensor:
    top, bottom, left, right = plan.pad_top, plan.pad_bottom, plan.pad_left, plan.pad_right
    if mode == "constant":
        shape = list(x.shape)
        shape[h_axis], shape[w_axis] = plan.sample_h, plan.sample_w
        out = torch.full(shape, float(value), dtype=x.dtype, device=x.device)
        sl = [slice(None)] * x.ndim
        sl[h_axis], sl[w_axis] = slice(top, top + x.shape[h_axis]), slice(left, left + x.shape[w_axis])
        out[tuple(sl)] = x
        return out
    hi = _index_map(x.shape[h_axis], top, bottom, mode, x.device)
    wi = _index_map(x.shape[w_axis], left, right, mode, x.device)
    return x.index_select(h_axis, hi).index_select(w_axis, wi)


def _resize(x: torch.Tensor, w: int, h: int, channels_last: bool) -> torch.Tensor:
    """Resize [F,H,W,C] (channels_last) or [F,H,W] to w x h; bicubic with antialias when shrinking."""
    if x.shape[-2 if not channels_last else -3] == h and x.shape[-1 if not channels_last else -2] == w:
        return x
    t = x.movedim(-1, 1) if channels_last else x.unsqueeze(1)
    shrink = h < t.shape[-2] or w < t.shape[-1]
    t = F.interpolate(t.float(), size=(h, w), mode="bicubic", align_corners=False, antialias=shrink)
    t = t.clamp(0.0, 1.0).to(x.dtype)
    return t.movedim(1, -1) if channels_last else t.squeeze(1)


def _check_source(x: torch.Tensor, plan: PadPlan, what: str, h_axis: int, w_axis: int) -> None:
    if x.shape[0] != plan.src_frames or x.shape[h_axis] != plan.src_h or x.shape[w_axis] != plan.src_w:
        raise ValueError(f"The {what} is {x.shape[w_axis]}x{x.shape[h_axis]} with {x.shape[0]} frames, but the plan "
                         f"was made for {plan.src_w}x{plan.src_h} with {plan.src_frames} frames. Make the plan from "
                         f"the same {what}.")


def pad_images(images: torch.Tensor, plan: PadPlan) -> torch.Tensor:
    """[F,H,W,C] source frames -> [sample_frames, sample_h, sample_w, C] canvas frames."""
    if images.ndim != 4:
        raise ValueError(f"expected an IMAGE batch [frames, height, width, channels], got shape {tuple(images.shape)}")
    _check_source(images, plan, "image batch", 1, 2)
    x = _resize(images, plan.scaled_w, plan.scaled_h, channels_last=True)
    c = plan.crop
    x = x[:, c.y:c.y + c.h, c.x:c.x + c.w, :]
    x = _pad_spatial(x, plan, 1, 2, plan.mode, plan.value)
    return _pad_temporal(x, plan)


def pad_masks(masks: torch.Tensor, plan: PadPlan, mode: str = "replicate", value: float = 0.0) -> torch.Tensor:
    """[F,H,W] (or [H,W]) masks through the same transform as the frames. Default: replicate the edge."""
    if mode not in PAD_MODES:
        raise ValueError(f"mask pad mode must be one of {', '.join(PAD_MODES)}; got {mode!r}")
    if masks.ndim == 2:
        masks = masks.unsqueeze(0).expand(plan.src_frames, *masks.shape)
    if masks.ndim != 3:
        raise ValueError(f"expected a MASK [frames, height, width], got shape {tuple(masks.shape)}")
    if masks.shape[0] == 1 and plan.src_frames > 1:
        masks = masks.expand(plan.src_frames, *masks.shape[1:])
    _check_source(masks, plan, "mask", 1, 2)
    x = _resize(masks, plan.scaled_w, plan.scaled_h, channels_last=False)
    c = plan.crop
    x = x[:, c.y:c.y + c.h, c.x:c.x + c.w]
    x = _pad_spatial(x, plan, 1, 2, mode, value)
    return _pad_temporal(x, plan)


def _pad_temporal(x: torch.Tensor, plan: PadPlan) -> torch.Tensor:
    """[head handle][source][tail handle][repeat of the last frame up to 8k+1]. Handles mirror the clip in time
    (without repeating the edge frame); the alignment repeat holds the last frame (no reversed motion). All of it is
    dropped again by crop_back."""
    if plan.head_frames or plan.tail_frames:
        ti = _index_map(x.shape[0], plan.head_frames, plan.tail_frames, "reflect", x.device)
        x = x.index_select(0, ti)
    if plan.frames_after:
        x = torch.cat([x, x[-1:].expand(plan.frames_after, *x.shape[1:])], dim=0)
    return x


def crop_back(images: torch.Tensor, plan: PadPlan, region: str = "content", raster: str = "working") -> torch.Tensor:
    """Remove the padding. ``region``: 'content' = the source area, 'delivery' = the delivered frame.

    Frames decoded at an integer or fractional multiple of the sampled size (for example after a 2x latent
    upscale) are cropped at the same relative position.

    ``raster``: 'working' returns square pixels (as cropped). 'delivery' crops the delivered frame and resamples it
    to the delivery raster in its own pixel aspect (2K_Cinemascope: 3656x1556 working -> 1828x1556). 'source' crops
    the source area and resamples it to the source raster (a squeezed plate comes back squeezed, at its own size).
    No resampling happens when the size already matches, so square-pixel paths stay pixel-exact.
    """
    if region not in ("content", "delivery"):
        raise ValueError(f"region must be 'content' or 'delivery'; got {region!r}")
    if raster not in RASTERS:
        raise ValueError(f"raster must be one of {', '.join(RASTERS)}; got {raster!r}")
    if raster == "delivery":
        region = "delivery"
    elif raster == "source":
        region = "content"
    if images.ndim != 4:
        raise ValueError(f"expected an IMAGE batch [frames, height, width, channels], got shape {tuple(images.shape)}")
    f, h, w = images.shape[:3]
    rh, rw = h / plan.sample_h, w / plan.sample_w
    if not _uniform_scale(plan.sample_h, plan.sample_w, h, w):
        raise ValueError(f"The decoded frames are {w}x{h}, which is not a uniform scale of the planned canvas "
                         f"{plan.sample_w}x{plan.sample_h}. Crop back needs the frames the plan was made for.")
    head = plan.head_frames
    if f < head + plan.src_frames:
        raise ValueError(f"The decoded clip has {f} frames, fewer than the source's {plan.src_frames}"
                         + (f" after {head} handle frames" if head else "") + ". Something upstream dropped frames.")
    b = plan.content if region == "content" else plan.delivery
    x0, x1 = _scaled_span(b.x, b.w, rw, w)
    y0, y1 = _scaled_span(b.y, b.h, rh, h)
    out = images[head:head + plan.src_frames, y0:y1, x0:x1, :]
    if raster == "working":
        return out
    if raster == "delivery":
        tw, th = (plan.coded_w or plan.deliver_w) * rw, (plan.coded_h or plan.deliver_h) * rh
    else:
        tw = plan.content.w * plan.src_w / plan.scaled_w * rw
        th = plan.content.h * plan.src_h / plan.scaled_h * rh
    return _resize(out, max(1, math.floor(tw + 0.5)), max(1, math.floor(th + 0.5)), channels_last=True)


def _uniform_scale(sample_h: int, sample_w: int, h: int, w: int) -> bool:
    """True when ``w`` x ``h`` is the canvas scaled by one factor with each side rounded to whole pixels on its own
    (core ImageScaleBy 1.1x: 1920x1088 -> 2112x1197). A rounded side is within 1 px of ``side * r``, so the two
    per-axis ratios differ by less than 1/sample_h + 1/sample_w; anything further apart is a different canvas.
    Exact (integer or evenly dividing) scales have equal ratios and pass as before."""
    rh, rw = h / sample_h, w / sample_w
    return abs(rh - rw) <= 1.0 / sample_h + 1.0 / sample_w + 1e-9


def _scaled_span(start: int, length: int, r: float, limit: int) -> tuple[int, int]:
    """Start and end of a box side on frames scaled by ``r``. The size is round-half-up(length * r), at least 1, so it
    never depends on where the box sits (rounding both ends separately did: L7.104); integer scales are exact."""
    n = max(1, min(int(limit), math.floor(length * r + 0.5)))
    a = min(max(0, math.floor(start * r + 0.5)), int(limit) - n)
    return a, a + n


# --- round-trip proof (idea #2, opt-in on LTXE Pad Frames; checked by LTXE Crop Back) ---------------------------------
PROOF_VERSION = 1
BORDER_PX = 1


def _frame_bytes(x: torch.Tensor) -> bytes:
    return x.detach().to(torch.float32).contiguous().cpu().numpy().tobytes()


def _border(frame: torch.Tensor, px: int = BORDER_PX) -> torch.Tensor:
    """The outer ``px``-pixel ring of one [H, W, C] frame (top rows, bottom rows, then the left and right columns
    between them): the pixels next to the padding, where an off-by-one crop or a bleeding pad shows first."""
    h = frame.shape[0]
    p = max(1, min(int(px), (h + 1) // 2))
    mid = frame[p:h - p] if h > 2 * p else frame[:0]
    return torch.cat([frame[:p].reshape(-1, frame.shape[-1]), frame[h - p:].reshape(-1, frame.shape[-1]),
                      mid[:, :px].reshape(-1, frame.shape[-1]), mid[:, -px:].reshape(-1, frame.shape[-1])])


def digests(images: torch.Tensor) -> dict:
    """SHA-256 of every frame and of every frame's border ring (float32 bytes, so a bit-exact copy hashes the same)."""
    import hashlib

    if images.ndim != 4:
        raise ValueError(f"expected an IMAGE batch [frames, height, width, channels], got shape {tuple(images.shape)}")
    frames, borders, total = [], [], hashlib.sha256()
    for i in range(images.shape[0]):
        f = hashlib.sha256(_frame_bytes(images[i])).hexdigest()
        frames.append(f)
        borders.append(hashlib.sha256(_frame_bytes(_border(images[i]))).hexdigest())
        total.update(bytes.fromhex(f))
    return {"shape": [int(v) for v in images.shape], "sha256": total.hexdigest(), "frame_sha256": frames,
            "border_sha256": borders, "border_px": BORDER_PX}


def roundtrip_proof(images: torch.Tensor, plan: PadPlan, padded: torch.Tensor) -> dict:
    """What LTXE Crop Back needs to prove the source came back bit-exact: the source digests, plus a self-check that
    crop_back(pad_images(source)) is the source itself (true whenever no resampling happens: fit 'pad', square
    pixels)."""
    proof = {"version": PROOF_VERSION, "source": digests(images)}
    back = crop_back(padded, plan, region="content", raster="working")
    same = tuple(back.shape) == tuple(images.shape) and torch.equal(back.to(images.dtype), images)
    proof["pad_self_check"] = {"lossless": bool(same), "reason": (
        "crop_back(pad) returns the source bit-exact" if same else
        "the plan resamples the source (fit other than 'pad', or a pixel aspect other than 1), so the source pixels "
        "cannot come back bit-exact; the hashes still show what changed")}
    return proof


def check_roundtrip(out: torch.Tensor, proof: dict | None, region: str, raster: str) -> dict:
    """Compare Crop Back's output with the source digests a Pad Frames proof recorded."""
    if not isinstance(proof, dict) or "source" not in proof:
        return {"checked": False, "verdict": "NOT CHECKED", "reason": (
            "the plan carries no round-trip proof; turn on roundtrip_proof on LTXE Pad Frames")}
    src = proof["source"]
    rep = {"checked": True, "region": region, "raster": raster, "source_sha256": src["sha256"],
           "source_shape": src["shape"], "output_shape": [int(v) for v in out.shape],
           "pad_self_check": proof.get("pad_self_check", {})}
    if list(out.shape) != list(src["shape"]):
        rep.update(verdict="NOT COMPARABLE", bit_exact=False, border_bit_exact=False, reason=(
            "the output size differs from the source (region 'delivery', a raster resample or an upscale), so it "
            "cannot be the source pixels; use region 'content' with the working or source raster"))
        return rep
    got = digests(out)
    diff = [i for i, (a, b) in enumerate(zip(got["frame_sha256"], src["frame_sha256"])) if a != b]
    bdiff = [i for i, (a, b) in enumerate(zip(got["border_sha256"], src["border_sha256"])) if a != b]
    exact = got["sha256"] == src["sha256"]
    rep.update(output_sha256=got["sha256"], bit_exact=exact, border_bit_exact=not bdiff,
               frames_matching=len(got["frame_sha256"]) - len(diff), frames=len(got["frame_sha256"]),
               differing_frames=diff[:32], border_differing_frames=bdiff[:32], border_px=src.get("border_px", 1),
               verdict="LOSSLESS" if exact else "CHANGED")
    if not exact:
        rep["reason"] = ("source pixels changed (expected after a model pass or a resample; a pure pad -> crop "
                         "round trip must be LOSSLESS)") if bdiff else (
                         "the border ring is bit-exact but the interior changed")
    return rep


def summary(plan: PadPlan) -> str:
    lines = [f"source      {plan.src_w}x{plan.src_h}, {plan.src_frames} frames"]
    if plan.src_par != 1.0:
        sw, sh = plan.square_src
        lines.append(f"source PAR  {par_text(plan.src_par)} -> {sw}x{sh} square px")
    if plan.format_name or plan.deliver_par != 1.0:
        cw, ch = plan.coded_w or plan.deliver_w, plan.coded_h or plan.deliver_h
        name = plan.format_name or f"custom {cw}x{ch}"
        if " PAR " not in name:
            name += f" PAR {par_text(plan.deliver_par)}"
        lines.append(f"format      {name} -> working {plan.deliver_w}x{plan.deliver_h} square px")
    if plan.fit != "pad":
        lines.append(f"fit         {plan.fit}: scale {plan.scale:.4f} -> {plan.scaled_w}x{plan.scaled_h}"
                     + (f", keep {plan.crop.w}x{plan.crop.h} at ({plan.crop.x},{plan.crop.y})"
                        if plan.fit == "crop-to-fill" else ""))
    lines += [f"delivered   {plan.deliver_w}x{plan.deliver_h}",
              f"sampled     {plan.sample_w}x{plan.sample_h}, {plan.sample_frames} frames "
              f"(+{plan.frames_after} repeated at the end, dropped after decode)",
              *([f"handles     {plan.head_frames} before + {plan.tail_frames} after (mirrored, removed by Crop Back; "
                 f"a guide frame_idx shifts by {plan.head_frames})"] if plan.head_frames or plan.tail_frames else []),
              f"padding     left {plan.pad_left}, top {plan.pad_top}, right {plan.pad_right}, bottom {plan.pad_bottom} "
              f"px ({plan.mode}{'' if plan.mode != 'constant' else f' {plan.value:g}'}, {plan.placement})"]
    return "\n".join(lines)
