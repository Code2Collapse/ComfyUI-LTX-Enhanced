"""ComfyUI nodes over the planning core. Stability label: experimental (docs/stability.md).

Imports ComfyUI only inside functions that run in ComfyUI, so the module can be imported (and its plan logic tested)
without core. Integration: core's APPLY_MODEL wrapper chain for tiling (docs/design/architecture.md); upstream
ComfyUI-LTXVideo is never imported (graph-level interop only, docs/licensing/register.md D-1).
"""
from __future__ import annotations

import json
import logging

import torch

from ..ltx_enhanced import formats, padding
from ..ltx_enhanced.geometry import DEFAULT_FAMILY, LTXV, MODEL_FAMILIES, LatentGeometry, family_geometry
from ..ltx_enhanced.plan import Plan, make_run_plan
from ..ltx_enhanced.schedule import check_sigmas
from ..ltx_enhanced.tiled_call import OOM_ACTIONS, TiledCall, TileSettings, disabled

LOG = logging.getLogger("ltx_enhanced")
CATEGORY = "LTX Enhanced"
PLAN_TYPE = "LTXE_PLAN"
WRAPPER_KEY = "ltx_enhanced.tiles"
LABEL = "Experimental: implemented and tested on CPU, not yet benchmarked on real LTX weights."

TARGET_CHOICES = list(padding.TARGETS)
USE_TARGET = "use target"
FORMAT_CHOICES = [USE_TARGET] + formats.labels()   # built-ins at import; INPUT_TYPES re-reads the user formats


def _format_choices() -> list[str]:
    """'use target', the built-in formats, then the user's saved formats (L7.116 part 2; re-read on every node-list
    refresh, cached on the file's mtime)."""
    return [USE_TARGET] + formats.labels()
RASTER_CHOICES = {"working (square pixels)": "working", "delivery format raster": "delivery",
                  "source raster": "source"}


def _deliver(target: str, custom_w: int, custom_h: int, src_w: int, src_h: int) -> tuple[int, int]:
    if target == "custom":
        return int(custom_w), int(custom_h)
    size = padding.TARGETS[target]
    return size if size else (int(src_w), int(src_h))


def _delivery(fmt: str, target: str, custom_w: int, custom_h: int, src_w: int, src_h: int, pixel_aspect: float,
              source_pixel_aspect: float) -> dict:
    """make_plan keywords for the delivered frame (L7.116). A named format wins over target / custom size and brings
    its own pixel aspect; otherwise the target size is the delivery raster at ``pixel_aspect`` ("source size" keeps
    the source's pixel aspect unless ``pixel_aspect`` is set). With every default, this is the old target path."""
    src_par = formats.parse_par(source_pixel_aspect or 1.0)
    if fmt and fmt != USE_TARGET:
        try:
            f = formats.get(fmt)
        except KeyError:
            raise ValueError(f"Unknown format {fmt!r}. Pick one from the list, or 'use target' with a custom size "
                             "and pixel_aspect.") from None
        cw, ch, par, name = f.width, f.height, f.par, f.label
    else:
        cw, ch = _deliver(target, custom_w, custom_h, src_w, src_h)
        par = formats.parse_par(pixel_aspect or 1.0)
        if par == 1 and target == "source size":
            par = src_par
        name = ""
    dw, dh = formats.square_size(cw, ch, par)
    kw = {"src_par": float(src_par)}
    if name or par != 1:
        kw.update(deliver_par=float(par), coded_w=int(cw), coded_h=int(ch), format_name=name)
    return {"deliver_w": dw, "deliver_h": dh, **kw}


def _validate_format(fmt) -> bool | str:
    """Core's 'value not in list' check, plus one case it cannot know: a saved workflow that picked a user format
    before it was re-saved at a new size keeps the old label ("My_A 1920x1080"); it still means the user's format of
    that name (now at its new size), so the workflow loads and runs instead of failing validation."""
    if fmt is None or fmt == USE_TARGET or (isinstance(fmt, str) and formats.is_known(fmt)):
        return True
    return f"Unknown format {fmt!r}. Pick one from the list, or 'use target' with a custom size and pixel_aspect."


def _format_inputs() -> dict:
    """Optional, appended inputs (L7.116): old saves and API prompts without them keep the old behaviour."""
    return {
        "format": (_format_choices(), {"default": USE_TARGET, "tooltip":
                   "Named VFX delivery format (Nuke defaults, DCI 2K/4K/8K Flat and Scope, UHD 4K/8K, anamorphic with "
                   "pixel aspect, and exact aspect-ratio sizes). It overrides target / custom size. LTX samples a "
                   "square-pixel canvas rounded up to the model stride; LTXE Crop Back returns the exact size. "
                   "'use target' keeps the target input. Your own formats (right-click the node: save / import / "
                   "export custom formats) are listed at the end."}),
        "pixel_aspect": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.001, "tooltip":
                         "Pixel aspect ratio of the delivered raster when format is 'use target' (2.0 = 2x anamorphic). "
                         "The canvas is sampled in square pixels; Crop Back's 'delivery format raster' squeezes it "
                         "back. A named format uses its own pixel aspect."}),
        "source_pixel_aspect": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.001, "tooltip":
                                "Pixel aspect ratio of the source frames (2.0 = squeezed 2x anamorphic plate). The "
                                "source is resampled to square pixels before fitting; Crop Back's 'source raster' "
                                "returns it at its own size and pixel aspect."}),
        # L7.116 part 2, appended after the part 1 inputs
        "handle_frames": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1, "tooltip":
                          "Quality handles: frames sampled before and after the clip (a mirror of its motion) so its "
                          "first and last frames are not the model's weakest edge frames. LTXE Crop Back removes them "
                          "again. 0 = off (the old output); 16 is a good start. A guide's frame_idx shifts by this many "
                          "frames."}),
        "model_family": (list(MODEL_FAMILIES), {"default": DEFAULT_FAMILY, "tooltip":
                         "Stride (pixels per latent cell, frames per latent frame) when no VAE is connected. A "
                         "connected VAE always wins. Every LTX family uses 32 px cells and 8n+1 frames (checked "
                         "against ComfyUI core)."}),
    }


def _geometry(vae, family: str | None = None) -> LatentGeometry:
    """Scale factors from the VAE when one is connected (its downscale formula: frames, height, width), otherwise the
    model family's registry entry (default: the LTX geometry 8, 32, 32)."""
    if vae is None:
        return family_geometry(family) if family else LTXV
    f = getattr(vae, "downscale_index_formula", None)
    if not (isinstance(f, (tuple, list)) and len(f) == 3 and all(isinstance(v, int) and v > 0 for v in f)):
        raise ValueError("This VAE does not report its video scale factors (frames, height, width), so the plan "
                         "cannot be checked against it. Disconnect the VAE to use the LTX geometry.")
    t, h, w = f
    if h != w:
        raise ValueError(f"This VAE scales height and width differently ({h} vs {w}); LTXE plans need square cells.")
    return LatentGeometry(spatial=h, temporal=t)


def _outputs(plan: Plan):
    return (plan.to_dict(), plan.pad.sample_w, plan.pad.sample_h, plan.pad.sample_frames, plan.summary())


def _common_inputs() -> dict:
    return {
        "target": (TARGET_CHOICES, {"default": TARGET_CHOICES[0], "tooltip":
                   "Delivered frame size. The sampled canvas is that size rounded up to a multiple of 32 "
                   "(DCP 2K 1920x1080 is sampled at 1920x1088, DCP 4K 4096x2160 at 4096x2176). The 'DCP 2K (1920x1080)' entry keeps its old name for saved "
                   "workflows; the 2K DCI container (2048x1080) and the other VFX formats are in 'format'."}),
        "custom_width": ("INT", {"default": 1920, "min": 32, "max": 16384, "step": 1,
                                 "tooltip": "Delivered width when target is 'custom'."}),
        "custom_height": ("INT", {"default": 1080, "min": 32, "max": 16384, "step": 1,
                                  "tooltip": "Delivered height when target is 'custom'."}),
        "fit": (list(padding.FITS), {"default": "pad", "tooltip":
                "pad: place the source as it is (refuses a source larger than the target). fit-inside: scale "
                "down or up keeping the aspect ratio, then pad. crop-to-fill: scale to cover, crop the overflow."}),
        "pad_mode": (list(padding.PAD_MODES), {"default": "reflect", "tooltip":
                     "How the added border is filled: reflect (mirror the edge), replicate (repeat the edge "
                     "pixels) or constant (pad_value). Padding happens in pixels, before encoding."}),
        "pad_value": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                "tooltip": "Fill value for pad_mode 'constant'."}),
        "placement": (list(padding.PLACEMENTS), {"default": "center", "tooltip":
                      "center: split the border evenly (the odd pixel goes right or bottom). top-left: keep the "
                      "source at (0, 0)."}),
        "tile_width": ("INT", {"default": 1024, "min": 0, "max": 16384, "step": 32, "tooltip":
                       "Tile width in pixels for the plan summary and LTXE Tiled Model (0 = no tiling)."}),
        "tile_height": ("INT", {"default": 576, "min": 0, "max": 16384, "step": 32, "tooltip":
                        "Tile height in pixels (0 = no tiling)."}),
    }


class LTXEResolutionPlan:
    DESCRIPTION = ("Plans an LTX canvas for a size and length: aligned width, height and 8k+1 frame count, the "
                   "padding to remove afterwards, the tile grid and token counts. For text-to-video. " + LABEL)
    CATEGORY = f"{CATEGORY}/Planning"
    FUNCTION = "run"
    RETURN_TYPES = (PLAN_TYPE, "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("plan", "width", "height", "length", "summary")
    OUTPUT_TOOLTIPS = (
        "Canvas, padding, and tile-grid plan dictionary; connect to LTXE Crop Back.",
        "Aligned canvas width in pixels; connect to your empty latent or sampler width input.",
        "Aligned canvas height in pixels; connect to your empty latent or sampler height input.",
        "Aligned 8k+1 frame count; connect to your empty video latent length input.",
        "Plain-text summary of padding, tile grid, token counts, and warnings; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 1, "max": 16384, "tooltip": "Source width in pixels."}),
            "height": ("INT", {"default": 1080, "min": 1, "max": 16384, "tooltip": "Source height in pixels."}),
            "frames": ("INT", {"default": 97, "min": 1, "max": 100000, "tooltip": "Frames to deliver."}),
            **_common_inputs()},
                "optional": {"vae": ("VAE", {"tooltip": "Optional: read the scale factors from this VAE instead of assuming the LTX "
                                 "geometry (32 px per cell, 8 frames per latent frame)."}),
                             **_format_inputs()}}

    @classmethod
    def VALIDATE_INPUTS(cls, format=USE_TARGET):
        return _validate_format(format)

    def run(self, width, height, frames, target, custom_width, custom_height, fit, pad_mode, pad_value, placement,
            tile_width, tile_height, vae=None, format=USE_TARGET, pixel_aspect=1.0, source_pixel_aspect=1.0,
            handle_frames=0, model_family=DEFAULT_FAMILY):
        d = _delivery(format, target, custom_width, custom_height, width, height, pixel_aspect, source_pixel_aspect)
        plan = make_run_plan(width, height, frames, tile_w_px=tile_width or None,
                             tile_h_px=tile_height or None, fit=fit, mode=pad_mode, value=pad_value,
                             placement=placement, geometry=_geometry(vae, model_family),
                             handle_frames=int(handle_frames or 0), **d)
        out = _outputs(plan)
        return {"ui": {"text": [out[-1]]}, "result": out}


class LTXEPadFrames:
    DESCRIPTION = ("Pads source frames (and an optional mask) into the aligned LTX canvas without stretching or "
                   "cropping, and returns the plan that LTXE Crop Back uses to restore the exact source size and "
                   "length. " + LABEL)
    CATEGORY = f"{CATEGORY}/Planning"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", PLAN_TYPE, "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("images", "mask", "plan", "width", "height", "length", "summary")
    OUTPUT_TOOLTIPS = (
        "Source frames padded to the aligned LTX canvas; connect to VAE Encode or a video guide input.",
        "Padded mask matching the aligned canvas (or zeros if no mask was given); connect to conditioning or mask inputs.",
        "Canvas, padding, and tile-grid plan dictionary; connect to LTXE Crop Back.",
        "Aligned canvas width in pixels; connect to your latent or sampler width input.",
        "Aligned canvas height in pixels; connect to your latent or sampler height input.",
        "Aligned 8k+1 frame count; connect to your latent length input.",
        "Plain-text summary of padding, tile grid, token counts, and warnings; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"tooltip": "Source frames."}), **_common_inputs()},
                "optional": {"mask": ("MASK", {"tooltip": "Optional mask; padded with the same transform "
                                                          "(edge replicated)."}),
                             "vae": ("VAE", {"tooltip": "Optional: read the scale factors from this VAE instead of assuming the LTX "
                                 "geometry (32 px per cell, 8 frames per latent frame)."}),
                             **_format_inputs(),
                             # idea #2 (2026-12-05), appended last; off = the plan is exactly what it was before
                             "roundtrip_proof": ("BOOLEAN", {"default": False, "tooltip":
                                 "Off by default. Records SHA-256 hashes of every source frame and of its 1-pixel "
                                 "border ring in the plan, and checks here that cropping the padded canvas gives the "
                                 "source back bit-exact. LTXE Crop Back then reports in roundtrip_report whether its "
                                 "output is still the source pixels (LOSSLESS / CHANGED). Hashing costs one pass "
                                 "over the frames."})}}

    @classmethod
    def VALIDATE_INPUTS(cls, format=USE_TARGET):
        return _validate_format(format)

    def run(self, images, target, custom_width, custom_height, fit, pad_mode, pad_value, placement, tile_width,
            tile_height, mask=None, vae=None, format=USE_TARGET, pixel_aspect=1.0, source_pixel_aspect=1.0,
            handle_frames=0, model_family=DEFAULT_FAMILY, roundtrip_proof=False):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        f, h, w = images.shape[:3]
        d = _delivery(format, target, custom_width, custom_height, w, h, pixel_aspect, source_pixel_aspect)
        plan = make_run_plan(w, h, f, tile_w_px=tile_width or None, tile_h_px=tile_height or None,
                             fit=fit, mode=pad_mode, value=pad_value, placement=placement,
                             geometry=_geometry(vae, model_family), handle_frames=int(handle_frames or 0), **d)
        padded = padding.pad_images(images, plan.pad)
        if mask is None:
            out_mask = torch.zeros(padded.shape[:3], dtype=torch.float32)
        else:
            out_mask = padding.pad_masks(mask.float(), plan.pad)
        d, sw, sh, sf, text = _outputs(plan)
        if roundtrip_proof:
            proof = padding.roundtrip_proof(images, plan.pad, padded)
            d["roundtrip_proof"] = proof          # Plan.from_dict ignores unknown keys; Crop Back reads it
            text += ("\nround trip  " + ("lossless: crop back returns the source bit-exact (proof in the plan)"
                                          if proof["pad_self_check"]["lossless"] else
                                          "NOT lossless: " + proof["pad_self_check"]["reason"]))
        return {"ui": {"text": [text]}, "result": (padded, out_mask, d, sw, sh, sf, text)}


class LTXECropBack:
    DESCRIPTION = ("Removes the padding an LTXE plan added: the extra frames at the end and the border, so the "
                   "frames come back at the source size (or the delivered frame). Works after a 2x upscale too. "
                   + LABEL)
    CATEGORY = f"{CATEGORY}/Planning"
    FUNCTION = "run"
    # idea #2 (2026-12-05): roundtrip_report appended (existing links keep slot 0)
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "roundtrip_report")
    OUTPUT_TOOLTIPS = (
        "Decoded frames cropped back to the source or delivered size and length; connect to Video Combine or Save Image.",
        ("JSON proof: when LTXE Pad Frames had roundtrip_proof on, compares SHA-256 hashes of these frames and of "
         "their 1-pixel border ring with the source (verdict LOSSLESS / CHANGED / NOT COMPARABLE, bit_exact, "
         "differing frames). Without a proof it says NOT CHECKED. Connect to a text preview or a pipeline gate."),
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Decoded frames of the padded canvas (any uniform scale of it)."}),
            "plan": (PLAN_TYPE, {"tooltip": "The plan from LTXE Pad Frames or LTXE Resolution Plan."}),
            "region": (["content", "delivery"], {"default": "content", "tooltip":
                       "content: the source area. delivery: the full delivered frame (with any letterbox from "
                       "fit-inside)."})},
                "optional": {"raster": (list(RASTER_CHOICES), {"default": "working (square pixels)", "tooltip":
                             "working: square pixels, as cropped (the old behaviour). delivery format raster: the "
                             "delivered frame resampled to the format's own size and pixel aspect (2K_Cinemascope "
                             "-> 1828x1556; ignores region). source raster: the source area resampled to the source "
                             "size and pixel aspect (ignores region). Square-pixel formats are never resampled."})}}

    def run(self, images, plan, region, raster="working (square pixels)"):
        p = Plan.from_dict(plan if isinstance(plan, dict) else json.loads(plan))
        mode = RASTER_CHOICES.get(raster, raster)
        out = padding.crop_back(images, p.pad, region=region, raster=mode)
        proof = plan.get("roundtrip_proof") if isinstance(plan, dict) else json.loads(plan).get("roundtrip_proof")
        rep = padding.check_roundtrip(out, proof, region, mode)
        return (out, json.dumps(rep, indent=1))


class LTXETiledModel:
    DESCRIPTION = ("Makes every model call run tile by tile and blends the tiles' predictions with trapezoid weights, "
                   "while your sampler, noise and schedule stay as they are. Any sampler works, including ancestral "
                   "and multi-step ones. Audio in an LTX-2 audio-video latent is shared by all tiles; IC-LoRA guides "
                   "(full size) are cut with the tile. Not supported: ControlNet, downscaled guides. " + LABEL)
    CATEGORY = f"{CATEGORY}/Sampling"
    FUNCTION = "run"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = (
        "Model wrapped with spatial tile-by-tile sampling and overlap blending; connect to your sampler.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "An LTX model (LTX-Video 0.9.x or LTX-2 / 2.3 / 2.5)."}),
            "tile_width": ("INT", {"default": 1024, "min": 32, "max": 16384, "step": 32, "tooltip":
                           "Tile width in pixels. Match the model's or the LoRA's trained window."}),
            "tile_height": ("INT", {"default": 576, "min": 32, "max": 16384, "step": 32,
                                    "tooltip": "Tile height in pixels."}),
            "min_overlap": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32, "tooltip":
                            "Minimum overlap between tiles in pixels; 0 = half a tile (the LTX-2 default). "
                            "Capped at half a tile."}),
            "weight": (["trapezoid", "gaussian"], {"default": "trapezoid", "tooltip":
                       "trapezoid: flat inside, linear ramps over the overlaps (default). gaussian: experimental."}),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off = return the model unchanged."})},
                "optional": {
            "on_out_of_memory": (list(OOM_ACTIONS), {"default": OOM_ACTIONS[0], "tooltip":
                                 "shrink tiles: when a tile runs out of GPU memory, free memory, halve the larger "
                                 "tile side and retry (down to 128 px); the smaller size is kept for the rest of this "
                                 "sampling run, the next run starts at the set size again. stop: fail at once. A "
                                 "tile as large as the frame means 'tile only if needed'."})}}

    def run(self, model, tile_width, tile_height, min_overlap, weight, enabled, on_out_of_memory="shrink tiles"):
        if not enabled or disabled():
            if disabled():
                LOG.info("LTXE Tiled Model: LTXE_DISABLE_TILING is set; the model is returned unchanged")
            return (model,)
        import comfy.model_base
        import comfy.patcher_extension

        if not hasattr(comfy.patcher_extension, "WrappersMP") or not hasattr(comfy.patcher_extension.WrappersMP,
                                                                              "APPLY_MODEL"):
            raise RuntimeError("This ComfyUI is too old for LTXE Tiled Model: it has no APPLY_MODEL wrapper hook. "
                               "Update ComfyUI.")
        inner = getattr(model, "model", None)
        ltx = tuple(c for c in (getattr(comfy.model_base, "LTXV", None), getattr(comfy.model_base, "LTXAV", None)) if c)
        if not isinstance(inner, ltx):
            raise ValueError(f"LTXE Tiled Model needs an LTX model; this one is {type(inner).__name__}.")
        lf = getattr(inner, "latent_format", None)
        s = int(getattr(lf, "spacial_downscale_ratio", None) or LTXV.spatial)
        settings = TileSettings(tile_w=max(1, tile_width // s), tile_h=max(1, tile_height // s),
                                min_overlap=(-(-min_overlap // s) if min_overlap else None), weight=weight,
                                spatial=s, on_oom=on_out_of_memory)
        try:
            import comfy.model_management as mm

            def free_memory():
                mm.soft_empty_cache()
        except Exception:  # noqa: BLE001 - fall back to the core-free default
            free_memory = None
        call = TiledCall(settings, free_memory=free_memory)

        def wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            return call(executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

        wrapper.ltxe_call = call      # the tiler's state (plan, call count), for tests and diagnostics
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, wrapper)
        outer = getattr(comfy.patcher_extension.WrappersMP, "OUTER_SAMPLE", None)
        if outer:
            def start_run(executor, *args, **kwargs):
                call.start_run()      # an out-of-memory tile shrink lasts one sampling run, not the cached MODEL
                return executor(*args, **kwargs)

            start_run.ltxe_call = call
            m.add_wrapper_with_key(outer, WRAPPER_KEY, start_run)
        return (m,)


class LTXESigmaCheck:
    DESCRIPTION = ("Passes a sigma schedule through and stops the run with a plain-English message when it is NaN, "
                   "rising, flat or saturated, the failures ComfyUI's LTX schedulers show on large latents. " + LABEL)
    CATEGORY = f"{CATEGORY}/Sampling"
    FUNCTION = "run"
    RETURN_TYPES = ("SIGMAS", "STRING")
    RETURN_NAMES = ("sigmas", "report")
    OUTPUT_TOOLTIPS = (
        "Unchanged sigma schedule verified against NaN, rising, flat, or saturated steps; connect to your custom sampler.",
        "Plain-text schedule check summary (steps, NaNs, rising, saturated, flat); connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sigmas": ("SIGMAS", {"tooltip": "Sigma schedule to check for NaN/infinite, rising, flat, or saturated steps before passing through unchanged."}),
                             "stop_on_problem": ("BOOLEAN", {"default": True, "tooltip":
                                                 "On: stop the run when the schedule is unusable. Off: report only."})}}

    def run(self, sigmas, stop_on_problem):
        r = check_sigmas(sigmas.tolist() if torch.is_tensor(sigmas) else list(sigmas))
        text = (f"{r['steps']} steps; NaN {r['nan_count']}; rising {r['rising']}; steps at sigma >= 0.999: "
                f"{r['saturated_steps']}; flat {r['flat']}. {r['message']}")
        if not r["ok"] and stop_on_problem:
            raise ValueError(r["message"])
        return {"ui": {"text": [text]}, "result": (sigmas, text)}


NODE_CLASS_MAPPINGS = {
    "LTXE_ResolutionPlan": LTXEResolutionPlan,
    "LTXE_PadFrames": LTXEPadFrames,
    "LTXE_CropBack": LTXECropBack,
    "LTXE_TiledModel": LTXETiledModel,
    "LTXE_SigmaCheck": LTXESigmaCheck,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXE_ResolutionPlan": "LTXE Resolution Plan (experimental)",
    "LTXE_PadFrames": "LTXE Pad Frames (experimental)",
    "LTXE_CropBack": "LTXE Crop Back (experimental)",
    "LTXE_TiledModel": "LTXE Tiled Model (experimental)",
    "LTXE_SigmaCheck": "LTXE Sigma Check (experimental)",
}
