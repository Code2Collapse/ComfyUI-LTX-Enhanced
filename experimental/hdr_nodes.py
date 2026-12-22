"""SDR -> HDR helper nodes (owner A23). Stability label: experimental (docs/stability.md, docs/HDR_ARCHITECTURE.md).

These nodes do the planning, auditing and colour dispatch the official LTX-2.5 SDR-to-HDR graph lacks. The model work
itself (scene embeddings, IC-LoRA, guide, sampling, float32 decode, EXR, HLG) stays with the official ComfyUI-LTXVideo
and ComfyUI core nodes, wired in the example workflows; this module never imports upstream code (register D-1).
ComfyUI is imported only inside run() so the pack still loads without it. Kill switch: LTXE_DISABLE_HDR=1.
"""
from __future__ import annotations

import json
from fractions import Fraction
import os

import torch

from ..ltx_enhanced.hdr import chunk_plan, cleanup, colorspace, exr_writer, masks, qc, seams, shadows, source_audit

try:
    from ..ltx_enhanced._interrupt_check import check as _ic_check
except ImportError:  # pragma: no cover - the helper ships with the pack
    def _ic_check() -> None:
        return None

CATEGORY = "LTX Enhanced/HDR"
PLAN_TYPE = "LTXE_HDR_PLAN"
LABEL = ("Experimental: implemented and tested on CPU; the HDR model run itself is the official LTX-2.5 graph and "
         "has not been benchmarked by this pack.")


def qc_summary_text(rep: dict) -> str:
    """QC one-liner: 'ACCEPT: all checks passed' or 'REVIEW: flicker warning; ...' (the failing / warning checks)."""
    head = f"{str(rep.get('recommendation', '')).upper()}: "
    bad = "; ".join(f"{k} {v['status']}" for k, v in rep.get("checks", {}).items()
                    if v.get("status") in ("fail", "warning"))
    return head + (bad or "all checks passed")


class LTXEHDRSourceAudit:
    DESCRIPTION = ("Checks an SDR clip before any model is loaded: size, frame rate, bit depth (estimated from the "
                   "values), clipped highlights, near-white areas, crushed shadows, duplicate frames, likely cuts, "
                   "softness, an upscale hint, and whether the input is already HDR (then use the Native HDR "
                   "workflow). " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "BOOLEAN", "INT")
    RETURN_NAMES = ("report", "report_json", "bit_depth", "already_hdr", "frames")
    OUTPUT_TOOLTIPS = (
        "Human-readable audit summary of bit depth, clipping, crushed shadows, duplicates, and warnings; connect to a text preview node.",
        "Full audit report as JSON; connect to LTXE HDR Delivery source_report_json.",
        "Estimated source bit depth ('8', '10', 'float', or 'unknown'); connect to LTXE HDR 8-bit Cleanup bit_depth.",
        "True when values exceed 0-1 (material is already HDR); use to gate SDR-to-HDR vs Native HDR branching.",
        "Total frame count of the input clip; connect to LTXE HDR Chunk Planner frames if not passing images.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        d = source_audit.AuditSettings()
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The SDR frames, as loaded (display-referred 0-1)."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 1000.0, "step": 0.001,
                              "tooltip": "The source frame rate (0 = not known)."}),
            "scan_every": ("INT", {"default": d.scan_every, "min": 1, "max": 1000,
                                   "tooltip": "Look at every n-th frame (1 = all; duplicates are only checked at 1)."}),
            "clip_level": ("FLOAT", {"default": d.clip_level, "min": 0.5, "max": 1.0, "step": 0.001,
                                     "tooltip": "A channel at or above this value counts as clipped."}),
            "crush_level": ("FLOAT", {"default": d.crush_level, "min": 0.0, "max": 0.2, "step": 0.001,
                                      "tooltip": "Luma at or below this value counts as crushed to black."}),
        }, "optional": {
            "metadata_json": ("STRING", {"default": "", "multiline": True, "tooltip": (
                "Optional container facts as JSON, e.g. {\"primaries\": \"bt709\", \"transfer\": \"bt709\", "
                "\"range\": \"tv\", \"pix_fmt\": \"yuv420p\"}. Reported as given.")}),
        }}

    def run(self, images, fps, scan_every, clip_level, crush_level, metadata_json=""):
        try:
            md = json.loads(metadata_json) if str(metadata_json or "").strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"metadata_json is not valid JSON ({exc.msg}); leave it empty or fix it.") from exc
        if md is None:            # "null" meant nothing before; it still does
            md = {}
        if not isinstance(md, dict):
            raise ValueError(f"metadata_json must be a JSON object such as {{\"transfer\": \"bt709\"}}; got a "
                             f"{type(md).__name__}. Leave it empty or wrap the values in {{...}}.")
        s = source_audit.AuditSettings(scan_every=scan_every, clip_level=clip_level, crush_level=crush_level)
        r = source_audit.audit(images, fps=fps, metadata=md, settings=s)
        text = source_audit.report_text(r)
        return {"ui": {"text": [text]},
                "result": (text, json.dumps(r, indent=1), r["bit_depth_estimate"], bool(r["already_hdr"]), r["frames"])}


class LTXEHDRInputColor:
    DESCRIPTION = ("Maps the source into ACEScct, the working space of the LTX-2.5 SDR-to-HDR IC-LoRA, before any "
                   "resize. srgb_gamma (ordinary video) and srgb (scene-linear Rec.709) use ComfyUI core's Convert "
                   "Image Color Space, the node the official graph uses; acescg uses this pack's ACEScct curve (core "
                   "has no ACEScg input); acescct passes through. The untouched source is passed on for later "
                   "source-preserving compositing. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("acescct", "source", "transform")
    OUTPUT_TOOLTIPS = (
        "Source frames converted to ACEScct working space; connect to resize/guide prep and LTXE HDR Take Segment.",
        "Original untouched input frames passed through; connect to display-space masks or shadow recovery.",
        "JSON note recording the input space and ACEScct conversion method; connect to a text preview or logger.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Source frames at their own size (convert first, resize after)."}),
            "input_space": (list(colorspace.INPUT_SPACES), {"default": "srgb_gamma", "tooltip": (
                "srgb_gamma: ordinary display-encoded video. srgb: scene-linear Rec.709 / sRGB. acescg: linear AP1. "
                "acescct: already ACEScct (passed through).")}),
        }}

    def run(self, images, input_space):
        if input_space not in colorspace.INPUT_SPACES:
            raise ValueError(f"Unknown input_space '{input_space}'; choose one of {', '.join(colorspace.INPUT_SPACES)}.")
        if input_space == "srgb_gamma" and float(images[..., :3].max()) > 1.0 + 1e-3:
            raise ValueError("The frames go above 1.0, so they are not display-encoded sRGB video. Choose srgb "
                             "(scene-linear) or acescg, or use the Native HDR workflow for HDR material.")
        if input_space == "acescct":
            out = images
        elif input_space == "acescg":
            out = colorspace.acescg_to_acescct(images)
        else:
            from comfy_extras.nodes_images import ImageColorSpace   # core, imported only when it runs
            res = ImageColorSpace.execute(images, colorspace.CORE_SOURCE_NAME[input_space], "HDR ACEScct")
            out = (res.result if hasattr(res, "result") else res)[0]
        note = {"input_space": input_space, "working_space": "ACEScct",
                "by": "passthrough" if input_space == "acescct" else
                      "ltx_enhanced ACEScct curve" if input_space == "acescg" else "ComfyUI core ImageColorSpace"}
        return (out, images, json.dumps(note))


class LTXEHDRChunkPlanner:
    DESCRIPTION = ("Plans the temporal windows for SDR -> HDR: 8k+1-frame windows that overlap, a seam in the middle "
                   "of each overlap, delivered ranges that cover the clip exactly once, padding of the last window "
                   "(discarded later), conditioning at min(source, 30) fps while the output keeps the source rate, "
                   "and token / memory estimates. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (PLAN_TYPE, "INT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("plan", "segments", "conditioning_fps", "output_fps", "summary")
    OUTPUT_TOOLTIPS = (
        "Temporal segment plan dictionary; connect to LTXE HDR Take Segment, Seam Exposure Match, and Delivery.",
        "Total number of planned temporal windows; connect to a loop controller or display node.",
        "Frame rate capped at 30 fps for LTX-2.5 conditioning; connect to conditioning and sampler frame-rate inputs.",
        "Original source frame rate preserved for output; connect to video preview or muxer frame-rate inputs.",
        "Plain-text breakdown of windows, frame ranges, padding, and memory estimates; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "frames": ("INT", {"default": 121, "min": 1, "max": 1_000_000, "tooltip": "Frames in the source clip (ignored when images is connected)."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 0.001, "max": 1000.0, "step": 0.001, "tooltip": (
                "Source frame rate (23.976 / 29.97 / 59.94 are read as the NTSC fractions).")}),
            "width": ("INT", {"default": 1920, "min": 32, "max": 16384, "tooltip": "Working width in pixels (ignored when images is connected)."}),
            "height": ("INT", {"default": 1080, "min": 32, "max": 16384, "tooltip": "Working height in pixels (ignored when images is connected)."}),
            "segment_frames": ("INT", {"default": 97, "min": 9, "max": 1001, "step": 8, "tooltip": (
                "Frames per window, 8k+1 (97 is the official SDR-to-HDR graphs' window).")}),
            "overlap": ("INT", {"default": 16, "min": 0, "max": 992, "tooltip": (
                "Frames shared by neighbouring windows; the seam sits in the middle. Not yet tuned on real runs.")}),
            "first_frame_number": ("INT", {"default": 0, "min": 0, "max": 10_000_000, "tooltip": (
                "Number of the first source frame (e.g. 1001), kept for the delivered frames.")}),
        }, "optional": {"images": ("IMAGE", {"tooltip": "Optional: frames, width and height are read from these."})}}

    def run(self, frames, fps, width, height, segment_frames, overlap, first_frame_number, images=None):
        if images is not None:
            frames, height, width = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        plan = chunk_plan.plan_segments(frames, fps, width, height, segment_frames, overlap, first_frame_number)
        from fractions import Fraction
        text = plan.summary()
        return {"ui": {"text": [text]}, "result": (plan.to_dict(), len(plan.segments),
                                                    float(Fraction(plan.conditioning_fps)),
                                                    float(Fraction(plan.source_fps)), text)}


class LTXEHDRTakeSegment:
    DESCRIPTION = ("Cuts one planned window out of the source frames, padded to its 8k+1 length with copies of the "
                   "last frame, and says which of its frames are delivered (the rest is seam context or padding). "
                   + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    # A23 L9.133, appended (existing links keep their slots): the delivered range in seconds, to trim the source
    # audio for the HLG / preview clip of this window (core Trim Audio Duration)
    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("window", "keep_offset", "keep_count", "frames", "keep_start_seconds", "keep_seconds")
    OUTPUT_TOOLTIPS = (
        "Sliced 8k+1 frame window for this segment index; connect to VAE Encode, Shadow Recovery, or Composite.",
        "Zero-based start index of delivered frames within this window; connect to downstream trimming or diagnostics.",
        "Number of frames this window delivers; connect to downstream frame-count or trimming inputs.",
        "Total 8k+1 frame count of the sliced window including tail padding; connect to latent length inputs.",
        "Timestamp in seconds where delivered frames begin in the source clip; connect to Trim Audio Duration start.",
        "Duration in seconds of the delivered frames; connect to Trim Audio Duration length.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The whole source clip (the same frames the plan was made for)."}),
            "plan": (PLAN_TYPE, {"tooltip": "From LTXE HDR Chunk Planner."}),
            "index": ("INT", {"default": 0, "min": 0, "max": 100_000, "tooltip": "Which window (0 = the first)."}),
        }}

    def run(self, images, plan, index):
        p = chunk_plan.SegmentPlan.from_dict(plan if isinstance(plan, dict) else json.loads(plan))
        if int(images.shape[0]) != p.total_frames:
            raise ValueError(f"The plan is for {p.total_frames} frames but {int(images.shape[0])} came in; plan this "
                             "clip again.")
        if not 0 <= index < len(p.segments):
            raise ValueError(f"The plan has windows 0-{len(p.segments) - 1}; index {index} does not exist.")
        s = p.segments[index]
        win = images[s.gen_start:s.gen_end]
        if s.pad_tail:
            win = torch.cat([win, images[s.gen_end - 1:s.gen_end].expand(s.pad_tail, *images.shape[1:])], dim=0)
        fps = float(Fraction(p.source_fps))
        return (win.contiguous(), s.keep_start - s.gen_start, s.keep_end - s.keep_start, s.gen_frames,
                s.keep_start / fps, (s.keep_end - s.keep_start) / fps)


class LTXEHDRDelivery:
    DESCRIPTION = ("Writes one decoded window as scene-linear EXR frames named after the source frames "
                   "(<shot>_hdr_1001.exr ...): only the frames the plan delivers (seam context and padding dropped), "
                   "converted from the ACEScct decode to ACEScg without clamping (only values the file format cannot "
                   "hold, which would be inf, are set to its maximum and counted in the sidecar), half float + ZIP by "
                   "default, plus a JSON sidecar in metadata/. Files go into ComfyUI's output folder. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "INT", "INT", "STRING")
    RETURN_NAMES = ("delivered", "first_frame", "last_frame", "summary")
    OUTPUT_TOOLTIPS = (
        "Kept frames converted to the chosen output color space without clamping; connect to HLG/preview conversion or image preview.",
        "Source frame number of the first delivered EXR file; connect to metadata or display nodes.",
        "Source frame number of the last delivered EXR file; connect to metadata or display nodes.",
        "Plain-text summary of written EXR frames, folder path, and sidecar name; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The decoded window (VAE Decode output: ACEScct codes, 0-1), every "
                                            "generated frame."}),
            "plan": (PLAN_TYPE, {"tooltip": "From LTXE HDR Chunk Planner (the same plan the window was cut with)."}),
            "index": ("INT", {"default": 0, "min": 0, "max": 100_000,
                              "tooltip": "The window index (the same as on LTXE HDR Take Segment)."}),
            "shot_name": ("STRING", {"default": "shot", "tooltip": "File name stem: <shot>_hdr_<frame>.exr."}),
            "output_folder": ("STRING", {"default": "ltxe_hdr", "tooltip": (
                "Folder inside ComfyUI's output folder; layers go in sub-folders (hdr/, metadata/).")}),
            "input_transfer": (("acescct", "acescg"), {"default": "acescct", "tooltip": (
                "acescct = the LTX-2.5 HDR VAE decode. acescg = frames that are already scene-linear ACEScg.")}),
            "output_space": (exr_writer.OUTPUT_SPACES, {"default": "acescg", "tooltip": (
                "acescg = scene-linear ACEScg (AP1), for comp and grade. acescct = the log codes.")}),
            "precision": (exr_writer.PRECISIONS, {"default": "half", "tooltip": "half = 16-bit float; float = 32."}),
            "compression": (exr_writer.COMPRESSIONS, {"default": "zip", "tooltip": "All lossless."}),
        }, "optional": {
            "source_report_json": ("STRING", {"forceInput": True, "tooltip": (
                "Optional: LTXE HDR Source Audit report_json, copied into the sidecar.")}),
        }}

    def run(self, images, plan, index, shot_name, output_folder, input_transfer, output_space, precision,
            compression, source_report_json=None):
        import folder_paths  # ComfyUI; imported here so the module loads without it

        p = chunk_plan.SegmentPlan.from_dict(plan if isinstance(plan, dict) else json.loads(plan))
        d = exr_writer.delivery_for(p, index)
        seg = p.segments[d.index]
        if int(images.shape[0]) != seg.gen_frames:
            raise ValueError(f"Window {d.index} was planned as {seg.gen_frames} frames but {int(images.shape[0])} "
                             "came in. Feed the decode of THIS window (same plan, same index).")
        shot = exr_writer.safe_name(shot_name, "shot_name")
        folder = exr_writer.safe_folder(folder_paths.get_output_directory(), output_folder)
        kept = images[d.keep_offset:d.keep_offset + d.keep_count]
        out = exr_writer.to_output_space(kept, input_transfer, output_space)
        digits = exr_writer.shot_digits(p)       # one padding for the whole shot (all windows)
        fps = exr_writer.fps_fraction(p.source_fps)
        try:
            src = json.loads(source_report_json) if str(source_report_json or "").strip() else {}
        except json.JSONDecodeError:
            src = {"note": "source_report_json was not valid JSON"}
        paths = []
        clamped = 0
        arr = out.detach().cpu().float().numpy()
        for i in range(d.keep_count):
            _ic_check()
            path = exr_writer.frame_path(folder, shot, "hdr", d.first_number + i, digits)
            clamped += exr_writer.write_exr(path, arr[i], precision=precision, compression=compression,
                                 output_space=output_space, fps=fps,
                                 attrs={"shot": shot, "segment": d.index, "frame": d.first_number + i,
                                        "model_family": p.model_family})
            paths.append(path)
        meta = exr_writer.sidecar(
            plan=p, delivery=d, shot=shot, layer="hdr", output_space=output_space, precision=precision,
            compression=compression, input_transfer=input_transfer, paths=paths, frames=out, source=src)
        meta["overflow_clamped_values"] = clamped
        if clamped:
            meta["clamp"] = f"{clamped} values beyond the {precision} maximum set to that maximum (were inf)"
        side = exr_writer.write_sidecar(folder, shot, d, meta)
        summary = (f"window {d.index + 1} of {len(p.segments)}: wrote {d.keep_count} {output_space} {precision} "
                   f"{compression} EXR frames {d.first_number}-{d.last_number} to "
                   f"{os.path.relpath(os.path.dirname(paths[0]), folder_paths.get_output_directory())} "
                   f"(sidecar {os.path.basename(side)})."
                   + (f" {clamped} values were beyond the {precision} float maximum and were clamped to it "
                      "(they would have been inf)." if clamped else ""))
        return {"ui": {"text": [summary]}, "result": (out.contiguous(), d.first_number, d.last_number, summary)}


class LTXEHDRHighlightAnalyzer:
    DESCRIPTION = ("Finds clipped highlights in the SDR source: a pixel is clipped only when a channel sits at the code "
                   "ceiling, so a bright but unclipped area stays out of the clip mask. A separate soft near-white map "
                   "covers the area just below. Feed it the source resized like the guide and cut with the same plan "
                   "window. The masks never go into the model; they are used after generation. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MASK", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("clip_mask", "highlight_map", "preview", "report")
    OUTPUT_TOOLTIPS = (
        "Binary/feathered mask of hard-clipped SDR highlight pixels; connect to LTXE HDR Synth Mask clip_mask.",
        "Soft near-white ramp combined with raw clipped areas; connect to LTXE HDR Synth Mask highlight_map.",
        "Source frames tinted red where clipped pixels were detected; connect to Preview Image.",
        "JSON statistics of clipped fractions and frame-to-frame mask changes; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        d = masks.HighlightSettings()
        return {"required": {
            "images": ("IMAGE", {"tooltip": "SDR source frames (display values 0-1), the same window and size as the "
                                            "generated frames."}),
            "hard_clip": ("FLOAT", {"default": d.hard_clip, "min": 0.5, "max": 1.0, "step": 0.001,
                                    "tooltip": "A channel at or above this value counts as clipped."}),
            "near_white": ("FLOAT", {"default": d.near_white, "min": 0.5, "max": 1.0, "step": 0.001,
                                     "tooltip": "Luma where the near-white map starts rising (it reaches 1 at the "
                                                "clip level)."}),
            "channel_policy": (masks.CHANNEL_POLICIES, {"default": d.channel_policy, "tooltip": (
                "any = one clipped channel is enough; all = every channel; luma = the luma value.")}),
            "expand_px": ("INT", {"default": d.expand_px, "min": 0, "max": 128,
                                  "tooltip": "Grow the clip mask by this many pixels."}),
            "feather_px": ("INT", {"default": d.feather_px, "min": 0, "max": 128,
                                   "tooltip": "Soften the clip-mask edge by this many pixels."}),
            "temporal_frames": ("INT", {"default": d.temporal_frames, "min": 1, "max": 31, "step": 2,
                                        "tooltip": "Average the mask over this many frames (1 = off)."}),
        }, "optional": {
            "user_mask": ("MASK", {"tooltip": "Optional mask to add, subtract or replace."}),
            "user_mode": (masks.USER_MODES, {"default": "add", "tooltip": "How the user mask is applied."}),
        }}

    def run(self, images, hard_clip, near_white, channel_policy, expand_px, feather_px, temporal_frames,
            user_mask=None, user_mode="add"):
        st = masks.HighlightSettings(hard_clip, near_white, channel_policy, expand_px, feather_px, temporal_frames)
        clip, hmap, rep = masks.analyze_highlights(images, st, user_mask, user_mode)
        text = (f"{rep['frames_with_clipping']} of {rep['frames']} frames have clipped pixels; largest clipped share "
                f"{max(rep['clipped_fraction']) * 100:.2f}%.")
        return {"ui": {"text": [text]},
                "result": (clip, hmap, masks.overlay(images, clip), masks.report_json(rep))}


class LTXEHDRSynthMask:
    DESCRIPTION = ("Decides where the generated HDR is used in the final image: the clip mask, optionally the "
                   "near-white map, grown, feathered and smoothed over time, plus your own mask. The model still sees "
                   "the whole frame; this mask is only used by the Source-Preservation Composite. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("synth_mask", "preview", "mask_qc")
    OUTPUT_TOOLTIPS = (
        "Combined, grown, feathered, and temporally smoothed synthesis mask; connect to LTXE HDR Source-Preservation Composite synth_mask.",
        "Red-tinted overlay on preview_images (or grayscale RGB mask); connect to Preview Image.",
        "JSON report of per-frame mask coverage and flicker metrics; connect to a text preview node.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        d = masks.SynthSettings()
        return {"required": {
            "use_clip": ("BOOLEAN", {"default": d.use_clip, "tooltip": "Use the clipped-highlight mask."}),
            "include_near_white": ("BOOLEAN", {"default": d.include_near_white,
                                               "tooltip": "Also use the soft near-white map."}),
            "near_white_weight": ("FLOAT", {"default": d.near_white_weight, "min": 0.0, "max": 1.0, "step": 0.05,
                                            "tooltip": "How much of the near-white map is used."}),
            "grow_px": ("INT", {"default": d.grow_px, "min": -128, "max": 128,
                                "tooltip": "Expand (positive) or contract (negative) the mask, in pixels."}),
            "feather_px": ("INT", {"default": d.feather_px, "min": 0, "max": 256,
                                   "tooltip": "Soft edge width in pixels."}),
            "temporal_frames": ("INT", {"default": d.temporal_frames, "min": 1, "max": 31, "step": 2,
                                        "tooltip": "Average the mask over this many frames (1 = off)."}),
        }, "optional": {
            "clip_mask": ("MASK", {"tooltip": "From LTXE HDR Highlight Analyzer."}),
            "highlight_map": ("MASK", {"tooltip": "From LTXE HDR Highlight Analyzer."}),
            "user_mask": ("MASK", {"tooltip": "Optional manual correction."}),
            "user_mode": (masks.USER_MODES, {"default": "add", "tooltip": "How the user mask is applied."}),
            "preview_images": ("IMAGE", {"tooltip": "Optional: the source frames, for the red preview."}),
        }}

    def run(self, use_clip, include_near_white, near_white_weight, grow_px, feather_px, temporal_frames,
            clip_mask=None, highlight_map=None, user_mask=None, user_mode="add", preview_images=None):
        st = masks.SynthSettings(use_clip, include_near_white, near_white_weight, grow_px, feather_px,
                                 temporal_frames)
        m, qc = masks.synth_mask(clip_mask, highlight_map, st, user_mask, user_mode)
        if preview_images is not None:
            prev = masks.overlay(preview_images, m)
        else:
            prev = m.unsqueeze(-1).expand(*m.shape, 3).contiguous()
        return (m, prev, masks.report_json(qc))


class LTXEHDRPreservationComposite:
    DESCRIPTION = ("Keeps the approved source outside the synth mask and takes the generated HDR inside it, in linear "
                   "ACEScg. Where the mask is 0 the result is exactly the source in that space. An optional "
                   "per-channel gain matches the generated image to the source (the source is never changed). The "
                   "output keeps the generated input's encoding, so LTXE HDR Delivery can write it. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("final", "final_mask", "source_contribution", "generated_contribution", "report")
    OUTPUT_TOOLTIPS = (
        "Composited window keeping exact source outside the mask and generated HDR inside, in generated_transfer space; connect to Seam Exposure Match or Delivery.",
        "Combined effective mask after mixing shadow and custom masks; connect to mask preview or diagnostics.",
        "Linear ACEScg image showing the weighted source contribution; connect to Preview Image for inspection.",
        "Linear ACEScg image showing the weighted generated HDR contribution; connect to Preview Image for inspection.",
        "JSON report of per-channel gains, mask coverage, and source preservation accuracy; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        d = masks.CompositeSettings()
        r = masks.RolloffSettings()
        return {"required": {
            "source": ("IMAGE", {"tooltip": "The source window as the model saw it (LTXE HDR Take Segment window, "
                                            "ACEScct)."}),
            "generated": ("IMAGE", {"tooltip": "The decoded window (VAE Decode output)."}),
            "synth_mask": ("MASK", {"tooltip": "From LTXE HDR Synth Mask (same window, same size)."}),
            "source_transfer": (masks.TRANSFERS, {"default": d.source_transfer,
                                                  "tooltip": "Encoding of the source input."}),
            "generated_transfer": (masks.TRANSFERS, {"default": d.generated_transfer, "tooltip": (
                "Encoding of the generated input; the output uses the same.")}),
            "synth_mix": ("FLOAT", {"default": d.synth_mix, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "Scales the mask (1 = full generated contribution inside it)."}),
            "color_match": (masks.COLOR_MATCH, {"default": d.color_match, "tooltip": (
                "per_channel_gain = scale the generated image to the source exposure, measured outside the mask.")}),
        }, "optional": {
            "shadow_mask": ("MASK", {"tooltip": (
                "Optional: also take the generated image (global gain only) here. Leave it empty when the source "
                "comes from LTXE HDR Shadow Recovery: its recovered shadows are already in the source, and this "
                "mask would replace them with the generated frame.")}),
            "custom_mask": ("MASK", {"tooltip": "Optional: also take the generated image here."}),
            # idea #12 (2026-12-05), appended last; off = the output is exactly what it was before
            "highlight_rolloff": ("BOOLEAN", {"default": False, "tooltip": (
                "Experimental, off by default (off = unchanged output). Rolls off the generated highlights above "
                "rolloff_start_nits with a smooth shoulder toward rolloff_peak_nits, scaling R, G and B together and "
                "easing them toward neutral, so the hue stays the same instead of turning neon. Only the generated "
                "side is touched; the preserved source stays exact. The look is NOT VERIFIED on real HDR yet.")}),
            "rolloff_start_nits": ("FLOAT", {"default": r.start_nits, "min": 1.0, "max": 10000.0, "step": 10.0,
                                             "tooltip": "Where the roll-off begins, in nits (brightest channel); "
                                                        "values below it are not changed at all."}),
            "rolloff_peak_nits": ("FLOAT", {"default": r.peak_nits, "min": 1.0, "max": 10000.0, "step": 10.0,
                                            "tooltip": "The level the highlights approach but never pass, in nits "
                                                       "(e.g. 1000 for an HDR10 master); must be above the start."}),
            "rolloff_desaturate": ("FLOAT", {"default": r.desaturate, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "How far rolled-off highlights ease toward neutral grey, more "
                                                        "the brighter they are (0 = keep saturation; hue is kept "
                                                        "either way)."}),
            "reference_white_nits": ("FLOAT", {"default": r.reference_white_nits, "min": 1.0, "max": 10000.0,
                                               "step": 1.0, "tooltip": "Nits of linear ACEScg 1.0, used to turn the "
                                                                       "nit settings into linear values (100 = the "
                                                                       "usual HDR convention)."}),
        }}

    def run(self, source, generated, synth_mask, source_transfer, generated_transfer, synth_mix, color_match,
            shadow_mask=None, custom_mask=None, highlight_rolloff=False, rolloff_start_nits=600.0,
            rolloff_peak_nits=1000.0, rolloff_desaturate=0.5, reference_white_nits=100.0):
        st = masks.CompositeSettings(synth_mix, color_match, source_transfer, generated_transfer)
        roll = (masks.RolloffSettings(float(rolloff_start_nits), float(rolloff_peak_nits), float(rolloff_desaturate),
                                      float(reference_white_nits)) if highlight_rolloff else None)
        out, m, sp, gp, rep = masks.composite(source, generated, synth_mask, st, shadow_mask, custom_mask,
                                              rolloff=roll)
        text = (f"gains {rep['gains']}; generated area {rep['mask_coverage'] * 100:.1f}%; preserved area matches the "
                f"source exactly in ACEScg (max diff {rep['preserved_max_abs_diff_working']:.2g}).")
        if roll is not None:
            r = rep["highlight_rolloff"]
            text += (f" Highlight roll-off (experimental): {r['pixels_rolled_off']} px, peak "
                     f"{r['max_nits_before']:g} -> {r['max_nits_after']:g} nits, hue shift "
                     f"{r['max_hue_shift_deg']:.2g} deg.")
        return {"ui": {"text": [text]}, "result": (out.contiguous(), m, sp, gp, masks.report_json(rep))}


class LTXEHDR8bitCleanup:
    DESCRIPTION = ("Removes 8-bit banding before HDR reconstruction: fills in the values between code steps while every "
                   "pixel stays within half a code of the source, so re-quantising gives back exactly the source codes "
                   "(checked on every run and shown in the report). Only 8-bit sources are changed; 10-bit, float and "
                   "unknown sources pass through untouched. Feed the guide path; keep the original for the masks. "
                   + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("prepared", "original", "report")
    OUTPUT_TOOLTIPS = (
        "De-banded frames within half a code of the source (unchanged if not 8-bit); connect to LTXE HDR Input Color for the guide path.",
        "Untouched input frames passed through; connect to LTXE HDR Highlight Analyzer and Shadow Recovery.",
        "JSON report of whether cleanup ran, max code shift, and re-quantization check; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        d = cleanup.CleanupSettings()
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The SDR source frames (display values 0-1)."}),
            "enabled": ("BOOLEAN", {"default": d.enabled, "tooltip": "Off = pass the frames through."}),
            "strength": ("FLOAT", {"default": d.strength, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "1 = the full cleanup; lower blends back towards the source."}),
            "radius": ("INT", {"default": d.radius, "min": 1, "max": 64, "tooltip": (
                "Smoothing radius in pixels. Wide banding steps need a larger radius; no pixel moves more than half "
                "a code whatever the radius.")}),
            "iterations": ("INT", {"default": d.iterations, "min": 1, "max": 32,
                                   "tooltip": "Smooth-and-clamp passes."}),
            "shadow_sensitivity": ("FLOAT", {"default": d.shadow_sensitivity, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Extra smoothing in the shadows, where banding shows most."}),
            "tolerance": ("FLOAT", {"default": d.tolerance, "min": 0.1, "max": 0.99, "step": 0.01, "tooltip": (
                "How far a pixel may move, as a fraction of half a code (below 1 so rounding cannot flip a code).")}),
        }, "optional": {
            "bit_depth": ("STRING", {"forceInput": True, "tooltip": (
                "From LTXE HDR Source Audit bit_depth. Not connected: the node checks whether the values sit on the "
                "8-bit grid.")}),
        }}

    def run(self, images, enabled, strength, radius, iterations, shadow_sensitivity, tolerance, bit_depth=None):
        if bit_depth is None or not str(bit_depth).strip():
            bit_depth = "8" if cleanup.on_8bit_grid(images) else "unknown"
        st = cleanup.CleanupSettings(enabled, strength, radius, iterations, shadow_sensitivity, tolerance)
        out, rep = cleanup.cleanup(images, bit_depth, st)
        if rep.get("applied"):
            text = (f"cleaned {rep['frames']} frames; re-quantises to the source: {rep['requantizes_to_source']}; "
                    f"largest shift {rep['max_shift_codes']} code.")
        else:
            text = f"unchanged: {rep.get('reason')}"
        return {"ui": {"text": [text]}, "result": (out, images, json.dumps(rep, indent=1))}


class LTXEHDRShadowRecovery:
    DESCRIPTION = ("Optional (off by default): where the SDR source is crushed to black, uses the generated shadow "
                   "detail brought to the source's local exposure (measured from the just-above-black source pixels "
                   "around it). Outside the crushed areas the result is exactly the source; inside it never goes below "
                   "the source. Feed its output to the Source-Preservation Composite as the source. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("recovered", "shadow_mask", "report")
    OUTPUT_TOOLTIPS = (
        "Source window with crushed-black areas lifted from local-gain-matched generated shadows; connect to LTXE HDR Source-Preservation Composite source.",
        ("Feathered mask of crushed-black shadow regions, for checking (Preview Mask). Do not also connect it to the "
         "Composite's shadow_mask: the recovered shadows already arrive through its source input, and that mask would "
         "replace them with the generated frame."),
        "JSON report of ring pixel counts, global gain, mask coverage, and shadow lift; connect to a text preview node.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        d = shadows.ShadowSettings()
        return {"required": {
            "source": ("IMAGE", {"tooltip": "The source window as the model saw it (ACEScct)."}),
            "generated": ("IMAGE", {"tooltip": "The decoded window (VAE Decode output)."}),
            "display": ("IMAGE", {"tooltip": "The SDR source window (display values), to find the crushed areas."}),
            "enabled": ("BOOLEAN", {"default": d.enabled, "tooltip": "Off = the source passes through unchanged."}),
            "black_threshold": ("FLOAT", {"default": d.black_threshold, "min": 0.0, "max": 0.2, "step": 0.001,
                                          "tooltip": "Display luma at or below this counts as crushed."}),
            "strength": ("FLOAT", {"default": d.strength, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "How much of the recovered detail is used."}),
            "transition_px": ("INT", {"default": d.transition_px, "min": 0, "max": 128,
                                      "tooltip": "Soft edge of the crushed areas, in pixels."}),
            "local_radius": ("INT", {"default": d.local_radius, "min": 1, "max": 512, "tooltip": (
                "How far around a crushed area the local exposure is measured, in pixels.")}),
            "source_transfer": (masks.TRANSFERS, {"default": "acescct", "tooltip": "Encoding of the source input."}),
            "generated_transfer": (masks.TRANSFERS, {"default": "acescct",
                                                     "tooltip": "Encoding of the generated input."}),
        }}

    def run(self, source, generated, display, enabled, black_threshold, strength, transition_px, local_radius,
            source_transfer, generated_transfer):
        st = shadows.ShadowSettings(enabled, black_threshold, strength, transition_px, local_radius)
        out, m, rep = shadows.recover(source, generated, display, st, source_transfer, generated_transfer)
        return (out, m, json.dumps(rep, indent=1))


class LTXEHDRSeamExposureMatch:
    DESCRIPTION = ("Matches this window's exposure to the window before it at the seam. The frames this window "
                   "generates before its first delivered frame were already written by the previous window (EXR in the "
                   "same output folder); the difference on them is corrected at the seam and faded out over "
                   "seam_width frames, so the rest of the window is untouched. Run the windows in order; window 0 and "
                   "a missing previous window pass through (the report says why). " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("matched", "report")
    OUTPUT_TOOLTIPS = (
        "Window with overlap exposure matched to the previous window and faded over seam_width frames; connect to LTXE HDR Delivery.",
        "JSON report of overlap mismatch in stops before and after correction; connect to a text preview node.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        d = seams.SeamSettings()
        return {"required": {
            "images": ("IMAGE", {"tooltip": "This window, every generated frame (e.g. the composite's final)."}),
            "plan": (PLAN_TYPE, {"tooltip": "From LTXE HDR Chunk Planner."}),
            "index": ("INT", {"default": 0, "min": 0, "max": 100_000, "tooltip": "This window's index."}),
            "shot_name": ("STRING", {"default": "shot", "tooltip": "The same shot name as on LTXE HDR Delivery."}),
            "output_folder": ("STRING", {"default": "ltxe_hdr",
                                         "tooltip": "The same output folder as on LTXE HDR Delivery."}),
            "transfer": (masks.TRANSFERS, {"default": "acescct", "tooltip": "Encoding of the images input."}),
            "enabled": ("BOOLEAN", {"default": d.enabled, "tooltip": "Off = pass through."}),
            "mode": (seams.MODES, {"default": d.mode, "tooltip": (
                "luma = one exposure gain; per_channel = one per colour channel; local = a smooth gain map.")}),
            "seam_width": ("INT", {"default": d.seam_width, "min": 0, "max": 512,
                                   "tooltip": "Frames over which the correction fades out after the seam."}),
            "protect_above": ("FLOAT", {"default": d.protect_above, "min": 0.1, "max": 1000.0, "step": 0.1, "tooltip": (
                "Linear ACEScg values above this (reconstructed highlights) are not used to measure.")}),
            "max_stops": ("FLOAT", {"default": d.max_stops, "min": 0.1, "max": 8.0, "step": 0.1, "tooltip": (
                "A difference larger than this is reported, not corrected (it is not a seam).")}),
        }}

    def run(self, images, plan, index, shot_name, output_folder, transfer, enabled, mode, seam_width, protect_above,
            max_stops):
        import folder_paths  # ComfyUI; imported here so the module loads without it

        p = chunk_plan.SegmentPlan.from_dict(plan if isinstance(plan, dict) else json.loads(plan))
        d = exr_writer.delivery_for(p, index)
        seg = p.segments[d.index]
        if int(images.shape[0]) != seg.gen_frames:
            raise ValueError(f"Window {d.index} was planned as {seg.gen_frames} frames but {int(images.shape[0])} "
                             "came in. Feed THIS window (same plan, same index).")
        st = seams.SeamSettings(enabled, mode, seam_width, protect_above, 0.002, max_stops)
        prev, why = None, ""
        n_ov = d.keep_offset
        if d.index == 0 or n_ov <= 0:
            why = "first window (nothing before it)" if d.index == 0 else "this window has no overlap"
        else:
            shot = exr_writer.safe_name(shot_name, "shot_name")
            folder = exr_writer.safe_folder(folder_paths.get_output_directory(), output_folder)
            side = os.path.join(folder, "metadata", f"{shot}_seg{d.index - 1:03d}.json")
            digits = exr_writer.shot_digits(p)
            first = int(p.first_frame_number) + seg.gen_start
            paths = [exr_writer.frame_path(folder, shot, "hdr", first + i, digits) for i in range(n_ov)]
            missing = [os.path.basename(x) for x in paths if not os.path.isfile(x)]
            if missing or not os.path.isfile(side):
                why = (f"window {d.index - 1} is not delivered yet (missing {missing[:2] or [os.path.basename(side)]}"
                       "): run the windows in order")
            else:
                with open(side, encoding="utf-8") as f:
                    space = json.load(f).get("output_color_space", "acescg")
                arr = torch.from_numpy(__import__("numpy").stack([exr_writer.read_exr(x) for x in paths]))
                prev = colorspace.acescct_decode(arr) if space == "acescct" else arr.float()
        if prev is None:
            rep = {"applied": False, "reason": why, "settings": st.__dict__}
            out = images
        else:
            out, rep = seams.match(images, prev, n_ov, d.keep_offset, st, transfer)
        if rep.get("applied"):
            text = (f"window {d.index}: seam mismatch {rep['mismatch_stops_before']:.3f} -> "
                    f"{rep['mismatch_stops_after']:.3f} stops, faded over {seam_width} frames.")
        else:
            text = f"window {d.index}: unchanged - {rep.get('reason')}"
        return {"ui": {"text": [text]}, "result": (out, json.dumps(rep, indent=1, default=str))}


class LTXEHDRQC:
    DESCRIPTION = ("Checks a delivered shot before it goes out, from the output folder alone: every frame present once "
                   "(missing windows and frames listed), readable and free of NaN / Inf, EXR header (precision, "
                   "compression, ACEScg primaries, fps), exposure jumps between frames (seams), flicker, and how much "
                   "of each frame was reconstructed above 1.0. It recommends accept, review or hold; it never "
                   "re-renders anything by itself. The contact sheet is a tonemapped preview only. " + LABEL)
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("report", "recommendation", "failed_frames", "warning_intervals", "contact_sheet")
    OUTPUT_TOOLTIPS = (
        "Full JSON QC report covering frame numbering, integrity, EXR headers, exposure jumps, and flicker; connect to a text preview or logger.",
        "Overall QC verdict ('accept', 'review', or 'hold'); connect to a text preview or workflow gate.",
        "Comma-separated list of missing or unreadable/NaN frame numbers; connect to a text preview node.",
        "JSON list of consecutive frame pairs exceeding jump_stops; connect to a text preview or diagnostics node.",
        "Tonemapped sRGB contact sheet of sampled EXR frames for visual inspection; connect to Preview Image.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        d = qc.QCSettings()
        return {"required": {
            "shot_name": ("STRING", {"default": "shot", "tooltip": "The shot name used on LTXE HDR Delivery."}),
            "output_folder": ("STRING", {"default": "ltxe_hdr",
                                         "tooltip": "The output folder used on LTXE HDR Delivery."}),
            "sample_every": ("INT", {"default": d.sample_every, "min": 1, "max": 1000, "tooltip": (
                "Read every n-th frame for the pixel checks (numbering is always checked for every frame).")}),
            "jump_stops": ("FLOAT", {"default": d.jump_stops, "min": 0.01, "max": 4.0, "step": 0.01,
                                     "tooltip": "An exposure jump between two frames above this is flagged."}),
            "flicker_stops": ("FLOAT", {"default": d.flicker_stops, "min": 0.001, "max": 1.0, "step": 0.001,
                                        "tooltip": "Mean frame-to-frame change above this is a warning."}),
            "contact_frames": ("INT", {"default": d.contact_frames, "min": 1, "max": 64,
                                       "tooltip": "Frames on the contact sheet."}),
            "preview_exposure": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.1, "tooltip": (
                "Exposure of the contact sheet only, in stops (never changes the delivered frames).")}),
        }}

    @classmethod
    def IS_CHANGED(cls, shot_name="shot", output_folder="ltxe_hdr", **kw):
        # the files on disk are the input: re-check whenever the folder's contents change
        import hashlib
        try:
            import folder_paths
            folder = exr_writer.safe_folder(folder_paths.get_output_directory(), output_folder)
            h = hashlib.sha1()
            for sub in ("hdr", "metadata"):
                d = os.path.join(folder, sub)
                for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                    st = os.stat(os.path.join(d, name))
                    h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
            return h.hexdigest() + repr(sorted(kw.items()))
        except Exception as exc:  # noqa: BLE001 - an unreadable folder is reported by run()
            return f"unreadable:{exc}"

    def run(self, shot_name, output_folder, sample_every, jump_stops, flicker_stops, contact_frames,
            preview_exposure):
        import folder_paths  # ComfyUI; imported here so the module loads without it

        shot = exr_writer.safe_name(shot_name, "shot_name")
        folder = exr_writer.safe_folder(folder_paths.get_output_directory(), output_folder)
        st = qc.QCSettings(sample_every, 4, jump_stops, flicker_stops, contact_frames)
        rep, thumbs = qc.run_qc(folder, shot, st)
        sheet = torch.from_numpy(qc.contact_sheet(thumbs or [], preview_exposure))
        fails = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in qc._ranges(rep.get("failed_frames", [])))
        text = qc_summary_text(rep)
        return {"ui": {"text": [text]},
                "result": (json.dumps(rep, indent=1, default=str), rep["recommendation"], fails,
                           json.dumps(rep.get("warning_intervals", [])), sheet)}


NODE_CLASS_MAPPINGS = {
    "LTXE_HDRSourceAudit": LTXEHDRSourceAudit,
    "LTXE_HDRInputColor": LTXEHDRInputColor,
    "LTXE_HDRChunkPlanner": LTXEHDRChunkPlanner,
    "LTXE_HDRTakeSegment": LTXEHDRTakeSegment,
    "LTXE_HDRDelivery": LTXEHDRDelivery,
    "LTXE_HDRHighlightAnalyzer": LTXEHDRHighlightAnalyzer,
    "LTXE_HDRSynthMask": LTXEHDRSynthMask,
    "LTXE_HDRPreservationComposite": LTXEHDRPreservationComposite,
    "LTXE_HDR8bitCleanup": LTXEHDR8bitCleanup,
    "LTXE_HDRShadowRecovery": LTXEHDRShadowRecovery,
    "LTXE_HDRSeamExposureMatch": LTXEHDRSeamExposureMatch,
    "LTXE_HDRQC": LTXEHDRQC,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXE_HDRSourceAudit": "LTXE HDR Source Audit (experimental)",
    "LTXE_HDRInputColor": "LTXE HDR Input Color (experimental)",
    "LTXE_HDRChunkPlanner": "LTXE HDR Chunk Planner (experimental)",
    "LTXE_HDRTakeSegment": "LTXE HDR Take Segment (experimental)",
    "LTXE_HDRDelivery": "LTXE HDR Delivery (experimental)",
    "LTXE_HDRHighlightAnalyzer": "LTXE HDR Highlight Analyzer (experimental)",
    "LTXE_HDRSynthMask": "LTXE HDR Synth Mask (experimental)",
    "LTXE_HDRPreservationComposite": "LTXE HDR Source-Preservation Composite (experimental)",
    "LTXE_HDR8bitCleanup": "LTXE HDR 8-bit Cleanup (experimental)",
    "LTXE_HDRShadowRecovery": "LTXE HDR Shadow Recovery (experimental)",
    "LTXE_HDRSeamExposureMatch": "LTXE HDR Seam Exposure Match (experimental)",
    "LTXE_HDRQC": "LTXE HDR QC (experimental)",
}
