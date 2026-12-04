"""VFX format registry: named delivery rasters with their pixel aspect ratio (PAR).

Three sizes are kept apart (owner A14, docs/evidence/A14/owner_answers_2026-10-15_ltx_formats.md):

1. the delivery raster: the coded width x height of the chosen format, in its own PAR (2K_Cinemascope is 1828x1556
   with PAR 2);
2. the square-pixel working raster: the same picture with PAR 1 (2K_Cinemascope -> 3656x1556). LTX samples square
   pixels;
3. the aligned sampling canvas: the working raster rounded up to the model stride (padding.make_plan), removed again
   by crop_back.

Numbers are facts, written here from their sources: Nuke's default format list (Foundry), the DCI Digital Cinema
System Specification (2K/4K containers, Flat and Scope), ITU-R BT.709 / BT.2020 rasters (HD, UHD) and HDV 1440x1080
at PAR 4:3. The aspect-ratio presets follow the ratio set of the Pixaroma resolution picker (1:1, 16:9, 9:16, 2:1,
3:2, 2:3, 4:3, 3:4, 4:5); their sizes are generated here (exact ratio, every side a multiple of 32). Camera presets
are intentionally absent until each sensor mode is verified; a custom size and PAR covers any camera meanwhile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction


def _half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def parse_par(value) -> Fraction:
    """A pixel aspect ratio as an exact fraction: 2, 1.09, "1.09", "4/3", Fraction(4, 3)."""
    if isinstance(value, Fraction):
        par = value
    elif isinstance(value, int):
        par = Fraction(value)
    elif isinstance(value, float):
        par = Fraction(repr(value)).limit_denominator(10000)
    else:
        par = Fraction(str(value).strip()).limit_denominator(10000)
    if par <= 0:
        raise ValueError(f"a pixel aspect ratio must be above 0, got {value!r}")
    return par


def square_size(w: int, h: int, par=1) -> tuple[int, int]:
    """The square-pixel raster that shows a ``w`` x ``h`` raster of pixel aspect ``par`` at the same geometry.

    PAR above 1 widens, below 1 heightens, so no dimension ever shrinks (no detail is thrown away). Exact
    fractions, round half up.
    """
    par = parse_par(par)
    if par > 1:
        return _half_up(int(w) * par), int(h)
    if par < 1:
        return int(w), _half_up(int(h) / par)
    return int(w), int(h)


def par_text(par) -> str:
    return format(float(parse_par(par)), "g")


@dataclass(frozen=True)
class Format:
    name: str
    width: int
    height: int
    par: Fraction = Fraction(1)
    group: str = ""
    note: str = field(default="", compare=False)

    @property
    def label(self) -> str:
        s = f"{self.name} {self.width}x{self.height}"
        return s if self.par == 1 else f"{s} PAR {par_text(self.par)}"

    @property
    def display_aspect(self) -> Fraction:
        return Fraction(self.width) * self.par / self.height

    @property
    def square(self) -> tuple[int, int]:
        return square_size(self.width, self.height, self.par)


_F = Fraction
_TABLE = [
    # Nuke default formats (name, width, height, PAR)
    ("Nuke", "PC_Video", 640, 480, 1),
    ("Nuke", "NTSC", 720, 486, _F("0.91")),
    ("Nuke", "PAL", 720, 576, _F("1.09")),
    ("Nuke", "NTSC_16:9", 720, 486, _F("1.21")),
    ("Nuke", "PAL_16:9", 720, 576, _F("1.46")),
    ("Nuke", "HD_720", 1280, 720, 1),
    ("Nuke", "HD_1080", 1920, 1080, 1),
    ("Nuke", "UHD_4K", 3840, 2160, 1),
    ("Nuke", "1K_Super_35(full-ap)", 1024, 778, 1),
    ("Nuke", "1K_Cinemascope", 914, 778, 2),
    ("Nuke", "2K_Super_35(full-ap)", 2048, 1556, 1),
    ("Nuke", "2K_Cinemascope", 1828, 1556, 2),
    ("Nuke", "2K_DCP", 2048, 1080, 1),
    ("Nuke", "4K_Super_35(full-ap)", 4096, 3112, 1),
    ("Nuke", "4K_Cinemascope", 3656, 3112, 2),
    ("Nuke", "4K_DCP", 4096, 2160, 1),
    ("Nuke", "square_256", 256, 256, 1),
    ("Nuke", "square_512", 512, 512, 1),
    ("Nuke", "square_1K", 1024, 1024, 1),
    ("Nuke", "square_2K", 2048, 2048, 1),
    # DCI containers and their Flat (1.85) / Scope (2.39) active areas
    ("DCI", "DCI_2K_Flat", 1998, 1080, 1),
    ("DCI", "DCI_2K_Scope", 2048, 858, 1),
    ("DCI", "DCI_4K_Flat", 3996, 2160, 1),
    ("DCI", "DCI_4K_Scope", 4096, 1716, 1),
    ("DCI", "DCI_8K", 8192, 4320, 1),
    # Broadcast / video
    ("Broadcast", "UHD_8K", 7680, 4320, 1),
    ("Broadcast", "HDV_1080_Anamorphic", 1440, 1080, _F(4, 3)),
]

ASPECT_RATIOS = ((1, 1), (16, 9), (9, 16), (2, 1), (3, 2), (2, 3), (4, 3), (3, 4), (4, 5))
_ASPECT_LONG_SIDES = (768, 1024, 1536, 2048)
STRIDE = 32


def _aspect_sizes(a: int, b: int) -> list[tuple[int, int]]:
    """Exact a:b sizes, every side a multiple of 32, long side nearest to 768 / 1024 / 1536 / 2048 (deduplicated)."""
    g = math.gcd(a, b)
    a, b = a // g, b // g
    uw, uh = STRIDE * a, STRIDE * b
    unit_long = max(uw, uh)
    out = []
    for target in _ASPECT_LONG_SIDES:
        k = max(1, _half_up(Fraction(target, unit_long)))
        size = (uw * k, uh * k)
        if size not in out:
            out.append(size)
    return out


def _build() -> dict[str, Format]:
    reg: dict[str, Format] = {}
    for group, name, w, h, par in _TABLE:
        f = Format(name, w, h, Fraction(par), group)
        reg[f.label] = f
    for a, b in ASPECT_RATIOS:
        for w, h in _aspect_sizes(a, b):
            f = Format(f"AR_{a}:{b}", w, h, Fraction(1), "Aspect")
            reg[f.label] = f
    return reg


REGISTRY: dict[str, Format] = _build()


def labels() -> list[str]:
    return list(REGISTRY)


def get(key: str) -> Format:
    """A format by its label ("2K_DCP 2048x1080") or, for a unique name, by its bare name ("2K_DCP")."""
    if key in REGISTRY:
        return REGISTRY[key]
    hits = [f for f in REGISTRY.values() if f.name == key]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"unknown format {key!r}" + (" (ambiguous name; use the full label)" if hits else ""))
