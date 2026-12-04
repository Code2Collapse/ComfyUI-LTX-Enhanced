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

import json
import logging
import math
import os
import re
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

# --- user formats (L7.116 part 2) ------------------------------------------------------------------------------
# Saved as JSON in the ComfyUI user directory: <user dir>/default/ltx_enhanced/formats.json, schema
# {"schema": 1, "formats": [{"name": str, "width": int, "height": int, "par": number|str}]}. The front end reads and
# writes it through core's own user-scoped /userdata route (no route of ours). Built-in labels always win.
_LOG = logging.getLogger("ltx_enhanced")
USER_FILE = "ltx_enhanced/formats.json"
USER_GROUP = "User"
MAX_USER_FORMATS = 500
MAX_SIDE = 16384
_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_ .:()+-]{0,63}$")
_cache: dict = {"key": None, "formats": []}


def validate_user_formats(obj) -> tuple[list[Format], list[str]]:
    """Parse a user formats document (dict with "formats", or a bare list). Returns (formats, problems); an invalid
    entry is skipped with a reason, never raised, so one bad row costs only itself."""
    rows = obj.get("formats") if isinstance(obj, dict) else obj
    if not isinstance(rows, list):
        return [], ["expected {\"formats\": [...]} or a list of formats"]
    out: list[Format] = []
    problems: list[str] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if len(out) >= MAX_USER_FORMATS:
            problems.append(f"more than {MAX_USER_FORMATS} formats; the rest are ignored")
            break
        try:
            if not isinstance(row, dict):
                raise ValueError("not an object")
            name = str(row.get("name", "")).strip()
            if not _NAME_RE.match(name):
                raise ValueError(f"bad name {name!r} (letters, digits, space and _ . : ( ) + -; up to 64 characters)")
            w, h = row.get("width"), row.get("height")
            if not all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_SIDE for v in (w, h)):
                raise ValueError(f"width and height must be whole numbers from 1 to {MAX_SIDE}")
            par = parse_par(row.get("par", 1))
            if not Fraction(1, 10) <= par <= 10:
                raise ValueError("par must be between 0.1 and 10")
            f = Format(name, int(w), int(h), par, USER_GROUP)
            if f.label in REGISTRY:
                raise ValueError(f"{f.label!r} is a built-in format")
            if f.label in seen:
                raise ValueError(f"{f.label!r} is listed twice")
            seen.add(f.label)
            out.append(f)
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            problems.append(f"format {i + 1}: {exc}")
    return out, problems


def user_formats_path() -> str | None:
    """The user formats file, or None outside ComfyUI."""
    try:
        import folder_paths  # noqa: PLC0415 - ComfyUI only
        return os.path.join(folder_paths.get_user_directory(), "default", *USER_FILE.split("/"))
    except Exception:  # noqa: BLE001
        return None


def load_user_formats(path: str | None = None) -> list[Format]:
    """User formats from ``path`` (default: user_formats_path()), cached on (path, mtime, size). Never raises: a
    missing file is no formats, a broken one logs a warning."""
    path = path or user_formats_path()
    if not path:
        return []
    try:
        st = os.stat(path)
    except OSError:
        return []
    key = (path, st.st_mtime_ns, st.st_size)
    if _cache["key"] == key:
        return list(_cache["formats"])
    try:
        if st.st_size > 1_000_000:
            raise ValueError("file larger than 1 MB")
        with open(path, encoding="utf-8") as fh:
            found, problems = validate_user_formats(json.load(fh))
    except (OSError, ValueError) as exc:
        found, problems = [], [str(exc)]
    for p in problems:
        _LOG.warning("LTX-Enhanced user formats (%s): %s", path, p)
    _cache.update(key=key, formats=found)
    return list(found)


def _all(path: str | None = None) -> dict[str, Format]:
    reg = dict(REGISTRY)
    for f in load_user_formats(path):
        reg.setdefault(f.label, f)
    return reg


def labels(path: str | None = None) -> list[str]:
    """Built-in labels (fixed order), then the user's."""
    return list(_all(path))


def get(key: str, path: str | None = None) -> Format:
    """A format by its label ("2K_DCP 2048x1080") or, for a unique name, by its bare name ("2K_DCP")."""
    reg = _all(path)
    if key in reg:
        return reg[key]
    # bare names resolve among the built-ins first, so a user format can never make an old lookup ambiguous
    hits = [f for f in REGISTRY.values() if f.name == key] or [f for f in reg.values() if f.name == key]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        renamed = _resaved_user_format(key, reg)
        if renamed is not None:
            return renamed
    raise KeyError(f"unknown format {key!r}" + (" (ambiguous name; use the full label)" if hits else ""))


_LABEL_RE = re.compile(r"^(?P<name>.+) \d+x\d+(?: PAR \S+)?$")


def _resaved_user_format(key: str, reg: dict[str, Format]) -> Format | None:
    """A saved workflow keeps the label a user format had when it was picked ("My_A 1920x1080"). Saving the same name
    at a new size changes the label; that old label still means the user's format of that name, at its current size
    (user formats are merged by name). Built-in labels never change, so only user formats resolve this way."""
    m = _LABEL_RE.match(str(key))
    if not m:
        return None
    hits = [f for f in reg.values() if f.group == USER_GROUP and f.name == m.group("name")]
    return hits[0] if len(hits) == 1 else None


def is_known(key: str, path: str | None = None) -> bool:
    """True when ``key`` is a listed label, a unique bare name, or the old label of a re-saved user format."""
    try:
        get(key, path)
        return True
    except KeyError:
        return False
