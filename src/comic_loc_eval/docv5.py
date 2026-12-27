"""Document v5 layered schema validation, Unicode grapheme-run alignment, and convex quad math."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Point2D = tuple[float, float]
Polygon = list[Point2D]

SINGLETON_BASE_LAYERS: tuple[str, str] = ("original_image", "inpainted_base")

BlockKind = Literal[
    "dialogue",
    "speech_bubble",
    "caption",
    "borderless_caption",
    "narration",
    "sfx",
    "handwritten",
    "sign",
    "title",
    "other",
]
TextDirection = Literal["horizontal-tb", "vertical-rl", "vertical-lr"]


def _is_regional_indicator(cp: int) -> bool:
    return 0x1F1E6 <= cp <= 0x1F1FF


def _is_extend_or_zwj_joiner(ch: str) -> bool:
    cp = ord(ch)
    if cp == 0x200D:  # ZERO WIDTH JOINER
        return True
    if 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:  # Variation Selectors
        return True
    if 0x1F3FB <= cp <= 0x1F3FF:  # Emoji Fitzpatrick skin-tone modifiers
        return True
    if cp in (0x20E3, 0x3099, 0x309A):  # Combining enclosing keycap, voiced sound marks
        return True
    cat = unicodedata.category(ch)
    return cat in ("Mn", "Mc", "Me")


def _hangul_jamo_class(cp: int) -> str | None:
    if 0x1100 <= cp <= 0x115F or 0xA960 <= cp <= 0xA97C:
        return "L"
    if 0x1160 <= cp <= 0x11A7 or 0xD7B0 <= cp <= 0xD7C6:
        return "V"
    if 0x11A8 <= cp <= 0x11FF or 0xD7CB <= cp <= 0xD7FB:
        return "T"
    if 0xAC00 <= cp <= 0xD7A3:
        return "LV" if (cp - 0xAC00) % 28 == 0 else "LVT"
    return None


def extended_grapheme_boundaries(text: str) -> set[int]:
    """Computes valid Unicode Extended Grapheme Cluster codepoint boundary offsets for `text`.

    Implements UAX #29 boundary rules covering CRLF, combining marks (Mn/Mc/Me),
    Japanese combining voiced marks, variation selectors, Hangul Jamo L/V/T sequences,
    emoji skin-tone modifiers, ZWJ sequences, and Regional Indicator flag pairs.
    """
    n = len(text)
    boundaries: set[int] = {0, n}
    if n <= 1:
        return boundaries

    ri_run = 0
    for idx in range(n - 1):
        ch = text[idx]
        nxt = text[idx + 1]
        cp = ord(ch)
        ncp = ord(nxt)

        if _is_regional_indicator(cp):
            ri_run += 1
        else:
            ri_run = 0

        # GB3: Do not break between CR and LF.
        if cp == 0x0D and ncp == 0x0A:
            continue
        # GB4 / GB5: Always break before/after control/CR/LF.
        if cp in (0x0A, 0x0D) or ncp in (0x0A, 0x0D):
            boundaries.add(idx + 1)
            continue
        # GB6-GB8: Hangul syllable sequences.
        hc1 = _hangul_jamo_class(cp)
        hc2 = _hangul_jamo_class(ncp)
        if hc1 is not None and hc2 is not None and (
            (hc1 == "L" and hc2 in ("L", "V", "LV", "LVT"))
            or (hc1 in ("LV", "V") and hc2 in ("V", "T"))
            or (hc1 in ("LVT", "T") and hc2 == "T")
        ):
            continue
        # GB11: Do not break after ZWJ when joining an extended pictographic / emoji sequence.
        if cp == 0x200D and not nxt.isspace():
            continue
        # GB9 / GB9a: Do not break before extending characters, variation selectors, or ZWJ.
        if _is_extend_or_zwj_joiner(nxt):
            continue
        # GB12 / GB13: Regional Indicator flag pairs.
        if _is_regional_indicator(cp) and _is_regional_indicator(ncp) and (ri_run % 2 == 1):
            continue

        boundaries.add(idx + 1)

    return boundaries


def is_strictly_convex_quad(quad: Sequence[Sequence[float]], eps: float = 1e-6) -> bool:
    """Verifies that a 4-point `[TL, TR, BR, BL]` perspective quad is strictly convex.

    All four consecutive edge cross-products must have magnitude > `eps` and share
    the exact same sign, rejecting collinear vertices, zero-area quads, concave darts,
    and self-intersecting bowtie quads.
    """
    if len(quad) != 4:
        return False
    pts: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in quad]
    signs: list[int] = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) <= eps:
            return False
        signs.append(1 if cross > 0 else -1)
    return len(set(signs)) == 1


class CanvasDimensions(BaseModel):
    model_config = ConfigDict(extra="allow")

    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class GlossaryEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    category: str = Field(default="term")
    case_sensitive: bool = Field(default=False)


class TextRun(BaseModel):
    model_config = ConfigDict(extra="allow")

    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    font_family: str | None = None
    font_weight: int | None = Field(default=None, ge=100, le=950)
    italic: bool | None = None
    color: str | None = None
    stroke_color: str | None = None
    stroke_width: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_interval(self) -> TextRun:
        if self.end <= self.start:
            raise ValueError(f"text run end ({self.end}) must be > start ({self.start})")
        return self


class BlockText(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: str = Field(default="")
    translated: str | None = None
    reference_en: str | None = None
    references: dict[str, str] = Field(default_factory=dict)
    runs: list[TextRun] = Field(default_factory=list)

    def primary_styled_text(self) -> str:
        """Returns the text string indexed by `runs[]` (translated -> reference_en -> source)."""
        if self.translated is not None:
            return self.translated
        if self.reference_en is not None:
            return self.reference_en
        return self.source

    @model_validator(mode="after")
    def _validate_runs_grapheme_alignment(self) -> BlockText:
        if not self.runs:
            return self
        target_str = self.primary_styled_text()
        n = len(target_str)
        boundaries = extended_grapheme_boundaries(target_str)
        for idx, run in enumerate(self.runs):
            if run.end > n:
                raise ValueError(
                    f"runs[{idx}] end ({run.end}) exceeds target text length ({n})"
                )
            if run.start not in boundaries:
                raise ValueError(
                    f"runs[{idx}] start ({run.start}) splits a Unicode Extended Grapheme Cluster"
                )
            if run.end not in boundaries:
                raise ValueError(
                    f"runs[{idx}] end ({run.end}) splits a Unicode Extended Grapheme Cluster"
                )
        return self


class BlockGeometry(BaseModel):
    model_config = ConfigDict(extra="allow")

    polygon: list[list[float]] = Field(..., min_length=3)
    inpaint_polygons: list[list[list[float]]] = Field(default_factory=list)
    edit_box: list[float] | None = None

    @model_validator(mode="after")
    def _validate_polygons(self) -> BlockGeometry:
        for pt in self.polygon:
            if len(pt) != 2:
                raise ValueError("each polygon vertex must be a 2-element [x, y] pair")
        for p_idx, poly in enumerate(self.inpaint_polygons):
            if len(poly) < 3:
                raise ValueError(f"inpaint_polygons[{p_idx}] must have at least 3 vertices")
            for pt in poly:
                if len(pt) != 2:
                    raise ValueError(
                        f"inpaint_polygons[{p_idx}] vertices must be 2-element [x, y] pairs"
                    )
        if self.edit_box is not None and len(self.edit_box) != 4:
            raise ValueError("edit_box must be [x, y, width, height]")
        return self

    def as_polygon_tuples(self) -> Polygon:
        return [(float(p[0]), float(p[1])) for p in self.polygon]

    def effective_inpaint_polygons(self) -> list[Polygon]:
        if self.inpaint_polygons:
            return [[(float(p[0]), float(p[1])) for p in poly] for poly in self.inpaint_polygons]
        return [self.as_polygon_tuples()]


class PerspectiveWarp(BaseModel):
    model_config = ConfigDict(extra="allow")

    quad: list[list[float]] = Field(..., min_length=4, max_length=4)

    @model_validator(mode="after")
    def _validate_convex_quad(self) -> PerspectiveWarp:
        for pt in self.quad:
            if len(pt) != 2:
                raise ValueError("warp.quad vertices must be 2-element [x, y] pairs")
        if not is_strictly_convex_quad(self.quad):
            raise ValueError(
                "warp.quad must be a strictly convex 4-point quad [TL, TR, BR, BL]"
            )
        return self


class BlockTransform(BaseModel):
    model_config = ConfigDict(extra="allow")

    rotation_deg: float = 0.0
    warp: PerspectiveWarp | None = None


class BlockStyle(BaseModel):
    model_config = ConfigDict(extra="allow")

    font_family: str | None = None
    font_size_px: float | None = Field(default=None, gt=0.0)
    color: str | None = None
    stroke_color: str | None = None
    transform: BlockTransform | None = None


class DocumentBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1)
    reading_order: int = Field(default=0, ge=0)
    kind: BlockKind = Field(default="dialogue")
    direction: TextDirection = Field(default="horizontal-tb")
    geometry: BlockGeometry
    text: BlockText = Field(default_factory=BlockText)
    style: BlockStyle | None = None
    z_index: int | None = None


class ProtectedRegion(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1)
    label: str = Field(default="artwork")
    polygon: list[list[float]] = Field(..., min_length=3)

    @model_validator(mode="after")
    def _validate_vertices(self) -> ProtectedRegion:
        for pt in self.polygon:
            if len(pt) != 2:
                raise ValueError("protected_regions vertices must be 2-element [x, y] pairs")
        return self

    def as_polygon_tuples(self) -> Polygon:
        return [(float(p[0]), float(p[1])) for p in self.polygon]


class DocumentV5(BaseModel):
    """Canonical Document v5 (`schema_version = 5`) layered comic page annotation."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal[5] = 5
    page_id: str = Field(..., min_length=1)
    work_id: str | None = None
    source_lang: str = Field(default="ja-JP")
    target_lang: str | None = None
    canvas: CanvasDimensions
    layer_order: list[str] = Field(..., min_length=2)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    protected_regions: list[ProtectedRegion] = Field(default_factory=list)
    blocks: list[DocumentBlock] = Field(default_factory=list)
    custom_patch_layers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_document_invariants(self) -> DocumentV5:
        # 1. Singleton base raster layer invariants
        orig_count = self.layer_order.count("original_image")
        inp_count = self.layer_order.count("inpainted_base")
        if orig_count != 1:
            raise ValueError(
                f"layer_order must contain 'original_image' exactly once (found {orig_count})"
            )
        if inp_count != 1:
            raise ValueError(
                f"layer_order must contain 'inpainted_base' exactly once (found {inp_count})"
            )
        if self.layer_order.index("original_image") > self.layer_order.index("inpainted_base"):
            raise ValueError("'original_image' must precede 'inpainted_base' in layer_order")
        if len(set(self.layer_order)) != len(self.layer_order):
            raise ValueError("layer_order contains duplicate layer IDs")

        # 2. Unique block IDs & layer_order synchronization
        block_ids = [b.id for b in self.blocks]
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("blocks contains duplicate block IDs")
        for bid in block_ids:
            if bid in SINGLETON_BASE_LAYERS:
                raise ValueError(f"block id '{bid}' collides with reserved raster base layer")
        expected_layers = set(SINGLETON_BASE_LAYERS) | set(block_ids) | set(self.custom_patch_layers)
        actual_layers = set(self.layer_order)
        missing_from_order = sorted(set(block_ids) - actual_layers)
        if missing_from_order:
            raise ValueError(f"blocks missing from layer_order: {missing_from_order}")
        unknown_in_order = sorted(actual_layers - expected_layers)
        if unknown_in_order:
            raise ValueError(f"layer_order references unknown layer IDs: {unknown_in_order}")

        # 3. Canvas bounds validation (with 1px tolerance for subpixel rounding)
        w = float(self.canvas.width)
        h = float(self.canvas.height)
        for blk in self.blocks:
            for x, y in blk.geometry.polygon:
                if x < -1.0 or y < -1.0 or x > w + 1.0 or y > h + 1.0:
                    raise ValueError(
                        f"block '{blk.id}' polygon point ({x}, {y}) outside canvas ({w}x{h})"
                    )
            if blk.style and blk.style.transform and blk.style.transform.warp:
                for x, y in blk.style.transform.warp.quad:
                    if x < -w or y < -h or x > 2.0 * w or y > 2.0 * h:
                        raise ValueError(
                            f"block '{blk.id}' warp.quad point ({x}, {y}) grossly outside canvas"
                        )
        return self


@dataclass(frozen=True, slots=True)
class ValidationReport:
    path: str
    valid: bool
    page_id: str | None = None
    block_count: int = 0
    errors: list[str] = field(default_factory=list)


def validate_document_v5(payload: dict[str, Any]) -> DocumentV5:
    """Validates a Document v5 JSON dict and returns the parsed `DocumentV5` model."""
    return DocumentV5.model_validate(payload)


def validate_document_v5_file(path: str | Path) -> ValidationReport:
    """Validates a single Document v5 JSON file on disk."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ValidationReport(path=str(p), valid=False, errors=[f"JSON load error: {exc}"])
    if not isinstance(raw, dict):
        return ValidationReport(path=str(p), valid=False, errors=["Top-level JSON must be an object"])
    try:
        doc = DocumentV5.model_validate(raw)
    except ValidationError as exc:
        msgs = [
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors()
        ]
        return ValidationReport(path=str(p), valid=False, errors=msgs)
    return ValidationReport(
        path=str(p),
        valid=True,
        page_id=doc.page_id,
        block_count=len(doc.blocks),
        errors=[],
    )


def validate_document_v5_path(path: str | Path) -> list[ValidationReport]:
    """Validates a Document v5 JSON file or recursively validates all `*.json` files in a dir."""
    p = Path(path)
    if p.is_file():
        return [validate_document_v5_file(p)]
    if p.is_dir():
        files = sorted(f for f in p.rglob("*.json") if f.is_file())
        return [validate_document_v5_file(f) for f in files]
    return [ValidationReport(path=str(p), valid=False, errors=["Path does not exist"])]
