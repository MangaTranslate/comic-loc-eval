# Document v5 Schema Specification

`comic_loc_eval.docv5` validates layered **Document v5** (`schema_version = 5`) JSON annotations used for both ground-truth benchmark pages and localized pipeline outputs.

## Key Invariants

1. **Singleton Raster Base Layers:** `layer_order` MUST contain `original_image` and `inpainted_base` exactly once each, with `original_image` ordered below `inpainted_base`.
2. **Block Layer Synchronization:** Every block ID in `blocks[]` must be unique and referenced once in `layer_order` (and vice versa for non-base layers).
3. **Grapheme-Aligned Rich-Text Runs:** `blocks[].text.runs[]` `[start, end)` intervals index Unicode codepoints on the target text (or source text if target is absent) and MUST fall strictly on Unicode Extended Grapheme Cluster boundaries, preventing mid-grapheme splits on combining marks, Hangul Jamo, or ZWJ emoji.
4. **Strictly Convex Perspective Quads:** `blocks[].style.transform.warp.quad` stores 4 vertices `[TL, TR, BR, BL]` in original canvas pixel coordinates. Consecutive edge cross-products must be strictly non-zero and share a uniform sign (convex, non-self-intersecting, non-collinear).
5. **Canvas Coordinate Bounds:** Block `geometry.polygon` vertices are checked against `[-1.0, canvas.width + 1.0] x [-1.0, canvas.height + 1.0]` (`±1.0 px` tolerance), and `style.transform.warp.quad` corners are bounded within `[-canvas.width, 2 * canvas.width] x [-canvas.height, 2 * canvas.height]`.
