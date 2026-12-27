# Metrics Specification

`comic-loc-eval` computes six tightly coupled metric families aligned with the `ComicTrans-Open` protocol:

1. **Detection & Layout (`detection.py`)**:
   - Exact polygon IoU via Sutherland–Hodgman clipping (convex polygons) with raster fallback for concave/complex polygons.
   - 1:1 maximum-weight bipartite matching (`scipy.optimize.linear_sum_assignment`) at $\text{IoU} \ge 0.5$.
   - Precision, Recall, F1, Missed-Text Rate, Split Error Rate, Merge Error Rate, Reading-Order Kendall-$\tau$ & pairwise agreement, and Protected-Region Violation Rate.
2. **Vertical-Aware OCR & Three-Rule Ghost Rate (`ocr_ghost.py`)**:
   - Unicode NFC-normalized Character Error Rate (CER) and Word Error Rate (WER).
   - `VerticalOcrGuard` blocks accidental evaluation of `vertical-rl` blocks with horizontal-only OCR engines.
   - **Rule 1 (Exclusive Script Leakage):** flags leftover Hiragana/Katakana in non-Japanese outputs or Hangul in non-Korean outputs.
   - **Rule 2 (Asymmetric Similarity Dominance):** gated strictly by $\text{norm}(s) \neq \text{norm}(t)$ so valid cognates (`"OK!"`, `"NO!"`, numbers) are never falsely flagged.
   - **Rule 3 (Uncovered Source-Mask Stroke Residue):** detects faint residual glyph strokes inside source-mask pixels uncovered by newly rendered target ink.
3. **Unmasked Artwork Fidelity (`artwork.py`)**:
   - Evaluates **both** raw model output and final composited output outside dilated `inpaint_polygons`.
   - Computes Lossless Bit-Exact Match Ratio (exact byte/channel equality outside the compositing mask), CIELAB $\Delta E$ changed-pixel ratio ($\Delta E > \tau$), max $\Delta E$, PSNR, Gaussian-windowed SSIM (Wang et al., 2004), and optional mask-ring LPIPS.
4. **Translation Adequacy, Taxonomy & Clustered Bootstrap (`metrics.py`)**:
   - Exact/case-insensitive Glossary Consistency Rate.
   - Mutually exclusive 12-code root-cause taxonomy: `D1`, `D2`, `R1`, `T1`, `T2`, `T3`, `E1`, `E2`, `S1`, `L1`, `P1`, `O`.
   - Strict all-page Zero-Edit Acceptance Rate (timeouts/crashes count as `0`).
   - Deterministic seeded work-level clustered paired bootstrap (95% percentile CI + two-sided paired $p$-value).
