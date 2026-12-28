# Metrics Specification

`comic-loc-eval` computes six tightly coupled metric families aligned with the `ComicTrans-Open` protocol:

1. **Detection & Layout (`detection.py`)**:
   - Exact polygon IoU via Sutherland–Hodgman clipping (convex polygons) with supersampled half-open pixel-center raster fallback (shared grid) for concave/complex polygons.
   - 1:1 maximum-weight bipartite matching (`scipy.optimize.linear_sum_assignment`) at $\text{IoU} \ge 0.5$.
   - Precision, Recall, F1, Missed-Text Rate, Split Error Rate, Merge Error Rate, Reading-Order Kendall-$\tau$ & pairwise agreement (`(None, None)` when `< 2` comparable matched pairs exist), and Protected-Region Violation Rate.
2. **Vertical-Aware OCR & Three-Rule Ghost Rate (`ocr_ghost.py`)**:
   - Unicode `NFC`-normalized Character Error Rate (CER) and Word Error Rate (WER), with per-block `vertical_cjk` whitespace handling.
   - `VerticalOcrGuard` blocks accidental evaluation of `vertical-rl` / `vertical-lr` blocks with horizontal-only OCR engines.
   - **Rule 1 (Exclusive Script Leakage):** flags leftover Hiragana, Katakana (incl. half-width), Hangul, or `cjk_han` (Unified, Ext A, Compatibility, Ext B–I) in target languages that exclude those scripts.
   - **Rule 2 (Asymmetric Similarity Dominance):** gated strictly by `norm(s) != norm(t)` so valid cognates (`"OK!"`, `"NO!"`, numbers) are never falsely flagged.
   - **Rule 3 (Uncovered Source-Mask Stroke Residue — Optional Python API Hook):** detects faint residual glyph strokes inside source-mask pixels uncovered by newly rendered target ink when crop arrays and stroke masks are provided to `evaluate_three_rule_ghost`.
   - Page-level `ghost_rate` is computed over 1:1 matched detection blocks (`len(det.matches)`, `0.0` if zero matches; missed blocks are tracked separately via `missed_text_rate`).
3. **Unmasked Artwork Fidelity (`artwork.py`)**:
   - Evaluates **both** raw model output and final composited output outside `4 px`-dilated `inpaint_polygons` and within the adjacent `12 px` boundary ring.
   - Computes Lossless Bit-Exact Match Ratio (exact byte/channel equality outside the compositing mask), **CIE76 Euclidean $\Delta E^*_{ab}$** (CIE $L^*a^*b^*$ under D65 white point, default $\tau = 2.0$) changed-pixel ratio and max drift, PSNR, eroded-interior Gaussian-windowed **RGB 3-channel mean SSIM** (Wang et al., 2004; `5 px` interior erosion preventing filter bleed across mask edges), and optional `12 px` mask-ring LPIPS.
4. **Translation Adequacy, Taxonomy & Clustered Bootstrap (`metrics.py`)**:
   - Exact/case-insensitive Glossary Consistency Rate (with ASCII word-boundary matching for Latin terms).
   - Optional Python API hook (`compute_optional_comet_score`) for neural MT scoring via COMET (not invoked by default offline CLI).
   - Mutually exclusive 12-code root-cause taxonomy: `D1`, `D2`, `R1`, `T1`, `T2`, `T3`, `E1`, `E2`, `S1`, `L1`, `P1`, `O`.
   - Strict all-page Zero-Edit Acceptance Rate (timeouts/crashes/missing images count as `0`).
   - Deterministic seeded work-level clustered paired bootstrap (default `B = 10,000`, requires `>= 2` clusters; 95% percentile CI + two-sided paired $p$-value floored by the exact cluster sign-flip bound `2 / 2^n_clusters`).
