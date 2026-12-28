---
title: 'comic-loc-eval: A Standalone Evaluation and Validation Toolkit for Multimodal Comic and Manga Localization'
tags:
  - Python
  - computer vision
  - natural language processing
  - optical character recognition
  - multimodal machine translation
  - comic understanding
  - document layout analysis
  - reproducible benchmarking
authors:
  - name: "Ethan Lin"
    corresponding: true
    affiliation: 1
affiliations:
  - name: "Principal Systems Engineer, Ficory LLC (MangaTranslate Research)"
    index: 1
date: "28 December 2026"
bibliography: paper.bib
---

# Summary

`comic-loc-eval` is an open-source, MIT-licensed Python package and command-line toolkit for rigorous, reproducible evaluation of end-to-end comic, manga, and vertical webtoon translation pipelines. Given a dataset of source comic pages, layered Document v5 ground-truth annotations, and localized output images or JSON predictions from *any* pipeline (local open-source detectors/VLMs/inpainters, academic prototypes, or standards-compliant Model Context Protocol servers), `comic-loc-eval` computes six tightly coupled families of objective and diagnostic metrics completely offline: (1) 1:1 bipartite detection, reading-order, split/merge, and protected-region accuracy; (2) vertical-script-aware Unicode `NFC` Character Error Rate (CER) mitigating horizontal scene-OCR blind spots; (3) a three-rule Residual Source-Text Ghost detector over 1:1 matched blocks resilient to cross-lingual cognates; (4) dual raw-versus-composited unmasked artwork fidelity (CIE76 Euclidean $\Delta E^*_{ab}$ under D65, lossless bit-exact pixel integrity, PSNR, RGB-mean SSIM, and optional `12 px` local ring-LPIPS); (5) glossary adherence, a 12-code root-cause failure taxonomy, and an optional Python API hook (`compute_optional_comet_score`) for neural MT evaluation via COMET; and (6) work-level clustered paired bootstrap 95% confidence intervals (default $B = 10{,}000$) over strict all-page Zero-Edit Acceptance Rates (for multi-work $N \ge 30$ sweeps).

# Statement of need

Automated comic and manga translation has rapidly moved from isolated bounding-box detection toward full end-to-end multimodal systems combining transformer object detection [@zhao2024rtdetr; @lv2024rtdetrv2], differentiable binarization text-line segmentation [@liao2020dbnet], character-region text detection [@baek2019craft], Fourier-convolution inpainting [@suvorov2022lama], and vision-language models [@qwen25vl2025; @qwen3vl2025]. While public benchmarks exist for structural comic understanding—such as eBDtheque [@guerin2013ebdtheque], DCM772 [@nguyen2017dcm; @nguyen2018digital], Manga109 [@matsui2017manga109], and CoMix [@vivoli2024comix]—and early translation baselines [@hinami2021openmantra], researchers currently lack a unified, locally runnable software toolkit to evaluate **end-to-end visual localization quality**.

In practice, teams benchmarking comic translation encounter three recurring methodological pitfalls that `comic-loc-eval` directly resolves:

1. **The Horizontal Scene-OCR Blind Spot on Vertical CJK Scripts:** Applying off-the-shelf horizontal scene-text OCR recognizers to vertical right-to-left (RTL) Japanese or stylized SFX comic pages introduces severe directional and recall errors. In our companion 24-plate, four-language `Manga-OCR-Bench v3.2` calibration (`ja`/`ko`/`zh-TW`/`en`, 109 regions, 1,280 NFKC reference characters, 28 SFX), horizontal `RapidOCR` actually outperforms our cloud reference on printed English (`3.33%` vs. `3.78%` Micro CER after overlap-aware bubble clustering; `EasyOCR`: `8.00%`), yet degrades to `72.13%` Micro CER on 10 vertical-Japanese plates (`EasyOCR`: `96.18%`; overall `42.58%` on 24 plates for `EasyOCR` and `34.22%` on 19 non-Korean plates for `RapidOCR`; pairing `RapidOCR` + `manga-ocr` still leaves `31.01%` Japanese Micro CER and `20.00%` SFX text-recovery recall despite `100.00%` reading order), compared to `2.11%` full-suite (`1.12%` Japanese) Micro CER and `100.00%` (`28/28`) SFX text-recovery recall (`75.00%` strict `is_sfx` type recall) for a cloud vertical-aware Document v5 reference pipeline. Uncalibrated horizontal evaluators both inflate Render CER on valid vertical outputs and miss unremoved vertical source kana.
2. **Fragmented Text vs. Pixel Evaluation:** Text-only metrics such as BLEU or COMET [@rei2020comet] ignore whether text removal damaged halftone screentones or left faint source-glyph halos, whereas full-image PSNR/SSIM [@wang2004ssim] conflates intended text replacement with unintended background drift outside text masks. On a descriptive 5-plate `CC0-1.0` export-codec calibration evaluated with `comic-loc-eval`, lossless `PNG/RGBA` compositing preserves `99.94%` unmasked bit-exact pixels (`78.45 dB` PSNR, `0.9992` RGB-mean SSIM) across `5/5` plates, whereas re-encoding the same outputs as JPEG Q85 (4:2:0) drops bit-exactness to `13.60%` (`35.95 dB` PSNR, `0.9745` SSIM; inferential paired bootstrap is reserved for $N \ge 30$ sweeps).
3. **Non-Standard Annotation Schemas and Cherry-Picked Denominators:** Comparing pipelines across papers is impeded when failed or timed-out pages are omitted from acceptance denominators, when intra-work style correlation is ignored by naive page-level significance tests, or when layered typography annotations lack strict validation for Unicode grapheme alignment and perspective geometry.

## State of the Field

General-purpose evaluation libraries address isolated slices of this workflow without coupling them to comic geometry: text-error toolkits (e.g., `jiwer`) compute flat string CER/WER without spatial polygon matching or reading-order Kendall-$\tau$; machine-translation libraries (e.g., `sacrebleu`, `unbabel-comet` [@rei2020comet]) evaluate plain text without visual erasure auditing; and full-frame image-quality libraries (e.g., `scikit-image`, `pyiqa`) compute global PSNR/SSIM/LPIPS without deriving unmasked artwork masks or mask-adjacent halo rings from `inpaint_polygons`. Conversely, open-source comic translation suites such as `manga-image-translator` and `BallonsTranslator` focus on inference and desktop editing rather than standardized offline evaluation. `comic-loc-eval` fills this gap by uniting polygon-masked artwork fidelity, three-rule cognate-safe ghost detection, Document v5 grapheme/convex-quad validation, and work-clustered paired bootstrap statistics in a single standalone MIT package designed for legally clean `CC0-1.0` benchmarks such as `ComicTrans-Open` and `Manga-OCR-Bench`.

# Architecture and Standalone Functionality

`comic-loc-eval` is engineered with strict modularity and zero mandatory proprietary API dependencies. All core scoring, geometry, image-fidelity, and statistical engines execute 100% locally on CPU or GPU:

- **`comic_loc_eval.docv5` (Layered Schema & Geometry Validator):** Parses and validates Document v5 (`schema_version = 5`) JSON payloads, enforcing singleton `original_image`/`inpainted_base` layer invariants in `layer_order`, strict Unicode Extended Grapheme Cluster boundary alignment for `blocks[].text.runs[]` `[start, end)` codepoint intervals, and signed cross-product convexity verification for four-point perspective quads (`blocks[].style.transform.warp.quad`, `[TL, TR, BR, BL]`).
- **`comic_loc_eval.detection` (Bipartite Matching & Layout Audit):** Implements maximum-weight 1:1 bipartite matching at configurable IoU thresholds ($\text{IoU} \ge 0.5$), computing precision, recall, missed-text rate, split/merge error rates, reading-order Kendall-$\tau$ and pairwise agreement, and protected-region violation checks against immutable artwork masks.
- **`comic_loc_eval.ocr_ghost` (Vertical-Aware Render CER & Three-Rule Ghost Detector):** Computes Unicode `NFC` CER and WER using pluggable vertical-capable manga OCR adapters (explicitly guarding against horizontal-only OCR misconfiguration on `vertical-rl` blocks). Implements a three-rule Residual Source-Text Ghost detector evaluated over 1:1 matched detection blocks: (i) source-exclusive Unicode `NFC` script leakage (e.g., Hiragana/Katakana in non-Japanese outputs, Hangul in non-Korean outputs), (ii) asymmetric source-versus-target similarity dominance gated by $\text{norm}(s) \neq \text{norm}(t)$ so valid cognates such as `"OK!"` are never penalized, and (iii) uncovered source-mask pixel stroke-residue detection.
- **`comic_loc_eval.artwork` (Dual Raw & Composited Unmasked Fidelity):** Derives exact unmasked background regions and `12 px` mask-adjacent ring neighborhoods from `inpaint_polygons`, computing lossless bit-exact unmasked pixel integrity, changed-pixel ratio ($\Delta E^*_{ab} > \tau$ using CIE76 Euclidean $\Delta E^*_{ab}$ under D65, default $\tau = 2.0$), maximum $\Delta E^*_{ab}$, PSNR, Gaussian-windowed RGB 3-channel mean SSIM [@wang2004ssim], and optional local perceptual LPIPS [@zhang2018lpips] over *both* raw model outputs and final composited outputs to isolate generative background drift from alpha-compositing halos.
- **`comic_loc_eval.metrics` (Glossary Adherence, Taxonomy, Optional COMET Hook & Clustered Bootstrap):** Provides exact glossary adherence scoring, structured aggregation over a 12-code mutually exclusive failure taxonomy (`D1`, `D2`, `R1`, `T1`–`T3`, `E1`–`E2`, `S1`, `L1`, `P1`, `O`), an **optional Python API hook (`compute_optional_comet_score`)** for neural MT scoring via COMET [@rei2020comet] (not invoked by the default offline CLI unless explicitly enabled by callers with `unbabel-comet` installed), and work-level clustered paired bootstrap resampling (default $B = 10{,}000$, 95% CI and two-sided $p$-value, intended for multi-work $N \ge 30$ sweeps) [@efron1993bootstrap] enforcing strict all-page denominators on Page-Level Zero-Edit Acceptance Rate.
- **`comic_loc_eval.runners` (Pluggable Offline & MCP Harness):** Supports directory-based evaluation of pre-rendered local outputs, Python callables wrapping open local pipelines (`RT-DETR`/`DBNet`/`LaMa`/open VLMs), and an optional standards-compliant Streamable HTTP Model Context Protocol [@mcp2025spec] adapter (`2025-11-25`) enabling uniform black-box evaluation of any MCP-compliant translation server (including `https://www.mangatranslate.com/developers/mcp/` as a reproducible reference specification).

# Reproducibility and Ongoing Research Use

`comic-loc-eval` (`https://github.com/MangaTranslate/comic-loc-eval`) ships with synthetic and `CC0-1.0`-compatible test fixtures verifying all six evaluation modules deterministically under continuous integration without requiring external network access or GPU hardware. The toolkit serves as the reference evaluation harness for the `CC0-1.0` `ComicTrans-Open` benchmark (pairing Digital Comic Museum Golden Age plates with commissioned hard-mode Japanese manga and Korean manhwa stress-test pages) alongside the open 24-plate `Manga-OCR-Bench v3.2` corpus (`https://github.com/MangaTranslate/manga-ocr-bench`, code `MIT` / plates & annotations `CC0-1.0`; `https://huggingface.co/datasets/MangaTranslate/manga-ocr-bench`; interactive explorer `https://huggingface.co/spaces/MangaTranslate/manga-ocr-bench-explorer`). Versioned end-to-end baseline sweeps over the expanded hard-mode CC0 split and Digital Comic Museum split are maintained as separate benchmark releases cleanly decoupled from the core evaluation library.

# Acknowledgements

We thank the maintainers of the Digital Comic Museum and the `CoMix` benchmark [@vivoli2024comix] for curating public-domain `CC0-1.0` Golden Age comic pages, and the broader document analysis and open-source OCR communities whose tools make reproducible visual localization research possible.

# References
