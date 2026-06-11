# Feasibility Report: AI-Based Civil Engineering Price Estimator

**Prepared by:** M. Rashid
**Date:** June 11, 2026
**Sample document analyzed:** "Site Plan CIVIL SET — Truck Stop @ Longview" (paving plan, Triangle Engineering LLC)

---

## 1. What the client wants

A tool where a construction blueprint (PDF) is uploaded, and the system:

1. Reads the drawing, its legend, and its scale.
2. Identifies which areas are made of which material (sidewalk, light/heavy duty concrete, asphalt, etc.).
3. Calculates the area and volume of each material.
4. Multiplies by current material prices to produce a cost estimate.

**MVP scope (agreed):** Step 2 only — correctly identify and color each material region on the drawing.

## 2. Verdict: Feasible

The MVP is **achievable with low risk**. The full vision is achievable as well, with the understanding that final accuracy depends on the quality of the incoming drawing, so the production system should include a quick human review/approval step.

## 3. Evidence from the client's actual file

The sample PDF was analyzed programmatically. Key findings:

- **It is a vector (CAD-exported) PDF, not a scan.** The exact geometry — every line and shape with precise coordinates (~49,000 elements) — is readable by code. For files like this, material regions can be extracted near-exactly, without machine-learning guesswork.
- **The scale is machine-readable** (1" = 50'), and a graphic scale bar is present for verification.
- **The legend defines each material together with its thickness** (e.g., 4" sidewalk, 6"/10" heavy duty concrete). Once a region's area is known, volume and cost follow by simple arithmetic.

## 4. Technical approach

Two input types, two paths, one output:

| Input type | Method | Expected accuracy |
|---|---|---|
| CAD-exported (vector) PDF | Direct geometry extraction with code (no ML needed for region shapes) | Near-exact |
| Scanned / flattened PDF | Deep-learning segmentation (U-Net family), processed in tiles | Good, improves with data; human review recommended |

Cross-cutting components:

- **Legend-driven classification:** the system reads the legend printed on each drawing and matches region patterns against it, instead of memorizing one firm's drawing conventions. This is what makes the tool generalize across clients.
- **Self-generating training data:** vector PDFs allow ground-truth masks to be generated automatically, and hatch patterns are procedural, so unlimited synthetic training drawings can be created. This removes the usual "no dataset exists" blocker.
- **Vision-language model (e.g., Claude)** for reading text, legend labels, and scale notation.

## 5. Phased plan

| Phase | Scope | Duration (est.) |
|---|---|---|
| 0 — Proof of concept | Colored material overlay + area table for the client's sample PDF | ~1 week |
| 1 — MVP | General pipeline for vector PDFs: legend reading, region extraction, colored overlay + region polygons | 2–4 weeks |
| 2 — Scan support | Auto-generated + synthetic training data; train and integrate segmentation model | 3–6 weeks |
| 3 — Measurement & pricing | Scale verification, area/volume calculation, price database, cost report | 2–3 weeks |
| 4 — Review UI | Human verifies/corrects results with a click; corrections become training data | ongoing |

## 6. Risks and mitigations

1. **Drawing variability between firms.** Different companies use different patterns and layouts. *Mitigation:* legend-driven classification (read each drawing's own legend).
2. **Low-quality scans.** Blurry or skewed scans reduce model accuracy. *Mitigation:* heavy augmentation in training + the review UI as a safety net.
3. **Price accuracy is a data problem, not an AI problem.** Material prices vary by region and over time. *Mitigation:* a maintained price database; recommend the client owns/updates the price list.
4. **Exploded hatch geometry.** Even in vector PDFs, patterns are stored as thousands of small line fragments and must be clustered into regions — solvable, but it is engineering effort, not free.

## 7. Proposed tech stack

Python; PyMuPDF (PDF geometry extraction); OpenCV + Shapely (geometry processing); PyTorch with segmentation-models-pytorch (U-Net/DeepLab variants); Claude API (legend/scale/text reading); output as colored overlay PNG + polygon data (GeoJSON) + per-material area table.

## 8. Recommendation

Approve Phase 0 immediately: a one-week proof of concept on the client's own drawing, producing the colored material map and an area table. This gives a concrete demo for the client and a reliable basis for committing to the rest of the roadmap.
