# Numbers for manuscript preparation

Diagnostic-only entries; full v2 distributions await an approved release run.

Matched initial-image disagreement in each of the three v2 camera-mode smoke parents → 0 differing pixels in both target-present contrasts (phase_a/smoke.json, validation/summarize_phase_a.py, 6e871c0).

Independent EEVEE initial renders on the controlled translation fixture at 128 reference resolution → 2 of 65,536 RGB pixels differed, maximum 1 code level, both with and without persistent data (phase_a/smoke.json, validation/summarize_phase_a.py, 6e871c0). These independent-render counts describe the exploratory runs before introducing a common initial render.

Compact depth precision diagnostic → float32 passed 30/30 parents, maximum endpoint error 2.7541e-6 px and zero validity disagreements; float16 passed 0/30 (compact_phase1/summary.json, validation/compact_design.py, a665bf7).

Pre-resampling core, benchmark and mini size projections, median / P90 parent-size scenarios in decimal GB → 75.74 / 93.61, 28.91 / 31.25, and 2.46 / 3.02, respectively. All accepted random parents had zero visible non-target clutter; re-estimate on the final pilot (compact_phase1/parents.csv and summary.json, validation/compact_design.py, a665bf7).

Supplementary dense fixture → 29.12% mean visible clutter and 19.46 MB for one four-condition, 16-frame parent (compact_phase1/dense_challenge.json, validation/render_compact_stress.py and validation/compact_design.py, e5e846e).
