# Numbers for manuscript preparation

Diagnostic-only entries; full v2 distributions await an approved release run.

Matched initial-image disagreement in each of the three v2 camera-mode smoke parents → 0 differing pixels in both target-present contrasts (phase_a/smoke.json, validation/summarize_phase_a.py, 6e871c0).

Independent EEVEE initial renders on the controlled translation fixture at 128 reference resolution → 2 of 65,536 RGB pixels differed, maximum 1 code level, both with and without persistent data (phase_a/smoke.json, validation/summarize_phase_a.py, 6e871c0). These independent-render counts describe the exploratory runs before introducing a common initial render.

Compact depth precision diagnostic → float32 passed 30/30 parents, maximum endpoint error 2.7541e-6 px and zero validity disagreements; float16 passed 0/30 (compact_phase1/summary.json, validation/compact_design.py, a665bf7).

Pre-resampling core, benchmark and mini size projections, median / P90 parent-size scenarios in decimal GB → 75.74 / 93.61, 28.91 / 31.25, and 2.46 / 3.02, respectively. All accepted random parents had zero visible non-target clutter; re-estimate on the final pilot (compact_phase1/parents.csv and summary.json, validation/compact_design.py, a665bf7).

Supplementary dense fixture → 29.12% mean visible clutter and 19.46 MB for one four-condition, 16-frame parent (compact_phase1/dense_challenge.json, validation/render_compact_stress.py and validation/compact_design.py, e5e846e).

Phase 1b paired 2,000-candidate isotropic BVH census → earlier v2 accepted 285; repaired v2 accepted 1,918. Repaired accepted positive-request median/P90 visible clutter 41.89%/79.04%; requested-zero share 17.21%; requested versus realized count KS 0.1194 (phase1b/census.json, validation/clutter_census.py and validation/audit.py, 5981929).

Phase 1b original mesh audit → 21,121 meshes after near-camera filtering; 4,970 intersected the frame-zero frustum, 3,717 were visible at 64 square, 15,599 intersected the floor (phase1b/framing.json, validation/clutter_frustum.py and validation/clutter_report.py, 5981929).

Phase 1b stratified 60-parent diagnostic → 60/60 passed float32; maximum endpoint error 7.0233e-6 px and zero differing validity labels. Float16 passed 0/60. Median/P90 projected GB: core 85.44/101.02, benchmark 30.32/35.03, mini 2.75/3.24 (phase1b/stratified_summary.json, validation/clutter_report.py, 7d8cf4b).
