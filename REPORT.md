# Phase 0 — release provenance and generator timing

The public sampler reproduced all stored physical scene parameters in the sampled deep100k records when supplied with the archived **per-parent seed**, original candidate index, split and clip length. Running the public CLI with the historic master seed produces different worlds. Reproducing an archived render byte-for-byte remains untested.

## Inventory

Paths below are relative to the workspace containing this checkout.

| Component | Location |
|---|---|
| Public sampler, reference renderer and CLI | self-motion-flow/generator/{worlds,renderer,generate}.py |
| Bundled matched example | self-motion-flow/sample/matched_scene.npz and metadata.json |
| Historic planner and frozen candidate list | noise_deep9_100k_static_world_20261114/prepare_worlds.py and CONFIG/new_world_plan.json |
| Historic renderer and estimated-field assembly | noise_deep9_100k_static_world_20261114/{render_diverse,materialize_diverse,canonical128}.py |
| Legacy held-out parent selection and meshes | final_diverse_static90_20261112/prepare_diverse.py and CONFIG/scene_plan.json, drawing from workflow_runs/stationary_world_fullsphere_20261031/full/plan.json |
| Archive assembly and existing verification | dataset_release_20261123/{build_release.py,verification.json,self-motion-flow-v1.zip} |
| Estimator identifiers and historic settings | noise_deep9_100k_static_world_20261114/AUDIT/estimator_provenance.json |

The legacy examples trace to synthetic_fs_04200 and synthetic_fs_04201. The inspected selection script establishes the immediate source catalogue. It does not independently establish the upstream “npfoot1” attribution in the brief.

## Environment and available space

The probe imported torchvision's raft_large, confirmed CUDA availability and queried the device. The RAFT-Large V2 weight is in the user's .cache/torch/hub/checkpoints directory (raft_large_C_T_SKHT_V2-ff5fadd5.pth). The metric outdoor depth checkpoint exists at external_fbms_depth_20261109/models/depth_anything_v2_metric_vkitti_vits.pth. No indoor checkpoint appeared in that estimator directory. Neither estimator was run. Blender executable: C:/Program Files/Blender Foundation/Blender 4.3/blender.exe. Python executable: .venvs/rtx5080-cu128/Scripts/python.exe.

## Archive comparison

The following is the output of self-motion-flow-v2-phase0/probe.py, saved as probe.txt alongside it. It read the first two records of each archived split directly from the ZIP, compared the union of scene keys, and independently derived the public CLI seed. The free-space figure is a point-in-time reading for F:. Archive integrity is documented in the existing verification.json; only scene records were read for this audit.

~~~text
Python 3.11.9 torch 2.7.1+cu128 torchvision 0.22.1+cu128 cuda True GPU NVIDIA GeForce RTX 5080 MiB 16302
Blender Blender 4.3.2
archive bytes 82300937618 free bytes 23499816960
train deep100k_train_00000 train_00000_780924b6 cli_seed 3954631819 archived_seed 2013865142 differ id,parent,scene_hash,source_parent
train deep100k_train_00001 train_00001_7994c162 cli_seed 743020809 archived_seed 2039791970 differ id,parent,scene_hash,source_parent
validation deep100k_validation_00000 validation_00000_0ed3a9d2 cli_seed 4095859349 archived_seed 248752594 differ id,parent,scene_hash,source_parent
validation deep100k_validation_00001 validation_00001_4a2c6560 cli_seed 3782381274 archived_seed 1244423520 differ id,parent,scene_hash,source_parent
expanded_test deep100k_test_00000 test_00000_3ed786ff cli_seed 763189356 archived_seed 1054312191 differ id,parent,scene_hash,source_parent
expanded_test deep100k_test_00001 test_00001_707433e8 cli_seed 3627784911 archived_seed 1886663656 differ id,parent,scene_hash,source_parent
test diverse_test_00000 legacy synthetic_fs_04200
test diverse_test_00001 legacy synthetic_fs_04201
~~~

The historic planner draws successive parent seeds from a shared RNG. The public CLI derives each candidate from a SeedSequence containing master seed, split index and candidate index. For the six deep100k records the differing fields with archived seeds are identifiers and their dependent hash. The legacy split comes from a different planner. A compatibility mode should distinguish reproducing the public sampler from replaying the actual release.

## Timings

Single headless Blender process, public seed 721, six frames per condition, train followed by test. The instrumentation in self-motion-flow-v2-phase0/time_renderer.py bracketed calls in memory without editing the generator. Values below are seconds from timings.jsonl. Total covers render_scene including preflight and writes. BVH measures construction in the rendering pass. Source reference includes ray casting and its array bookkeeping. Visibility measures the destination ray loop. EEVEE includes PNG writes. Other setup, validation and compressed field writes account for the remaining time.

| Parent | Total | EEVEE | BVH | Source reference | Visibility |
|---|---:|---:|---:|---:|---:|
| train_00000_04ba15b8 | 16.806 | 16.246 | 0.011 | 0.196 | 0.257 |
| train_00001_61768b81 | 1.033 | 0.484 | 0.012 | 0.197 | 0.255 |
| test_00000_e10f2b86 | 3.648 | 1.631 | 0.131 | 0.588 | 0.754 |
| test_00001_6f640610 | 3.775 | 1.665 | 0.124 | 0.620 | 0.794 |

The first training parent had a large first-render cost. The matched test parents each rendered absent, static and moving conditions. blender.log confirms both splits finished. These short runs are baseline measurements at the current reference resolution. Larger reference grids, longer clips, rejection rates, estimator inference and concurrent disk writes require separate measurements before planning release generation.

## Risks and review point

The available disk space is smaller than the existing archive. Budget storage for raw renders, estimates and staging before the production plan. World-space texture coordinates and the mismatch between RGB and reference grids are visible in the code. Their effect on measured target motion still requires the paired photometric experiment. Keep the original and expanded tests separate in analyses. Preserve per-parent seed, candidate index and planner identity to make reproduction claims testable.

Phase 0 changed no generator or release files. No geometric implementation changed, so this phase used direct archive comparisons and end-to-end renders. No pytest suite was run and no manuscript TODO was filled. The next review decision is whether to proceed to Phase 1.

## Phase 1 — texture attachment and rotation in place

The v2 CLI adds a matched rotating condition on request. A target's centre is fixed in world coordinates. Its signed angular speed about world +Z is recorded in degrees per second. Each source target surface hit is advanced by the exact rigid rotation about the mesh origin, then projected from the next camera and checked against the destination BVH. Validation uses the same target orientations. The existing camera clearance preflight checks sampled poses; continuous swept-volume certification for rotating meshes is still open.

In generator/renderer.py the v2 material feeds both procedural patterns from object coordinates. Scale is applied to mesh coordinates and every world vertex checked to absolute tolerance 1e-6 m. A real open-floor CLI smoke test exposed float32 roundoff beyond that tolerance on a scale bake. In that case the renderer restores the original geometry, verifies it, and applies the metric scale in the shader. No material RNG draws were added. generator/worlds.py and generate.py supply the version, hashes, spin and configurable reference resolution. Default v2 references match RGB resolution; intrinsics derive from grid size and FOV. The completion record stores render and colour settings. The optional multi-interval flow extension is deferred.

Evidence below comes from self-motion-flow-v2-phase1/pytest.txt, raft.txt and cli_checked.log in the surrounding workspace. validation/render_registration_fixture.py fixes the camera trajectory, lighting, object and motion for the material comparison. RGB MAE is on [0,1], averaged over valid eroded target interiors of the first interval. At reference size 128, both material conditions use identical area-downsampled RGB.

| Material / grid | Motion | Geometric-warp MAE | Zero-flow MAE |
|---|---|---:|---:|
| World / 128 | Translation | 0.06459 | 0.01070 |
| Object / 128 | Translation | 0.00963 | 0.08795 |
| Object / 256 | Translation | 0.00643 | 0.09097 |
| Object / 256 | Rotation in place | 0.00583 | 0.02944 |

The phase-one RAFT check (raft_check.py, archived RAFT-Large weights, 20 updates on native RGB, output averaged and displacement scaled to 128) used the first interval and jointly valid target pixels. Mean geometric moving-minus-static vector magnitude was 2.7457 px/interval in both conditions. RAFT recovered 0.1166 before and 2.7380 after. These are measurements on one deliberately supra-pixel fixture; the subpixel regime and release-wide coverage remain open.

The five passing pytest cases cover ray/plane depth, analytic projected displacement and round trip at both resolutions, frame-zero pixel identity, independent analytic spin endpoints, warp residuals, and a floor texture radial-power histogram over three frames (bin fractions in pytest.txt). Run with BLENDER set to the executable and pytest validation/test_render_registration.py -s. The normal CLI smoke test also wrote all four conditions, eight consecutive reference fields and a completion record with shadows disabled. New external evidence and renders are under self-motion-flow-v2-phase1. No manuscript TODO was filled. The next phase is split-wide validation; its duration and storage need an estimate first.

## Round 2, Phase A — matched multi-interval generator

Implemented camera and motion sampling in generator/trajectories.py and generator/worlds.py, interval and rejection metadata in generator/generate.py, and collision, incidence and direct multi-offset reference handling in generator/renderer.py. See results/methods_facts.md for the sampling and validation rules. The frozen archive, phase-one results and manuscript were left intact. The new dataset has not been produced.

### Diagnostic results

Run artifacts are in the workspace sibling self-motion-flow-v2-round2-a; results/phase_a/smoke.json summarizes the final runs. All three camera modes completed through the normal generator entry point. The main benchmark used one 31-frame isotropic parent with four conditions at 256 square and offsets 1, 3 and 9. The fixation and locomotion smoke runs used four-frame clips. The three mode tests reused the same candidate seed sequence intentionally and must never be pooled as disjoint release splits.

| Stage | Seconds on benchmark parent |
|---|---:|
| Clearance and placement validation (timed separately) | 0.16 |
| Frame BVH construction | 0.07 |
| Source ray casting | 13.94 |
| EEVEE rendering and PNG output | 25.55 |
| Destination transport and visibility | 20.47 |
| Reference file writes | 6.12 |
| Renderer wall time after validation, including setup | 66.25 |

Source: results/phase_a/smoke.json, validation/summarize_phase_a.py. The first parent includes first-render overhead. The split size also includes the convenience array. A simple multiplication by the proposed pilot size gives 3.68 hours and 51.55 decimal GB, before estimator inference or evaluation. This single-parent extrapolation is an approval warning, not a scheduling estimate for the full release.

Pytest passed all 11 cases (results/phase_a/pytest.txt); the full regeneration test log is in the external run directory. Tests covered seeded v1 translation and rotation vectors bit-for-bit on 20 archived parents, explicit/fallback poses, heading direction, fps, fixation projection, plane and multi-step reprojection, placement, instance labels, texture registration and matched appearances. The optimized source collector retains the mathutils BVH and collects hits before NumPy conversion. All five sampled worlds had identical depth and projected endpoints versus the scalar collector (results/phase_a/backend.txt, validation/check_ray_backend.py).

Independent frame-zero renders occasionally differed by one RGB code level. Persistent data did not eliminate the difference (results/phase_a/smoke.json). Blender exposed no EEVEE seed control in its scene settings (results/phase_a/seed_controls.txt). The final path verifies equality of frame-zero geometry across target-present conditions then uses a common initial RGB image. The absent condition is independently rendered. All three smoke runs had zero pixel differences between target-present first frames. Validation caught a small obstacle entirely inside the translating target's swept volume in a regression fixture, and real proposals were rejected for clutter-wall intersection or occluded fixation. Acceptance bias, particularly for dense rooms, remains a pilot question. Phase B will evaluate image registration, signal strength and estimator accuracy across scenes.

## Round 4, Phase 1 — compact writer, loader and measured storage

The new plan supersedes the round-2 split sizes and dense-array storage estimates. Diagnostic parents are under F:/smf_v2/phase1_precision with separate seeds 4060101 (isotropic test), 4060102 (fixation test), and 4060103 (isotropic train). These are precision-test parents, not the production or design-pilot splits. The separate hand-constructed dense-room challenge is in the workspace sibling smf_compact_stress_evidence/dense.

smf/flow.py implements pure NumPy projection and exact validity with an explicit decoded occlusion mask. load_field reads that mask and RGB via Pillow. For an unstored offset it reports approximate visibility. generator/compact.py and renderer.py check the numeric depth after conversion, store all frames, pack masks and atomically write the condition bundle. The current entry point publishes completed temporary parent directories by rename. Parent failure aborts the run with a diagnostic rather than substituting another successful parent for a failed precision check. Older commits of this phase generated the first diagnostic groups while the summary fields and atomic publication code were being finalized; use the final code for subsequent runs. The release and packaging runners are separate future phases.

**Precision.** All 30 sampled parents passed with float32. Maximum endpoint error was 0.0000027541 px; the largest field-level 99.9th percentile was 0.0000022438 px. Validity disagreements: zero. No parent passed float16. Its largest endpoint error was 0.02101 px, with 286 differing validity classifications. The dense-room challenge gave 0.0000019075 px maximum error and zero validity disagreements with float32. Use float32. Source: results/compact_phase1/summary.json and dense_challenge.json, validation/compact_design.py.

**Sizing.** Decimal GB, using median or 90th-percentile parent byte count within each diagnostic group, multiplied by the requested number of parents. Validation uses the isotropic test distribution. Quantiles describe observed parent sizes, not statistical confidence intervals. Excludes future tar headers, top-level manifests, temporary estimator caches and packaging overhead.

| Split or download | Median-size projection | P90-size projection | Cap |
|---|---:|---:|---:|
| Isotropic test | 18.28 | 19.98 | |
| Fixation test | 6.98 | 7.27 | |
| Validation | 3.66 | 4.00 | |
| Training | 46.83 | 62.36 | |
| Core | 75.74 | 93.61 | 120 |
| Benchmark including validation | 28.91 | 31.25 | 40 |
| Mini | 2.46 | 3.02 | 5 |

Source: results/compact_phase1/parents.csv and summary.json. At measurement time the drive had 158.70 GB usable after the reserve. Mini membership is a subset of core. A separately retained mini archive would consume additional disk.

**Selection bias.** All 30 accepted random parents had zero visible non-target clutter. Thus the P90 values may change materially under Phase 2 resampling. Rejecting whole parents for object–wall collisions is a plausible contributor; each run wrote its rejection_counts.json. A separate controlled room with 15 clutter meshes had 29.12% visible clutter, a target initially at 1.6 m, translation at 4.9 m/s and spin at 179°/s. It occupied 19.46 MB for a 16-frame, four-condition parent. Its per-component byte counts are in dense_challenge.json. This challenge demonstrates that the format can represent crowded scenes. It does not measure how frequent they should be. Do not commit to production split sizes until the pilot has measured the corrected density distribution.

**Verification.** All 15 tests passed (results/compact_phase1/pytest.txt). They included the retained Phase A ray-cast parent, analytic plane displacement, bit-mask round trip, simulated interrupted atomic write, exact pooled-tail quantile, and previous generator tests. The dependency-isolated loader read the dense fixture using NumPy/Pillow, including approximate k=2 (loader.txt). The donor v1 archive and manuscript were read-only. Phase 2 should address placement retries first, then remeasure throughput.

## Phase 1b — where clutter disappeared

The diagnostic used a 16-frame isotropic matched design, master seed 5112301 and candidate indices 0 through 1999. Each arm used the same initial seed and world. The v1 arm means the historical public sampler with its camera/target checks, run at the diagnostic clip length. It is not a recount of the archived v1 release. The old-v2 arm adds the original whole-parent placement checks and v2 target dynamics. The repaired arm uses the new mesh retries and p_view=0.7. The census built actual triangulated Blender meshes and cast 64-square frame-zero rays with a stationary target; it used no EEVEE. Candidate rows (including rejected proposals), count cross-tables and room-area strata are in results/phase1b.

| BVH outcome | v1 sampler | Earlier v2 | Repaired v2 |
|---|---:|---:|---:|
| Accepted / 2,000 | 2,000 | 285 | 1,918 |
| Requested clutter-free among accepted | 17.3% | 97.5% | 17.2% |
| Accepted with positive request | 1,654 | 7 | 1,588 |
| Median visible fraction, positive request | 0.56% | 0% | 41.89% |
| 90th percentile, same denominator | 6.29% | 1.94% | 79.04% |
| Requested vs realized count KS, accepted | 0.136 | 0.021 | 0.119 |

**Selection, framing and labels.** Of 23,097 requested original meshes, 21,121 survived the near-camera discard. Of those, 15,599 intersected the floor, 4,970 intersected the camera frustum and 3,717 produced at least one visible pixel. The framing test clips mesh triangles against the sides of the forward frustum. A mesh in the frustum can still be occluded or fall between the reference rays. The earlier v2 checker discarded 1,644 entire worlds on a clutter–wall collision. The sampler had used half the nominal object height for placement; irregular and elongated mesh bottoms can extend below the floor. Original placement also sampled room coordinates independently of the view. The combination explains the sparse accepted set. In an independent EEVEE render the expected clutter, target and room rays had stored IDs 1, 0 and 255; 1,054 pixels carried the clutter ID. See framing.json, known_label.txt and census.json.

**Implementation.** generator/placement.py protects the target trajectory and camera path first, then fits each clutter mesh. This ordering assigns a clutter–target conflict to the new clutter mesh. The frame-zero frustum has 50° half-width on each axis; the alternative room-plan branch places the mesh's measured bottom on the floor. Requested and realized counts, branch, retries, terminal drop reasons and visibility are recorded. Camera orientation was held fixed. generator/generate.py now logs rejected as well as accepted candidates, so validation/audit.py can compute acceptance by room area, count and their cross-classification.

**Design gates.** The main isotropic census met the acceptance, control-prevalence and both visibility targets. Count KS exceeded the 0.05 ceiling. Only 69 accepted parents realized exactly 35 objects, versus 298 that requested 35. Extra BVH samples for storage weighting gave acceptance of 475/500 for isotropic training and 362/500 for fixation test. The fixation arm also missed the acceptance gate: 105 proposed floor fixation points were blocked by structural geometry and 33 candidates exhausted target placement against room surfaces. These are placement-stage estimates; full-render precision failures are counted separately.

**Proposed next comparison.** Test p_view=0.55 against 0.70 on the same seeds. Fewer meshes would need to share the forward volume; the current median and upper-tail visibility provide room to test that tradeoff. For fixation, draw from the portion of the permitted eccentricity range whose first structural hit is floor, recording failed proposals. Changing clutter p_view alone cannot resolve a wall blocking fixation. Neither change was applied. Keep the two comparisons separate and score count KS, visible fraction and target visibility for both.

**Evidence.** validation/clutter_census.py generated the paired rows; validation/clutter_frustum.py quantified framing and floor contacts; validation/check_rendered_clutter.py tested rendered IDs; validation/clutter_report.py and validation/audit.py generated the retained tables. The full pytest run passed 16 tests (results/phase1b/pytest.txt). The normal CLI also wrote and audited a compact matched parent (phase1b_evidence/cli_smoke in the workspace). Counts at the overlap stage are zero retained for a whole-parent placement rejection. A repaired parent rejected before placing clutter has no realized layout or visible-fraction measurement.

### Sixty stratified diagnostic parents

All 60 measurement parents completed, with five per density bin in each of isotropic test, fixation test and isotropic training. Frame-zero bins were zero, (0,10%], (10%,25%], and above 25% visible clutter. Source files: results/phase1b/stratified_parents.csv and stratified_summary.json (validation/stratified_clutter.py and validation/clutter_report.py). Raw diagnostic frames are under F:/smf_v2/phase1b_diagnostics.

All 60 passed float32, with zero validity disagreements, maximum error 0.00000703 px and worst field-level p99.9 of 0.00000563 px. None passed float16; its maximum error was 0.05854 px with 797 differing validity classifications. The median proportion of adjacent stationary-frame pixel pairs differing by a depth factor above 1.1 rose from 0.118% in clutter-free views to 1.459% in views above 25% clutter. Seven of the 60 targets had no visible pixels at frame zero, including one in the zero-clutter bin. This balanced diagnostic sample is not a prevalence estimate. Evaluate target visibility separately before using these parents as object-motion trials.

Of the placement attempts counted at the object level in these rendered parents, the view-directed branch retained 289 meshes and dropped 57, versus 146 retained and one dropped in the room-plan branch. The last reason was clutter–wall for 45 of 58 drops. This supports testing the proposed lower p_view without changing the current result.

| D13 download | Median-size GB | P90-size GB | Cap GB |
|---|---:|---:|---:|
| Core | 85.44 | 101.02 | 120 |
| Benchmark | 30.32 | 35.03 | 40 |
| Mini | 2.75 | 3.24 | 5 |

Each projection uses parent-size quantiles weighted by observed BVH stratum frequencies within mode; they are size scenarios, not confidence limits. The isotropic test/validation, fixation and training weights come from 1,918, 362 and 475 accepted BVH candidates respectively. Split-level estimates and component bytes by clutter bin are in stratified_summary.json. All projections fit the caps and current disk budget. Estimates exclude packaging and scratch copies. No release render or Phase 2 throughput run was launched.
## Production readiness

An interruption and restart trial completed 20 independent isotropic test parents in four verified shards. The final audit counted 80 condition clips, 1,280 RGB frames and 2,800 flow fields across the three offsets. All 20 parents passed geometric checks. The largest reference discrepancy was 0.0000242 pixels. A second invocation verified the completed run and exited successfully. Among parents requesting clutter, median visible clutter was 36.1% and the 90th percentile was 64.9%. The count KS was 0.25 in this small sample. The broader placement audit and its design misses remain the basis for the release decision. See results/production_preflight/dry_run/verified_split_counts.json.

## Revised pre-production sampler

On reserved candidate indices 5000–6999 (isotropic test) and 5000–5499 (fixation test and training), every mode passed the acceptance, count KS and visible-clutter gates. The same underlying seeds were paired across modes. Acceptance was 1923/2000, 459/500 and 483/500, respectively. Count KS was 0.0406, 0.0370 and 0.0331. Requested-zero shares were 17.5%, 15.9% and 15.9%. The revised method retries the downward-meridian fixation ray when the floor point lies beyond the room. Clutter objects still unplaced after eight or fourteen attempts are halved isotropically at those attempts. This adaptation makes the distribution of realized object size conditional on placement difficulty. The view-placement probability remains 0.70. These figures describe candidate selection, prior to rendering. See results/sampling_revision/gate.json.
