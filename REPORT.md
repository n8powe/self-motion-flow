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
