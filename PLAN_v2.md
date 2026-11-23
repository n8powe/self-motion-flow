# Compact v2 production plan

Proposed settings freeze the audited view-placement probability at 0.70. All numbers below are design targets or projections. Final observations belong in the release summary after checksum verification.

| Split | Parents | Conditions | Frames per clip | RGB frames | Projected GB (median / P90) |
|---|---:|---:|---:|---:|---:|
| test_matched | 1,000 | 4 | 16 | 64,000 | 18.78 / 21.38 |
| val_matched | 200 | 4 | 16 | 12,800 | 3.76 / 4.28 |
| fixation_test_matched | 500 | 4 | 16 | 32,000 | 7.78 / 9.38 |
| train_matched | 10,000 | 2 | 10 | 200,000 | 55.12 / 65.99 |

Master seed 2026112401. Release split IDs are 41, 42, 43 and 44 in the table order. Pilot IDs are 141, 143 and 144; the interrupted dry run uses 241. Candidate seeds are derived with NumPy SeedSequence([master, split_id, index]). Candidates retain the original index after rejections.

One RTX 5080, one Blender process per runner. The observed single-process render time projects to 29.5 hours before rejected-candidate overhead, startup, packaging and analysis. The earlier preflight measured 172.9 GB free. The runner rechecks the live 15 GB reserve and the split budget.

Commands below assume PowerShell, a Python installation with NumPy, and the release repository as the working directory. Run one split at a time and audit it before starting the next.

~~~powershell
python tools/run_split.py test_matched --out F:/smf_v2/core --batch 50
python tools/summarize_release.py F:/smf_v2/core F:/smf_v2/reports/test_matched test_matched
python tools/run_split.py val_matched --out F:/smf_v2/core --batch 50
python tools/summarize_release.py F:/smf_v2/core F:/smf_v2/reports/val_matched val_matched
python tools/run_split.py fixation_test_matched --out F:/smf_v2/core --batch 50
python tools/summarize_release.py F:/smf_v2/core F:/smf_v2/reports/fixation_test_matched fixation_test_matched
python tools/run_split.py train_matched --out F:/smf_v2/core --batch 50
python tools/summarize_release.py F:/smf_v2/core F:/smf_v2/reports/train_matched train_matched
~~~

A batch becomes a shard only after archive readback and checksum comparison. A saved shard manifest is the restart checkpoint. Interrupted staging stays separate. Each completed batch appends counts, rate, disk and ETA to progress.jsonl. A failed render is retried once unless it failed a scientific self-check. Keep the computer plugged in and set sleep on AC to Never in Windows power settings during the run.

Outstanding design decisions concern the realized clutter-count KS and fixation acceptance. The diagnostic census measured 0.119 against 0.05 and 72.4% against 90%, respectively. Target occlusion at frame zero should be reported with trial eligibility. Final checks must use release parents, independent of pilot and dry-run parents.
