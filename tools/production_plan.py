"""Print release readiness and nominal counts; actual counts come from verified shards."""
from pathlib import Path
import json
from run_split import MASTER,SPLITS

def main():
    root=Path(__file__).resolve().parents[1]
    cost=json.loads((root/"results/production_preflight/cost.json").read_text())
    sizes=json.loads((root/"results/phase1b/stratified_summary.json").read_text())["GB_median_p90"]
    lines=["# Compact v2 production plan","",
           "Proposed settings freeze the audited view-placement probability at 0.70. All numbers below are design targets or projections. Final observations belong in the release summary after checksum verification.","",
           "| Split | Parents | Conditions | Frames per clip | RGB frames | Projected GB (median / P90) |",
           "|---|---:|---:|---:|---:|---:|"]
    for split in ["test_matched","val_matched","fixation_test_matched","train_matched"]:
        sid,n=SPLITS[split]
        clips=2 if "train" in split else 4
        frames=10 if "train" in split else 16
        size=sizes[split]
        lines.append(f"| {split} | {n:,} | {clips} | {frames} | {n*clips*frames:,} | {size[0]:.2f} / {size[1]:.2f} |")
    lines+=["",f"Master seed {MASTER}. Release split IDs are 41, 42, 43 and 44 in the table order. Pilot IDs are 141, 143 and 144; the interrupted dry run uses 241. Candidate seeds are derived with NumPy SeedSequence([master, split_id, index]). Candidates retain the original index after rejections.","",
            f"One RTX 5080, one Blender process per runner. The observed single-process render time projects to {cost['sequential_render_hours']:.1f} hours before rejected-candidate overhead, startup, packaging and analysis. The earlier preflight measured {cost['free_GB']:.1f} GB free. The runner rechecks the live 15 GB reserve and the split budget.","",
            "Commands below assume PowerShell, a Python installation with NumPy, and the release repository as the working directory. Run one split at a time and audit it before starting the next.","","~~~powershell"]
    for split in ["test_matched","val_matched","fixation_test_matched","train_matched"]:
        lines.append(f"python tools/run_split.py {split} --out F:/smf_v2/core --batch 50")
        lines.append(f"python tools/summarize_release.py F:/smf_v2/core F:/smf_v2/reports/{split} {split}")
    lines+=["~~~","","A batch becomes a shard only after archive readback and checksum comparison. A saved shard manifest is the restart checkpoint. Interrupted staging stays separate. Each completed batch appends counts, rate, disk and ETA to progress.jsonl. A failed render is retried once unless it failed a scientific self-check. Keep the computer plugged in and set sleep on AC to Never in Windows power settings during the run.","",
            "Outstanding design decisions concern the realized clutter-count KS and fixation acceptance. The diagnostic census measured 0.119 against 0.05 and 72.4% against 90%, respectively. Target occlusion at frame zero should be reported with trial eligibility. Final checks must use release parents, independent of pilot and dry-run parents.",""]
    (root/"PLAN_v2.md").write_text("\n".join(lines),encoding="utf8")
if __name__=="__main__": main()
