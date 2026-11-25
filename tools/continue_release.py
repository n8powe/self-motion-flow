"""Wait for the revised pilot, verify it, render serially and audit all release splits."""
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

from run_split import ROOT, SPLITS
from summarize_release import summarize

sys.path.insert(0, str(ROOT / "validation"))
from photometric import run as registration
from release_sampling_gate import evaluate


def main(base):
    evidence = ROOT / "results/sampling_revision"
    if not evaluate(evidence):
        raise ValueError("Sampling targets failed")
    pilot = base / "revised_pilot"
    modes = ["test_matched", "fixation_test_matched", "train_matched"]
    pilot_names = ["pilot_" + mode for mode in modes]
    for name in pilot_names:
        manifest = pilot / name / "shards.json"
        while not manifest.exists() or sum(s["parents"] for s in json.loads(manifest.read_text())) < SPLITS[name][1]:
            log = manifest.parent / "blender.log"
            if log.exists() and time.time() - log.stat().st_mtime > 1800:
                raise RuntimeError(f"Pilot stopped making progress: {name}")
            time.sleep(30)
    report = base / "reports"
    pilot_stats = summarize(pilot, report / "pilot", pilot_names)
    extracted = base / "pilot_registration_inputs"
    for name in pilot_names:
        for shard in json.loads((pilot / name / "shards.json").read_text()):
            with tarfile.open(pilot / name / shard["tar"]) as tf:
                for member in tf:
                    path = Path(member.name)
                    if len(path.parts) < 2:
                        continue
                    if path.is_absolute() or ".." in path.parts or not member.isfile():
                        raise ValueError(f"Unexpected archive member {path}")
                    tf.extract(member, extracted / name)
    optical = registration(SimpleNamespace(root=extracted, out=report / "pilot_registration",
                                           offsets=[1,3,9], jump=.1, first_only=False))
    k1 = [row for row in optical if row["k"] == 1]
    if {row["region"] for row in k1} != {"background","stationary","rotating","translating"} or not all(row["within_005_px"] for row in k1):
        raise ValueError("Pilot registration gate failed")
    splits = ["test_matched", "val_matched", "fixation_test_matched", "train_matched"]
    projected = sum(SPLITS[name][1] * pilot_stats["pilot_" + ("test_matched" if name=="val_matched" else name)]["verified_bytes"] /
                    pilot_stats["pilot_" + ("test_matched" if name=="val_matched" else name)]["parents"] for name in splits)
    if projected > 120e9:
        raise ValueError(f"Pilot projection exceeds core cap: {projected}")
    for name in splits:
        subprocess.run([sys.executable, str(ROOT / "tools/run_split.py"), name, "--out", str(base / "core"), "--batch", "50"], check=True)
        summarize(base / "core", report / name, [name])
    print(json.dumps(summarize(base / "core", report / "full_release", splits), indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
