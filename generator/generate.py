"""Run inside Blender. Arguments following '--' are passed to this script."""

import argparse
import csv
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from renderer import render_scene
from compact import json_write
from trajectories import extend_scene
from worlds import make_scene, configure


def generate(args):
    conditions = ["absent", "static", "moving"] if args.split == "test" else ["static"]
    if args.split == "train" and args.moving_train:
        conditions = ["static", "moving"]
    if args.config == "v2":
        conditions = ["stationary","translating"] if args.split=="train" else ["absent","stationary","translating","rotating"]
    if args.target_spin_deg_s and "rotating" not in conditions:
        conditions.append("rotating")
    destination = args.out.resolve() / args.split
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.with_name(destination.name + ".partial")
    if destination.exists() or stage.exists():
        raise FileExistsError(f"Choose a fresh split destination: {destination}")
    stage.mkdir()
    intervals = args.frames - 1
    count = args.scenes * intervals * len(conditions)
    raw = None if args.config=="v2" else np.lib.format.open_memmap(stage / f"{args.split}_raw.npy", mode="w+",
                                    dtype=np.float32, shape=(count, 3, args.reference_size, args.reference_size))
    rows = []
    rejection_counts = {}
    accepted = 0
    split_id = ["train", "validation", "test"].index(args.split)
    for index in range(10 * args.scenes + 10):
        seed = int(np.random.SeedSequence([args.seed, split_id, index]).generate_state(1)[0])
        scene = make_scene(seed, args.split, index, args.frames)
        parent_path = stage / scene["id"]
        temporary = tempfile.TemporaryDirectory(dir=stage,prefix="staging_") if args.config=="v2" else nullcontext(str(parent_path))
        with temporary as tmp:
            directory = Path(tmp)
            directory.mkdir(exist_ok=True)
            try:
                spin, options = args.target_spin_deg_s or 0., None
                if args.config == "v2":
                    spin = extend_scene(scene, args)
                    options = dict(fps=args.fps, flow_steps=args.flow_steps, camera_mode=args.camera_mode,
                                   fixation_eccentricity=args.fixation_eccentricity,
                                   fixation_min_distance=args.fixation_min_distance, kappa=args.kappa,
                                   walk_speed=args.walk_speed, gaze_pitch=args.gaze_pitch,
                                   spin_override=args.target_spin_deg_s, frames=args.frames, storage="compact-v2", precision_trial=args.precision_trial)
                if args.config=="v2":
                    scene["mesh_recipe"] = "generator/renderer.py shape(); generator/worlds.py; use boxes, diverse_objects, target family, mesh seeds, scales and rotations in this record"
                    sampled = dict(clutter_count=len(scene["diverse_objects"]),target_speed_m_s=scene["target_speed_m_s"],
                                   target_spin_deg_s=spin,camera_speed_m_s=scene["camera_speed_m_s"])
                    scene.update(requested_parameters=sampled.copy(),realized_parameters=sampled.copy())
                configure(scene, args.config, args.reference_size, not args.no_shadows, spin, conditions, options)
                json_write(directory / "scene.json",scene)
                render_scene(scene, directory, conditions=conditions)
            except ValueError as error:
                if not str(error).startswith("Invalid world/camera"):
                    raise
                (directory / "rejected.json").write_text(json.dumps({"reason": str(error)}))
            if (directory/"failed.json").exists():
                with (stage/"failed_parents.jsonl").open("a") as f:
                    print(json.dumps(dict(parent=scene["id"],diagnostic=json.loads((directory/"failed.json").read_text()))),file=f)
                raise RuntimeError("Compact self-check failed; see failed_parents.jsonl")
            if (directory / "rejected.json").exists():
                rejected = json.loads((directory / "rejected.json").read_text())["reason"]
                reason = rejected["reason"] if isinstance(rejected, dict) else rejected
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                (stage / "rejection_counts.json").write_text(json.dumps(rejection_counts, indent=2))
                continue
            if args.config=="v2":
                directory.rename(parent_path)
                directory = parent_path
        for condition in conditions:
            for frame in range(intervals):
                name = f"{frame:04d}_reference.npz"
                if raw is not None:
                    with np.load(directory / condition / name) as field:
                        inv = 1.0 / field["depth"].astype(np.float64)
                        raw[len(rows), :2] = field["flow"].transpose(2, 0, 1) / field["dt"]
                        raw[len(rows), 2] = inv / inv.mean()
                h = scene.get("headings", [{}]*args.frames)[frame]
                rows.append(dict(array_index=len(rows), parent=scene["parent"],
                                 frame=frame, condition=condition,
                                 heading_az_deg=scene["heading_az_deg"],
                                 heading_el_deg=scene["heading_el_deg"], interval_az_deg=h.get("az_deg", ""),
                                 interval_unit_x=h.get("unit",[""]*3)[0], interval_unit_y=h.get("unit",[""]*3)[1],
                                 interval_unit_z=h.get("unit",[""]*3)[2], interval_el_deg=h.get("el_deg", ""), speed_ratio=scene.get("target_camera_speed_ratio","")))
        accepted += 1
        print(f"Accepted {accepted}/{args.scenes} {args.split} scenes", flush=True)
        if accepted == args.scenes:
            break
    if len(rows) != count:
        raise RuntimeError(f"Only {accepted} scenes passed the camera and visibility checks.")
    if raw is not None:
        raw.flush()
    del raw
    with (stage / f"{args.split}_manifest.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stage.rename(destination)
    print(f"Saved {count} reference fields in {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--seed", type=int, default=721)
    parser.add_argument("--scenes", type=int, default=4)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--moving-train", action="store_true",
                        help="Render matched stationary and independently moving targets for each training scene.")
    parser.add_argument("--config", choices=["v1", "v2"], default="v2")
    parser.add_argument("--reference-size", type=int, help="Square reference grid (default 256 for v2, 128 for v1)")
    parser.add_argument("--no-shadows", action="store_true", help="Disable area-light shadows")
    parser.add_argument("--target-spin-deg-s", type=float, help="Add matched rotation-only target about world +Z, signed degrees per second")
    parser.add_argument("--fps", type=int, default=90)
    parser.add_argument("--flow-steps", help="Comma-separated frame offsets; always include 1")
    parser.add_argument("--camera-mode", choices=["isotropic","locomotion","fixation"], default="isotropic")
    parser.add_argument("--fixation-eccentricity", type=float, nargs=2, default=[5.,35.], help="Downward meridian range in degrees")
    parser.add_argument("--fixation-min-distance", type=float, default=0.5)
    parser.add_argument("--kappa", type=float, default=8.)
    parser.add_argument("--walk-speed", type=float, nargs=2, default=[0.8,2.])
    parser.add_argument("--gaze-pitch", type=float, default=-15.)
    parser.add_argument("--precision-trial",action="store_true",help="Compare float16 depth against reference during compact self-check")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args.flow_steps = sorted(set(map(int,(args.flow_steps or ("1" if args.config=="v1" else "1,3,9")).split(","))))
    if min(args.flow_steps)!=1 or args.fps<1 or args.kappa<0 or not 0<args.walk_speed[0]<=args.walk_speed[1] or not 0<=args.fixation_eccentricity[0]<=args.fixation_eccentricity[1]<45 or args.fixation_min_distance<=0 or abs(args.gaze_pitch)>=90:
        parser.error("Invalid motion parameters")
    if args.config=="v1" and (args.camera_mode!="isotropic" or args.flow_steps!=[1] or args.fps!=90):
        parser.error("These options require v2")
    if args.reference_size is None:
        args.reference_size = 128 if args.config == "v1" else 256
    if args.config == "v1" and (args.reference_size != 128 or args.no_shadows or args.target_spin_deg_s):
        parser.error("Render overrides require --config v2")
    if args.reference_size < 2 or not np.isfinite(args.target_spin_deg_s or 0.):
        parser.error("Invalid reference size or spin rate")
    if args.frames < 2 or args.scenes < 1 or args.seed < 0:
        parser.error("Use at least one scene, two frames and a nonnegative seed.")
    if args.moving_train and args.split != "train":
        parser.error("--moving-train applies only to the train split.")
    generate(args)
