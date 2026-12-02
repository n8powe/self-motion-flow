# Self-motion flow

Learn optic flow from scenes where only the observer moves. Test whether a model detects an independently moving object when camera motion and scene geometry are held fixed.

<img src="images/camera-motion.gif" alt="A camera moves through a checkerboard room past stationary foreground objects" width="384">

Only the camera moves in this held-out room. Nearby objects shift farther across the image than the back wall. All 31 RGB frames are shown in order at 20 frames/s, slowed from the simulated 90 frames/s.

This synthetic dataset includes camera translation and rotation in rooms and open-floor worlds. Each matched test scene shows the same target absent, stationary, or moving. A stationary target can produce a strong flow boundary from depth alone, making it a useful control for object-motion detection.

![Rendered open-floor and enclosed-room scenes alongside their optic flow vectors and axial depth maps](images/scenes.png)

Two held-out scenes at the first interval of the moving-target condition. Yellow outlines mark the independently moving object. Arrows show renderer-derived image velocity at valid locations, with a speed key for each row. Both depth panels share a scale in meters. The first row is the downloadable matched scene.

## Try a matched scene

[Download the sample (.npz)](sample/matched_scene.npz) or clone this repository and run the example with Python and NumPy.

```sh
python -m pip install numpy
python example.py
```

The script verifies the sample, loads all three conditions, and prints target area and estimated-versus-reference flow error. The example is the first scene and first interval in the expanded test manifest.

## Full dataset

The release is packaged as one ZIP64 archive, `self-motion-flow-v1.zip` (82.30 GB, 76.65 GiB). The public download link is pending. [Check the archive SHA-256](self-motion-flow-v1.sha256). It includes all four splits, 106,400 model-grid fields with flow, depth and masks, 127,080 source RGB frames, and 106,400 corresponding physical reference records with metric depth and image displacement. Each scene also includes its geometry and camera path.

After downloading the ZIP, run the following from this repository. The preparer reads directly from the ZIP, writes only the requested arrays and checks each against the original frozen dataset's SHA-256. Preparing training and validation requires about 19.9 GB of extra disk space.

```sh
python prepare_archive.py self-motion-flow-v1.zip --out data --splits train validation
python train_heading.py --data data
```

The per-interval files under `DATA/fields/` can also be read independently. Native RGB PNGs and metric geometry are under `DATA/rendered/`. The archive README documents the coordinate conventions and array keys.

### Reproduce the geometry and coverage checks

The validation script reads the ZIP directly. It checks split membership and heading labels, independently projects source depth through the camera and target motion, and compares archived RAFT flow against geometric flow. Output CSVs identify each sampled scene and interval. The plotting script uses those tables and a matched example from the ZIP.

```sh
python -m pip install numpy scipy pillow matplotlib pandas
python validation/validate_release.py self-motion-flow-v1.zip --out results
python validation/figures.py self-motion-flow-v1.zip --results results --out figures
```

## Train a camera-heading predictor

The repository includes a small [supervised learning example](train_heading.py) that runs on CPU. Its inputs are measured flow and optionally depth. Its target is the **observer's 3D translation direction in the camera coordinate system at the start of the clip**. A heading of 0° points right, 90° forward, 180° left, and 270° backward. Positive elevation points up.

```sh
python train_heading.py
python train_heading.py --flow-only
python train_heading.py --save heading_model.npz
```

The tutorial contains one stationary-world field from each of 512 training scenes and 128 separate validation scenes. We spatially averaged the original estimated fields onto a 16 × 16 grid and converted flow to pixels/s on that grid. The readout pools the inputs onto an 8 × 8 grid, normalizes flow by its field RMS, then fits three outputs by ridge regression. Validation error is the angle between predicted and true heading, averaged within each scene and then across scenes. On the bundled subset the flow-and-depth example gives **22.53°**, flow alone gives **20.95°**, and predicting the training-set mean direction gives **95.48°**. These figures describe this linear tutorial on the bundled split.

The [NumPy loader](data.py) memory-maps the fields and looks up each label by its manifest row. It works with the bundled tutorial, the frozen full splits and v1-format generator output.

```python
from data import HeadingDataset

train = HeadingDataset("sample/heading", "train")
field, heading = train[0]       # (3, H, W), (3,)
flow, relative_inverse_depth = field[:2], field[2]
right, up, forward = heading
```

To train on a v1-format full or generated dataset, run `python train_heading.py --data PATH_TO_DATA`. The [subset builder](make_heading_sample.py) records source indices so the tutorial can be reproduced from the full arrays.

## Generate additional scenes with Blender

The [standalone generator](generator/generate.py) uses the procedural worlds, camera paths, textures, mesh ray casting and visibility checks from the 100k dataset. Run these commands from the repository root with Blender 4.3 on your path. The first command makes a test scene in all four v2 target conditions. The next two generate the stationary training and validation inputs for the heading example.

```sh
blender --background --factory-startup --python-exit-code 1 --python generator/generate.py -- --out generated/demo --split test --scenes 1 --frames 3
blender --background --factory-startup --python-exit-code 1 --python generator/generate.py -- --config v1 --out generated/tutorial --split train --scenes 16 --frames 3
blender --background --factory-startup --python-exit-code 1 --python generator/generate.py -- --config v1 --out generated/tutorial --split validation --scenes 8 --frames 3
python train_heading.py --data generated/tutorial
```

Matched v2 splits include a target that spins **in place**. Each parent has its own sampled spin rate. The following example overrides it. The target centre stays fixed in world space while the mesh and its texture rotate about world +Z. Camera motion continues. Positive speeds follow the right-hand rule and negative speeds reverse direction. The `stationary` condition remains the matched control. On training or validation splits this option explicitly introduces independent target motion.

```sh
blender --background --factory-startup --python-exit-code 1 --python generator/generate.py -- --config v2 --out generated/v2_spin --split test --scenes 1 --frames 6 --target-spin-deg-s 180
```

V2 uses metre-scale object-attached textures. Use `--reference-size` to change the square reference grid and `--no-shadows` to turn off area-light shadows. Scene and completion records include the generator version and configuration hash. Use `--config v1` to replay the earlier public sampler and world-space material at its original reference resolution. Reproducing archived deep100k parents requires their historic planner seeds (see REPORT.md).

New v2 outputs store native RGB PNGs, axial depth in metres (float32), instance labels (uint8), and bit-packed destination occlusion for each supported offset. Room and floor are encoded as 255 on disk. Target pixels have label 0. The per-parent scene record contains the camera poses, headings and target motion. Geometry below one decimal MB is included as a compressed mesh; the scene record specifies how to regenerate meshes. The old v1 samples and training tutorial retain their original format. New v2 training parents have stationary and translating conditions. Validation and test parents have all four conditions.

From the repository root, load an interval with NumPy and Pillow:

```python
from smf.flow import load_field

field = load_field(parent_dir, "translating", t=0, k=3)
flow_px = field["flow"]     # source-grid (u, v) displacement over the interval
valid = field["valid"]
target = field["instance"] == 0
```

For stored offsets the loader combines exact ray-cast occlusion with geometric endpoint bounds. For any other in-clip offset it tests endpoint depth against the nearest destination pixel and returns `approximate=True`. This approximation is sensitive to depth boundaries. The lower-level NumPy function `derive_flow(depth, instance, scene, cond, t, k, occluded=mask)` takes the decoded source-aligned occlusion mask explicitly. Camera poses and source depth alone cannot determine exact destination occlusion.

### Customize the training and test sets

Add `--moving-train` to generate two versions of each training scene with the same camera path and initial target position. The target stays stationary in one and translates independently in the other. For example:

```sh
blender --background --factory-startup --python-exit-code 1 --python generator/generate.py -- --out generated/mixed --split train --moving-train --scenes 16 --frames 6 --seed 721
```

This produces 160 fields from 16 independent scenes: 80 stationary and 80 moving. Use the manifest's `condition` column to select either group and `parent` to keep paired observations together. The published training set and the default training and validation commands contain only stationary worlds.

| Option | Effect |
| --- | --- |
| `--split` | Selects train, validation or test. V2 test renders absent, stationary, translating and rotating conditions for every camera path. |
| `--scenes` | Number of accepted parent scenes per split (default 4). |
| `--frames` | RGB frames per scene and condition (default 6). Each sequence yields one fewer flow interval, at 90 Hz. |
| `--seed` | Changes the reproducible set of layouts and trajectories (default 721). Each split has its own seed stream. |
| `--out` | Parent output directory. Use a fresh split destination for a new configuration. |

For experiments that require different stimulus distributions, edit [make_scene in worlds.py](generator/worlds.py). It defines room-size ranges, floor-only frequency, clutter counts and sizes, camera heading and step sizes, rotation probability, and target speed relative to camera speed. These are source-level settings shared by the generated splits. Camera step length is in metres per frame and rotation step is in radians per frame. Increasing room size changes the distribution of visible depths indirectly through the rendered geometry. Retain the modified generator with the new dataset to document its sampling design.

## Data

| Split | Flow fields | Independent parent scenes | Resolution |
| --- | ---: | ---: | ---: |
| Training | 100,000 | 20,000 | 128 × 128 |
| Validation | 1,000 | 200 | 128 × 128 |
| Original matched test | 1,800 | 120 | 64 × 64 |
| Expanded matched test | 3,600 | 40 | 128 × 128 |

Training and validation contain stationary worlds. Splits are disjoint by parent scene. In the original test there are 600 fields per target condition. In the expanded test there are 1,200 per condition. Repeated intervals and matched conditions share a parent. Use the scene as the resampling unit when estimating uncertainty.

## Sample format

The first axis follows the condition order in [metadata.json](sample/metadata.json). All depths correspond to the start of the flow interval.

| Array | Shape | Meaning |
| --- | --- | --- |
| `raw` | 3 × 3 × 128 × 128 | Estimated horizontal and vertical flow velocity in pixels/s, then estimated relative inverse axial depth. Flow uses RAFT and depth uses Depth Anything V2. |
| `reference_raw` | 3 × 3 × 128 × 128 | Renderer-derived flow velocity and relative inverse axial depth in the same units. |
| `occupancy` | 3 × 128 × 128 | Target coverage per pixel, ranging from 0 to 1. The stationary target also has an occupancy mask. |
| `valid` | 3 × 128 × 128 | Boolean renderer-derived validity for the reference flow. |

Positive horizontal flow points right and positive vertical flow points down in image coordinates. Multiply velocity by `dt_seconds` to obtain displacement across the interval. Inverse axial depth is divided by its per-field spatial mean. The arrays are supplied before training-set standardization. The original test uses a different pixel grid, so express velocities on a common grid before comparing their magnitudes across resolutions.

### V2 camera paths and interval fields

Use `--camera-mode isotropic` for full-sphere translations. `--camera-mode fixation` selects a forward floor point along the original view's downward vertical meridian. Set its angular range with `--fixation-eccentricity MIN MAX` and its minimum distance in metres with `--fixation-min-distance`. The renderer checks visibility in the initial scene. The optical axis follows that world point at zero roll. `--camera-mode locomotion` draws heading around camera forward from a von Mises?Fisher distribution. Use `--kappa` for concentration, `--walk-speed MIN MAX` for log-uniform m/s and `--gaze-pitch` for initial pitch in degrees (negative looks down).

Set `--fps` to change the sampling interval at fixed physical speeds. The default `--flow-steps 1,3,9` stores direct endpoint flow in reference-grid pixels, validity and occlusion only when the destination frame exists. Each reference includes an int16 instance map. Room and floor are ?1, target is 0, and clutter indices start at 1. Per-frame poses and camera-frame headings are in scene.json. Split manifests report source-interval heading. Rejected candidates have a reason record. Contact within one micrometre at a support plane is allowed. The translating-target collision test covers the continuous straight path; the rotating-target check uses the union of rendered poses.

### View-aware clutter placement

New v2 scenes retain the original draw of 0, 2, 5, 10, 20 or 35 requested objects. With default `--p-view 0.7`, each requested mesh independently enters the view-directed branch with probability 0.7. Its centre lies on a random ray in a 100° square frustum, with radial distance log-uniform from 0.5 m to the first room or floor hit. A ray without a reachable far surface is retried. The other branch samples room-plan coordinates and places the actual bottom of the mesh on the floor. Open-floor worlds use the same rule. The camera path and orientation are unchanged.

The target is allocated before clutter, so later meshes must clear its static, translating and rotating geometry as applicable. Conflicting meshes are re-placed up to 20 times after the initial proposal. The camera path and fixation sightline are protected. Scene records include requested and realized parameters, per-object attempts, drop reasons and the frame-zero visible clutter fraction on a 64 × 64 reference grid with the stationary target present. Use `validation/audit.py PATH_TO_SPLIT --out audit.json` to tabulate acceptance, count transitions and clutter visibility from the candidate log. A requested count measures placed scene complexity, while visible fraction measures the proportion of rays whose first hit is clutter.
## Compact v2 training products

The large RGB product supports image-only learning. The smaller supervised product contains the same RGB sequences plus dense forward optical flow, validity masks and axial depth in metres. It is nested within RGB and preserves the parent-level split. From the repository root, run the following with the verified compact v2 shard directory as CORE and a separate destination as OUT.

    python tools/export_camera_products.py CORE OUT rgb
    python tools/export_camera_products.py CORE OUT triplet100

Use triplet_all to expand the entire compact dataset. For new Blender worlds, generate a compact split and materialize its fields locally:

    blender -b --factory-startup --python-exit-code 1 -P generator/generate.py -- --config v2 --out my_compact --split test --scenes 100 --frames 16 --seed 931
    python tools/materialize_render.py my_compact my_dense

Displacements are (u,v) in pixels across the specified frame offset, with positive right and down. Use the corresponding valid mask when scoring flow. A scene_label of stationary includes clips in which the simulated moving target never occupied a pixel. Use simulated_condition to reconstruct the matched interventions.

### Load frame pairs in PyTorch

Install NumPy, Pillow and PyTorch in the environment used for training. Point the loader at the directory containing the product folders, or directly at the desired product folder. Keep each product's `clips.csv` beside its ZIP shards. Extraction is optional for other workflows; this loader reads directly from ZIP.

    datasets/
      rgb/clips.csv
      rgb/train_matched_0000.zip
      triplet100/clips.csv
      triplet100/train_matched_0000.zip

From the repository root:

    from torch.utils.data import DataLoader
    from smf.dataset import FlowPairs

    pairs = FlowPairs("datasets", product="triplet100", split="train_matched", offset=1)
    batch = next(iter(DataLoader(pairs, batch_size=4)))
    images, targets = batch["rgb"], batch["flow"]
    valid = batch["valid"]

RGB products return `rgb` and `next_rgb` as float32 tensors [3,H,W] in [0,1]. Triplet products additionally return source-frame axial `depth_m` [1,H,W], `flow` [2,H,W] in pixels per interval, boolean `valid` [H,W] and uint8 `instance` [H,W]. Each sample includes the parent ID, source frame, offset and both motion labels. Use `simulated_condition="stationary"` for physically stationary training scenes or `scene_label="stationary"` for the observable stationary class. Select `test_matched` or `fixation_test_matched` for held-out evaluation. A clip of T frames provides T minus offset pairs, all within that clip.

### Train a baseline

These examples train a small convolutional network for one epoch and report validation mean absolute error. CUDA is selected when available. Use a fresh checkpoint path for each run.

    python train_pairs.py --root datasets --task next_rgb --output runs/next_rgb.pt
    python train_pairs.py --root datasets --task flow --output runs/flow.pt
    python train_pairs.py --root datasets --task depth --output runs/depth.pt

Next-frame prediction uses a single RGB input. Flow uses two RGB frames and scores only valid flow components. Monocular depth uses the first RGB frame and reports error in metres. The defaults use the large RGB download for next-frame prediction and the 100-parent product for supervised tasks. For a quick installation check, append `--max-batches 1 --batch-size 2`. For a longer run, set `--epochs`, `--workers` and `--batch-size` as appropriate. Offsets of 1, 3 and 9 are supported.

