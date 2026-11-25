"""Reconstruct geometric flow using axial depth and recorded camera-to-world poses."""
import json
from pathlib import Path

import numpy as np


def project_field(depth_t, instance_t, scene, cond, t, k):
    if k < 1 or t < 0 or t+k >= scene["frames"]:
        raise ValueError("Offset outside clip")
    z = np.asarray(depth_t, dtype=np.float64)
    height, width = z.shape
    if height != width or instance_t.shape != z.shape:
        raise ValueError("Expected matching square depth and instance images")
    y, x = np.indices(z.shape, dtype=np.float64)
    c, f = (width-1)/2, width/2
    src, dst = (scene["camera_poses"][i] for i in (t, t+k))
    local = np.stack(((x-c)*z/f, -(y-c)*z/f, -z), axis=-1)
    world = local @ np.asarray(src["R"]).T + src["C"]
    target = instance_t == 0
    if cond == "translating":
        world[target] += k*np.asarray(scene["object_translation_per_frame"])
    elif cond == "rotating":
        angle = np.deg2rad(scene["target_spin_deg_s"])*k/scene["fps"]
        cs, sn = np.cos(angle), np.sin(angle)
        rotation = np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])
        centre = np.asarray(scene["target"]["center"])
        world[target] = (world[target]-centre) @ rotation.T + centre
    elif cond not in ("absent","stationary"):
        raise ValueError(f"Unknown condition {cond}")
    camera = (world-dst["C"]) @ np.asarray(dst["R"])
    dst_z = -camera[...,2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = c + f*camera[...,0]/dst_z
        v = c - f*camera[...,1]/dst_z
    in_frame = (dst_z>0)&(u>=0)&(u<=width-1)&(v>=0)&(v<=height-1)
    return np.stack((u-x,v-y),axis=-1), in_frame, dst_z


def derive_flow(depth_t, instance_t, scene, cond, t, k, *, occluded=None):
    """Supply decoded occlusion, or a scene context containing occluded_k for this frame."""
    if occluded is None:
        occluded = scene.get("occluded_k")
    if occluded is None or occluded.shape != depth_t.shape:
        raise ValueError("Exact validity needs the source-aligned destination occlusion mask")
    flow, bounds, _ = project_field(depth_t,instance_t,scene,cond,t,k)
    return flow, bounds & ~np.asarray(occluded,dtype=bool)


def load_field(parent_dir, cond, t, k):
    from PIL import Image
    parent = Path(parent_dir)
    scene = json.loads((parent/"scene.json").read_text())
    if not (parent/"complete.json").exists():
        raise ValueError("Incomplete parent")
    if cond not in scene["conditions"] or not 0<=t<t+k<scene["frames"]:
        raise ValueError("Unavailable condition or interval")
    with np.load(parent/f"cond_{cond}.npz") as data:
        depths = data["depth"]
        z, labels = depths[t], data["instance"][t]
        key = f"occluded_k{k}"
        approximate = key not in data
        if approximate:
            flow,bounds,dst_z = project_field(z,labels,scene,cond,t,k)
            y,x = np.indices(z.shape)
            endpoint = flow + np.stack((x,y),axis=-1)
            u,v = np.rint(endpoint[bounds]).astype(int).T
            valid = bounds.copy()
            valid[bounds] = dst_z[bounds] <= depths[t+k,v,u] + 0.01 + .001*dst_z[bounds]
        else:
            shape = tuple(data[key+"_shape"])
            if shape != (len(depths)-k,*z.shape):
                raise ValueError("Occlusion dimensions disagree with depth")
            occ = np.unpackbits(data[key][t],count=z.size).reshape(z.shape).astype(bool)
            flow,valid = derive_flow(z,labels,scene,cond,t,k,occluded=occ)
            reference_key=f"reference_valid_k{k}_t{t}"
            if reference_key in data:
                valid=np.unpackbits(data[reference_key],count=z.size).reshape(z.shape).astype(bool)
    def rgb(frame):
        with Image.open(parent/cond/f"{frame:04d}.png") as im:
            return np.asarray(im.convert("RGB"))
    return dict(rgb_t=rgb(t),rgb_tk=rgb(t+k),depth=z,instance=labels,flow=flow,valid=valid,approximate=approximate)
