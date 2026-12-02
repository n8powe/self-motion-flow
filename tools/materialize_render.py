"""Materialize RGB, metric depth and dense forward flow for any fresh compact v2 render."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from export_camera_products import derive_flow

def export(root,out):
    for record in sorted(root.rglob("complete.json")):
        parent=record.parent;s=json.loads((parent/"scene.json").read_text())
        for cond in s["conditions"]:
            dest=out/s["split"]/parent.name/cond
            dest.mkdir(parents=True,exist_ok=False)
            for frame in sorted((parent/cond).glob("*.png")):shutil.copyfile(frame,dest/frame.name)
            with np.load(parent/f"cond_{cond}.npz") as bundle:
                depth=bundle["depth"];ids=bundle["instance"]
                np.save(dest/"depth_m.npy",depth);np.save(dest/"instance.npy",ids)
                for k in s["flow_steps"]:
                    flow=np.lib.format.open_memmap(dest/f"flow_k{k}.npy",mode="w+",dtype="float32",shape=(len(depth)-k,*depth.shape[1:],2))
                    valid=np.lib.format.open_memmap(dest/f"valid_k{k}.npy",mode="w+",dtype="bool",shape=flow.shape[:-1])
                    for t,packed in enumerate(bundle[f"occluded_k{k}"]):
                        occ=np.unpackbits(packed,count=depth[t].size).reshape(depth[t].shape).astype(bool)
                        flow[t],valid[t]=derive_flow(depth[t],ids[t],s,cond,t,k,occluded=occ)
                        key=f"reference_valid_k{k}_t{t}"
                        if key in bundle:valid[t]=np.unpackbits(bundle[key],count=depth[t].size).reshape(depth[t].shape)
                    flow.flush();valid.flush()
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("root",type=Path);ap.add_argument("out",type=Path)
    a=ap.parse_args();export(a.root,a.out)
