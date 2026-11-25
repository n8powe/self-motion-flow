"""Atomic compact writes and independent reference comparisons."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from smf.flow import derive_flow


@contextmanager
def atomic(path):
    path=Path(path)
    fd,name=tempfile.mkstemp(prefix=path.name+".", suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            yield f
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def json_write(path, record):
    with atomic(path) as f:
        f.write(json.dumps(record,indent=2,allow_nan=False).encode())


class ParentErrors:
    """Exact pooled quantile using only the upper tail needed for any valid count."""
    def __init__(self,scene):
        frames=scene["frames"]
        upper=len(scene["conditions"])*scene["reference_size"]**2*sum(max(frames-k,0) for k in scene["flow_steps"])
        self.capacity=int(np.ceil(upper*.001))+2
        self.tail=np.empty(0)
        self.count=0

    def add(self,errors):
        self.count+=errors.size
        values=np.concatenate((self.tail,errors))
        self.tail=(np.partition(values,-self.capacity)[-self.capacity:]
                   if values.size>self.capacity else values)

    def summary(self):
        if not self.count:
            return dict(valid_pixels=0,max_px=0.,p999_px=0.)
        ordered=np.sort(self.tail)
        pos=.999*(self.count-1) - (self.count-ordered.size)
        return dict(valid_pixels=self.count,max_px=float(ordered[-1]),
                    p999_px=float(np.interp(pos,np.arange(ordered.size),ordered)))


class CompactCondition:
    def __init__(self, fields):
        self.depth=np.stack([row[1] for row in fields]).astype(np.float32)
        if not np.all(np.isfinite(self.depth) & (self.depth>0)):
            raise ValueError("Invalid world/camera: incomplete depth")
        ids=np.stack([row[2] for row in fields])
        if ids.min() < -1 or ids.max() >= 255:
            raise ValueError("Instance outside compact schema")
        self.instance=np.where(ids<0,255,ids).astype(np.uint8)
        self.packed={}
        self.shapes={}
        self.stats={}

    def add(self,scene,cond,t,k,reference,valid,occluded,parent_errors=None):
        key=f"occluded_k{k}"
        self.packed.setdefault(key,[]).append(np.packbits(occluded))
        self.shapes[key+"_shape"]=(len(self.depth)-k,*occluded.shape)
        for dtype in (["float32","float16"] if scene.get("precision_trial") else ["float32"]):
            flow, derived_valid=derive_flow(self.depth[t].astype(dtype),self.instance[t],scene,cond,t,k,occluded=occluded)
            if dtype=="float32" and np.any(derived_valid!=valid):
                y,x=np.nonzero(derived_valid!=valid)
                endpoint=reference[y,x]+np.column_stack((x,y))
                upper=np.array([valid.shape[1]-1,valid.shape[0]-1])
                edge=np.minimum(np.abs(endpoint),np.abs(endpoint-upper)).min(axis=1)
                if (np.all(edge<=1e-3) and not np.any(occluded[y,x])
                        and np.all(np.linalg.norm(flow[y,x]-reference[y,x],axis=1)<=1e-3)):
                    packed=np.packbits(valid)
                    self.packed[f"reference_valid_k{k}_t{t}"]=packed
                    derived_valid=np.unpackbits(packed,count=valid.size).reshape(valid.shape).astype(bool)
            error=np.linalg.norm(flow[valid]-reference[valid],axis=-1)
            if dtype=="float32" and parent_errors is not None:
                parent_errors.add(error)
            record=self.stats.setdefault(dtype,dict(max_px=0.,worst_field_p999_px=0.,valid_disagreements=0))
            if error.size:
                record["max_px"]=max(record["max_px"],float(error.max()))
                record["worst_field_p999_px"]=max(record["worst_field_p999_px"],float(np.percentile(error,99.9)))
            record["valid_disagreements"]+=int(np.count_nonzero(valid!=derived_valid))

    def save(self,path):
        with atomic(path) as f:
            np.savez_compressed(f,depth=self.depth,instance=self.instance,**self.packed,**self.shapes)


def passes(s):
    return s["max_px"]<=1e-3 and s["worst_field_p999_px"]<=1e-4 and s["valid_disagreements"]==0
