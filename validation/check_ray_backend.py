"""Compare hit collection with the original mathutils scalar reference on seeded worlds."""
from pathlib import Path
import sys,time
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from worlds import make_scene,project
from renderer import bvh,reference,shape
for j in range(5):
    s=make_scene(100+j,"test",j,4)
    s["reference_size"]=256
    s["generator_version"]="v2"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    objects=[]
    for spec in s["boxes"]:
        bpy.ops.mesh.primitive_cube_add(size=1,location=spec["center"])
        o=bpy.context.object
        o.dimensions=spec["size"]
        objects.append(o)
    for i,spec in enumerate(s["diverse_objects"]):
        o=shape(spec)
        o["instance"]=i+1
        objects.append(o)
    bpy.context.view_layer.update()
    tree,flags=bvh(objects)
    outputs=[]
    times=[]
    for use in [False,True]:
        s["fast_reference"]=use
        tick=time.perf_counter()
        outputs.append(reference(s,0,tree,flags))
        times.append(time.perf_counter()-tick)
    A,B=outputs
    valid=A[3]
    np.testing.assert_array_equal(A[2],B[2])
    np.testing.assert_array_equal(valid,B[3])
    dz=np.max(abs(A[1][valid]-B[1][valid]))
    df=np.max(abs(project(s,A[0][valid],3,256)[0]-project(s,B[0][valid],3,256)[0]))
    print("backend",j,"depth_m",dz,"endpoint_px",df,"seconds",*times,flush=True)
    assert dz<=1e-6 and df<=1e-5
