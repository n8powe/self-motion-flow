"""Explain low visibility using each original mesh against the forward camera frustum."""
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generator"))
from placement import build,bvh,collider
from renderer import reference,intersects
from worlds import make_scene,pose

def intersects_view(obj,R,C):
    vertices=(np.array([obj.matrix_world@v.co for v in obj.data.vertices])-C)@R
    x,y,z=vertices.T
    planes=np.stack([-z,-z-x,-z+x,-z-y,-z+y],axis=1)
    if np.any(planes.max(0)<0):return False
    if np.any((planes>=0).all(1)):return True
    obj.data.calc_loop_triangles()
    for tri in obj.data.loop_triangles:
        poly=planes[list(tri.vertices)]
        for j in range(5):
            if not len(poly):break
            clipped=[]
            for a,b in zip(poly,np.roll(poly,-1,axis=0)):
                if a[j]>=0:clipped.append(a)
                if (a[j]>=0)!=(b[j]>=0):
                    clipped.append(a+(a[j]/(a[j]-b[j]))*(b-a))
            poly=np.asarray(clipped)
        if len(poly):return True
    return False

def inspect(i):
    seed=int(np.random.SeedSequence([5112301,2,i]).generate_state(1)[0])
    s=make_scene(seed,"test",i,16)
    walls,clutter,target=build(s)
    tree,labels=bvh(walls+clutter+[target])
    _,_,ids,_=reference(dict(s,reference_size=64),0,tree,labels)
    R,C=pose(s,0)
    floor=collider(walls[0])
    return dict(index=i,clutter_meshes=len(clutter),meshes_intersecting_frustum=sum(intersects_view(o,R,C) for o in clutter),
                meshes_with_visible_pixels=int((np.unique(ids)>0).sum()),floor_intersections=sum(intersects(collider(o),floor) for o in clutter))

out,start,end=sys.argv[sys.argv.index("--")+1:]
with Path(out).open("x",newline="") as f:
    w=csv.DictWriter(f,["index","clutter_meshes","meshes_intersecting_frustum","meshes_with_visible_pixels","floor_intersections"])
    w.writeheader()
    for i in range(int(start),int(end)):w.writerow(inspect(i))
