"""Blender geometry shared by placement diagnostics and the corrected sampler."""
import bpy
import numpy as np
from mathutils import Vector
from renderer import shape, bvh, collider, inside, set_target_pose, placement_check, reference
from worlds import pose

def build(s):
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        if not block.users:
            bpy.data.meshes.remove(block)
    walls=[]
    for spec in s["boxes"]:
        bpy.ops.mesh.primitive_cube_add(size=1,location=spec["center"])
        obj=bpy.context.object
        obj.dimensions=spec["size"]
        walls.append(obj)
    clutter=[shape(spec) for spec in s["diverse_objects"]]
    for i,obj in enumerate(clutter):
        obj["instance"]=i+1
    target=shape(dict(family=s["target_family"],seed=s["target_mesh_seed"],rotation=s["target_rotation"],**s["target"]))
    target["target"]=True
    bpy.context.view_layer.update()
    return walls,clutter,target

def clearance(body,path):
    lo,hi,tree,_=body
    if np.any(path.max(0)<lo-.06) or np.any(path.min(0)>hi+.06):
        return False
    for i,C in enumerate(path):
        nearest=tree.find_nearest(Vector(C))
        if nearest[0] is not None and nearest[3]<.06:
            return True
        if np.all((lo<=C)&(C<=hi)) and inside(tree,C):
            return True
        if i:
            delta=C-path[i-1]
            dist=np.linalg.norm(delta)
            if dist>1e-9 and tree.ray_cast(Vector(path[i-1]),Vector(delta/dist),dist)[0] is not None:
                return True
    return False

def visible(s,objects):
    tree,labels=bvh(objects)
    _,_,ids,hit=reference(dict(s,reference_size=64),0,tree,labels)
    return float((ids>0).mean()),bool(hit.all())

def old_accept(s,walls,clutter,target,conditions):
    path=np.array([pose(s,t)[1] for t in range(s["frames"])])
    if s.get("generator_version")=="v2":
        why=placement_check(s,walls+clutter,target,conditions)
        set_target_pose(target,s,"stationary",0)
        bpy.context.view_layer.update()
        if why:return why
    for objects,reason in [(walls,"camera-wall"),(clutter,"camera-clutter")]:
        if any(clearance(collider(obj),path) for obj in objects):return reason
    body=collider(target)
    if clearance(body,path) or clearance(body,path-np.arange(len(path))[:,None]*s["object_translation_per_frame"]):
        return "camera-target"
    if "rotating" in conditions:
        for t in range(len(path)):
            set_target_pose(target,s,"rotating",t)
            bpy.context.view_layer.update()
            if clearance(collider(target),path[t:t+2]):return "camera-target"
    return ""

def repair(s,requested,conditions,p_view):
    """Allocate the moving target first, then fit each clutter mesh around its swept path."""
    from collections import Counter
    from renderer import intersects
    from trajectories import unit
    rng=np.random.default_rng(np.random.SeedSequence([s["seed"],51123]))
    walls,clutter,target=build(s)
    bodies=[collider(o) for o in walls]
    room=bvh(walls)[0]
    path=np.array([pose(s,t)[1] for t in range(s["frames"])])
    C=path[0]
    R,_=pose(s,0)
    width,length,_=s["room_dimensions"]
    if any(clearance(body,path) for body in bodies):
        return "camera-wall"
    fixation=np.array(s["fixation_point"])-C if "fixation_point" in s else None
    def blocks_fixation(body):
        return fixation is not None and body[2].ray_cast(Vector(C),Vector(fixation).normalized(),np.linalg.norm(fixation)-1e-5)[0] is not None
    if fixation is not None:
        hit=room.ray_cast(Vector(C),Vector(fixation).normalized(),200)[0]
        if hit is None or np.linalg.norm(np.array(hit)-C-fixation)>1e-4:return "fixation-wall"
    retries=Counter()
    def view_position(half):
        xy=rng.uniform(-np.tan(np.deg2rad(half)),np.tan(np.deg2rad(half)),2)
        ray=unit(R@np.array([*xy,-1.]))
        hit=room.ray_cast(Vector(C),Vector(ray),200)
        if hit[0] is None or hit[3]<=.5:return None
        return C+ray*np.exp(rng.uniform(np.log(.5),np.log(hit[3])))
    original=dict(clutter_count=requested,target_speed_m_s=s["target_speed_m_s"],target_spin_deg_s=s["target_spin_deg_s"],
                  target_center=list(s["target"]["center"]),target_step=list(s["object_translation_per_frame"]),camera_speed_m_s=s["camera_speed_m_s"])
    def swept_hits(a,sweep,step,b):
        if np.any(np.minimum(sweep[1],b[1])-np.maximum(sweep[0],b[0])<=1e-6):return False
        return bool(sweep[2].overlap(b[2])) or a[2].ray_cast(Vector(b[3]),Vector(-step).normalized(),np.linalg.norm(step))[0] is not None
    structural_failures=Counter()
    for placement in range(21):
        if placement:
            retries["target-position"]+=1
            center=view_position(25)
            if center is None:
                structural_failures["no-far-surface"]+=1
                continue
            s["target"]["center"]=center.tolist()
        set_target_pose(target,s,"stationary",0)
        bpy.context.view_layer.update()
        start=collider(target)
        if any(intersects(start,b) for b in bodies):
            structural_failures["target-wall"]+=1
            continue
        if blocks_fixation(start) or clearance(start,path):
            retries["target-camera-or-fixation"]+=1
            continue
        rotations=[]
        if "rotating" in conditions:
            for spin_try in range(21):
                if spin_try:
                    retries["spin"]+=1
                    s["target_spin_deg_s"]=np.sign(original["target_spin_deg_s"])*np.exp(rng.uniform(np.log(10.),np.log(180.)))
                rotations=[]
                for t in range(1,len(path)):
                    set_target_pose(target,s,"rotating",t)
                    bpy.context.view_layer.update()
                    body=collider(target)
                    if any(intersects(body,b) for b in bodies):
                        structural_failures["rotation-wall"]+=1
                        break
                    if clearance(body,path[t:t+2]):break
                    rotations.append(body)
                else:break
            else:continue
        set_target_pose(target,s,"stationary",0)
        bpy.context.view_layer.update()
        for speed_try in range(21):
            if speed_try:
                retries["speed"]+=1
                s["target_speed_m_s"]=np.exp(rng.uniform(np.log(.1),np.log(5.)))
            for direction_try in range(21):
                if direction_try or speed_try:
                    retries["direction"]+=1
                    s["object_translation_per_frame"]=(unit(rng.normal(size=3))*s["target_speed_m_s"]/s["fps"]).tolist()
                step=np.array(s["object_translation_per_frame"])
                travel=step*(len(path)-1)
                swept=collider(target,travel)
                if any(swept_hits(start,swept,travel,b) for b in bodies):
                    structural_failures["translation-wall"]+=1
                    continue
                if not clearance(start,path-np.arange(len(path))[:,None]*step):break
            else:continue
            break
        else:continue
        break
    else:
        if structural_failures:
            return "target-placement-exhausted:"+structural_failures.most_common(1)[0][0]
        raise RuntimeError("Target retries exhausted solely on a nonstructural constraint; inspect this candidate")
    retained=[]; objects=[]; events=[]
    near_survivors=len(s["diverse_objects"])
    specs=list(s["diverse_objects"])
    while len(specs)<requested:
        i=len(specs)
        d=np.exp(rng.uniform(np.log(.15),np.log(min(width,length)*.2)))
        spec=dict(family=["blob","jagged","thin","layered"][i%4],center=[0,0,0],size=(d*rng.uniform(.4,1.8,3)).tolist(),
                  seed=int(rng.integers(1,2**31)),rotation=[0,0,float(rng.uniform(-np.pi,np.pi))])
        specs.append(spec);clutter.append(shape(spec))
    for i,(obj,spec) in enumerate(zip(clutter,specs)):
        aimed=rng.random()<p_view
        initial_size=list(spec["size"])
        bottom=collider(obj)[0][2]-obj.location.z
        for attempt in range(21):
            if attempt in (8,14):
                # Keep shape and aspect ratio while giving crowded views a smaller exemplar.
                obj.scale *= .5
                spec["size"]=(np.asarray(spec["size"])*.5).tolist()
                bpy.context.view_layer.update()
                bottom=collider(obj)[0][2]-obj.location.z
                retries["clutter-size-halved"]+=1
            if aimed:
                center=view_position(50)
            else:
                center=[rng.uniform(-.425*width,.425*width),rng.uniform(-.425*length,.425*length),-bottom]
            reason="no-far-surface"
            if center is not None:
                obj.location=center
                bpy.context.view_layer.update()
                body=collider(obj)
                if any(intersects(body,b) for b in bodies[:len(walls)]):reason="clutter-wall"
                elif any(intersects(body,b) for b in bodies[len(walls):]):reason="clutter-clutter"
                elif clearance(body,path):reason="camera-clutter"
                elif blocks_fixation(body):reason="fixation-clutter"
                elif intersects(start,body) or swept_hits(start,swept,travel,body) or any(intersects(r,body) for r in rotations):reason="clutter-target"
                else:
                    spec["center"]=list(map(float,center))
                    bodies.append(body); retained.append(spec); objects.append(obj)
                    obj["instance"]=len(objects)
                    break
            retries[reason]+=1
        else:
            events.append(dict(index=i,aimed=bool(aimed),tries=21,dropped=True,reason=reason))
            continue
        events.append(dict(index=i,aimed=bool(aimed),tries=attempt+1,dropped=False,initial_size=initial_size))
    s["diverse_objects"]=retained
    s["instance_mapping"]={"-1":"room/floor","0":"target",**{str(i+1):f"diverse_objects[{i}]" for i in range(len(objects))}}
    fraction,_=visible(s,walls+objects+[target])
    s.update(placement_policy="view-aware-v2",p_view=p_view,after_near_camera_count=near_survivors,requested_parameters=original,
             realized_parameters=dict(clutter_count=len(objects),target_speed_m_s=s["target_speed_m_s"],target_spin_deg_s=s["target_spin_deg_s"],
             target_center=s["target"]["center"],target_step=s["object_translation_per_frame"],camera_speed_m_s=s["camera_speed_m_s"]),
             placement_events=events,retry_counts=dict(retries),drops=requested-len(objects),visible_clutter_fraction=fraction,
             target_camera_speed_ratio=s["target_speed_m_s"]/s["camera_speed_m_s"])
    return ""
