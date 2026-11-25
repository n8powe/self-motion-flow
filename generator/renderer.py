"""EEVEE RGB rendering and mesh ray-cast reference flow on a 90-degree camera."""
import json
import math
import time
import shutil
import sys
import io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compact import ParentErrors, CompactCondition, passes, atomic, json_write

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from worlds import pose, project, intrinsics, spin_matrix

def original_material(rng, name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    links = m.node_tree.links
    bsdf = n.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = 0.85
    bsdf.inputs['Specular IOR Level'].default_value = 0
    bsdf.inputs['Emission Strength'].default_value = 0.25
    coord = n.new('ShaderNodeTexCoord')
    checker = n.new('ShaderNodeTexChecker')
    checker.inputs['Scale'].default_value = float(rng.uniform(8, 24))
    checker.inputs['Color1'].default_value = (*rng.uniform(0.05, 0.3, 3), 1)
    checker.inputs['Color2'].default_value = (*rng.uniform(0.5, 0.9, 3), 1)
    noise = n.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = float(rng.uniform(30, 90))
    noise.inputs['Detail'].default_value = 2
    mix = n.new('ShaderNodeMixRGB')
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 0.6
    links.new(coord.outputs['Generated'], checker.inputs['Vector'])
    links.new(coord.outputs['Generated'], noise.inputs['Vector'])
    links.new(checker.outputs['Color'], mix.inputs[1])
    links.new(noise.outputs['Fac'], mix.inputs[2])
    links.new(mix.outputs[0], bsdf.inputs['Base Color'])
    links.new(mix.outputs[0], bsdf.inputs['Emission Color'])
    return m


def material(rng, name, attached):
    m = original_material(rng, name)
    nodes = m.node_tree.nodes
    links = m.node_tree.links
    coord = (nodes.new('ShaderNodeTexCoord').outputs['Object'] if attached else
             nodes.new('ShaderNodeNewGeometry').outputs['Position'])
    for node in nodes:
        if node.bl_idname in ['ShaderNodeTexChecker', 'ShaderNodeTexNoise']:
            links.new(coord, node.inputs['Vector'])
            node.inputs['Scale'].default_value = float(rng.uniform(0.5, 4) if node.bl_idname == 'ShaderNodeTexChecker' else rng.uniform(2, 12))
    return m


def shape(spec):
    family = spec['family']
    rng = np.random.default_rng(spec['seed'])
    if family == 'thin':
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.5, depth=1)
        o = bpy.context.object
    elif family == 'layered':
        bpy.ops.mesh.primitive_torus_add(major_radius=0.34, minor_radius=0.16, major_segments=24, minor_segments=10)
        o = bpy.context.object
    elif family == 'jagged':
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.5)
        o = bpy.context.object
        for v in o.data.vertices:
            v.co *= float(rng.uniform(0.65, 1.5))
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.5)
        o = bpy.context.object
        phase = rng.uniform(0, 2 * np.pi, 4)
        for v in o.data.vertices:
            p = v.co
            theta = math.atan2(p.y, p.x)
            phi = math.atan2(math.hypot(p.x, p.y), p.z)
            factor = 1 + 0.19 * math.sin(3 * theta + phase[0]) * math.sin(phi) ** 2 + 0.13 * math.cos(5 * phi + phase[1]) + 0.1 * math.sin(2 * theta + phase[2]) * math.sin(2 * phi)
            if family == 'twisted_star_unseen':
                factor += 0.18 * math.cos(7 * theta + 3 * phi) * math.sin(phi) ** 2
            v.co *= factor
        for polygon in o.data.polygons:
            polygon.use_smooth = True
    o.location = spec['center']
    o.rotation_euler = spec.get('rotation', [0, 0, 0])
    dims = np.array(spec['size']) * (np.array([0.12, 0.12, 3.0]) if family == 'thin' else 1)
    o.dimensions = dims
    bpy.context.view_layer.update()
    return o


def bake_scale(obj):
    bpy.context.view_layer.update()
    before = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    local = [v.co.copy() for v in obj.data.vertices]
    scale = obj.scale.copy()
    obj.data.transform(Matrix.Diagonal((*scale, 1.0)))
    obj.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    after = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    if not np.allclose(before, after, atol=1e-6, rtol=0):
        # At distant world positions Blender float32 transform roundoff can exceed
        # a micrometre. Preserve the original vertices and apply scale in the shader.
        obj.scale = scale
        for v, position in zip(obj.data.vertices, local):
            v.co = position
        bpy.context.view_layer.update()
        restored = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        np.testing.assert_allclose(restored, before, rtol=0, atol=1e-6)
        tree = obj.data.materials[0].node_tree
        metric = tree.nodes.new('ShaderNodeVectorMath')
        metric.operation = 'MULTIPLY'
        metric.inputs[1].default_value = scale
        for node in tree.nodes:
            if node.bl_idname in ('ShaderNodeTexChecker', 'ShaderNodeTexNoise'):
                source = node.inputs['Vector'].links[0].from_socket
                tree.links.new(source, metric.inputs[0])
                tree.links.new(metric.outputs['Vector'], node.inputs['Vector'])



def set_target_pose(target, s, condition, t):
    center = np.asarray(s['target']['center'])
    if condition in ('moving','translating'):
        center = center + np.asarray(s['object_translation_per_frame']) * t
    target.location = center
    target.rotation_euler = s['target_rotation']
    if condition == 'rotating' and t:
        initial = target.rotation_euler.to_matrix()
        target.rotation_euler = (Matrix(spin_matrix(s, t)) @ initial).to_euler()


def bvh(objects):
    vertices = []
    faces = []
    target_ids = []
    for obj in objects:
        obj.data.calc_loop_triangles()
        offset = len(vertices)
        vertices.extend([obj.matrix_world @ v.co for v in obj.data.vertices])
        tri = [tuple((offset + i for i in t.vertices)) for t in obj.data.loop_triangles]
        faces.extend(tri)
        target_ids.extend([obj.get('instance', 0 if obj.get('target', False) else -1)] * len(tri))
    return (BVHTree.FromPolygons(vertices, faces, all_triangles=True), np.asarray(target_ids))


def reference(s, t, tree, target_flags):
    R, C = pose(s, t)
    size = s["reference_size"]
    K = intrinsics(size, s["fov_deg"])
    yy, xx = np.mgrid[:size, :size]
    local = np.stack([(xx - K[0, 2]) / K[0, 0], -(yy - K[1, 2]) / K[1, 1], -np.ones_like(xx)], -1)
    rays = local @ R.T
    points = np.full((size * size, 3), np.nan)
    ids = np.full(size * size, -1)
    origin = Vector(C)
    if s.get("fast_reference", s.get("generator_version")=="v2"):
        # Keep the same mathutils kernel and float32 normalization; collect
        # all hits before converting to NumPy to avoid per-pixel assignments.
        cast = tree.ray_cast
        hits = (cast(origin,Vector(ray).normalized(),200) for ray in rays.reshape(-1,3))
        data = [(tuple(hit), idx) if hit is not None else ((np.nan,)*3,-1)
                for hit, _, idx, _ in hits]
        xyz, ids = zip(*data)
        points = np.asarray(xyz)
        ids = np.asarray(ids)
    else:
        for i, r in enumerate(rays.reshape(-1, 3)):
            hit, normal, idx, distance = tree.ray_cast(origin, Vector(r).normalized(), 200)
            if hit is not None:
                points[i] = hit
                ids[i] = idx
    points = points.reshape(size, size, 3)
    Z = -((points - C) @ R)[..., 2]
    if s.get("generator_version") == "v2":
        # Snap float32 BVH hits back to the exact source ray at measured axial Z.
        points = C + rays * Z[...,None]
    instance = np.full(size * size, -1, np.int16)
    take = ids >= 0
    instance[take] = target_flags[ids[take]]
    return (points, Z, instance.reshape(size, size), take.reshape(size, size))


def inside(tree, C):
    direction = Vector((1.0, 0.317, 0.193)).normalized()
    point = Vector(C)
    hits = 0
    for _ in range(100):
        hit, _, _, distance = tree.ray_cast(point, direction, 200)
        if hit is None:
            return hits % 2 == 1
        hits += 1
        point = hit + direction * 1e-05
    raise RuntimeError('Ray parity did not terminate')


def collider(obj, sweep=None):
    obj.data.calc_loop_triangles()
    vertices = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    faces = [tuple(t.vertices) for t in obj.data.loop_triangles]
    if sweep is not None:
        # Boundary of a translated solid is contained in the two end meshes
        # and the quads swept by its edges. Internal swept edges also lie in the solid.
        n = len(vertices)
        vertices = np.vstack([vertices, vertices+sweep])
        faces += [tuple(n+i for i in tri) for tri in faces]
        for edge in obj.data.edges:
            i,j = edge.vertices
            faces.extend([(i,j,n+j),(i,n+j,n+i)])
    return vertices.min(0), vertices.max(0), BVHTree.FromPolygons(vertices,faces,all_triangles=True), vertices[0]


def intersects(a,b):
    # Face contact at a support plane is permissible within Blender precision.
    if np.any(np.minimum(a[1],b[1])-np.maximum(a[0],b[0]) <= 1e-6):
        return False
    return bool(a[2].overlap(b[2])) or inside(a[2], b[3]) or inside(b[2], a[3])


def placement_check(s, objects, target, conditions):
    fixed = [collider(obj) for obj in objects]
    walls = len(s["boxes"])
    for i in range(walls,len(fixed)):
        for j in range(i):
            if intersects(fixed[i],fixed[j]):
                return "clutter-wall" if j<walls else "clutter-clutter"
    start = collider(target)
    if any(intersects(start, b) for b in fixed):
        return "stationary-target"
    if "translating" in conditions:
        travel = (s["frames"]-1)*np.array(s["object_translation_per_frame"])
        swept = collider(target, travel)
        # For containment of stationary geometry use the closed start mesh.
        # Entry into the swept region otherwise crosses a swept boundary.
        for b in fixed:
            if np.any(np.minimum(swept[1],b[1])-np.maximum(swept[0],b[0])<=1e-6):
                continue
            # A small obstacle can be fully enclosed by the swept solid.
            contained = start[2].ray_cast(Vector(b[3]),Vector(-travel).normalized(),np.linalg.norm(travel))[0]
            if contained is not None or swept[2].overlap(b[2]):
                return "translating-target-sweep"
    if "fixation_point" in s:
        C = np.array(s["camera_C0"])
        delta = np.array(s["fixation_point"])-C
        hit = bvh(objects+[target])[0].ray_cast(Vector(C),Vector(delta).normalized(),200)[0]
        if hit is None or np.linalg.norm(np.array(hit)-s["fixation_point"])>1e-4:
            return "fixation-floor-occluded"
    if "rotating" in conditions:
        for t in range(1,s["frames"]):
            set_target_pose(target,s,"rotating",t)
            bpy.context.view_layer.update()
            rotated = collider(target)
            if any(intersects(rotated,b) for b in fixed):
                return "rotating-target-frame"
    return None


def validate(s, conditions=None):
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        if block.users == 0:
            bpy.data.meshes.remove(block)
    objects = []
    for b in s['boxes']:
        bpy.ops.mesh.primitive_cube_add(size=1, location=b['center'])
        obj = bpy.context.object
        obj.dimensions = b['size']
        objects.append(obj)
    for spec in s['diverse_objects']:
        objects.append(shape(spec))
    target = shape(dict(family=s['target_family'], seed=s['target_mesh_seed'], center=s['target']['center'], size=s['target']['size'], rotation=s['target_rotation']))
    bpy.context.view_layer.update()
    background = bvh(objects)[0]
    if conditions is None:
        conditions = ['absent', 'static', 'moving'] if s['split'] == 'test' else ['static']
    if "camera_poses" in s and s.get("generator_version") == "v2":
        reason = placement_check(s, objects, target, conditions)
        if reason:
            return dict(passed=False, reason=reason)
    minimum = float('inf')
    for condition in conditions:
        velocity = np.asarray(s['object_translation_per_frame']) if condition in ('moving','translating') else np.zeros(3)
        for t in range(s['frames']):
            set_target_pose(target, s, condition, t)
            bpy.context.view_layer.update()
            active = objects + ([target] if condition != 'absent' else [])
            tree = bvh(active)[0]
            _, C = pose(s, t)
            nearest = tree.find_nearest(Vector(C))
            distance = float(nearest[3]) if nearest[0] is not None else float('inf')
            minimum = min(minimum, distance)
            if distance < 0.06:
                return dict(passed=False, reason='Camera clearance below0.06m', condition=condition, frame=t, minimum_clearance=minimum)
            for obj in active:
                bounds = np.array([obj.matrix_world @ Vector(v) for v in obj.bound_box])
                if ((C >= bounds.min(0)) & (C <= bounds.max(0))).all() and inside(bvh([obj])[0], C):
                    return dict(passed=False, reason='Camera inside closed geometry', condition=condition, frame=t, minimum_clearance=minimum)
            if t < s['frames'] - 1:
                _, end = pose(s, t + 1)
                delta = end - C
                length = float(np.linalg.norm(delta))
                if length > 1e-09 and background.ray_cast(Vector(C), Vector(delta / length), length)[0] is not None:
                    return dict(passed=False, reason='Camera segment crosses stationary geometry', condition=condition, frame=t, minimum_clearance=minimum)
                if condition != 'absent':
                    relative = delta - velocity
                    length = float(np.linalg.norm(relative))
                    if length > 1e-09 and bvh([target])[0].ray_cast(Vector(C), Vector(relative / length), length)[0] is not None:
                        return dict(passed=False, reason='Camera and target trajectories intersect', condition=condition, frame=t, minimum_clearance=minimum)
    return dict(passed=True, minimum_clearance=minimum)


def geometry_arrays(objects):
    vertices, triangles, instances = [], [], []
    for obj in objects:
        obj.data.calc_loop_triangles()
        offset = len(vertices)
        vertices.extend(tuple(obj.matrix_world @ v.co) for v in obj.data.vertices)
        triangles.extend(tuple(offset+i for i in tri.vertices) for tri in obj.data.loop_triangles)
        instances.extend([obj.get("instance",0 if obj.get("target",False) else -1)]*len(obj.data.loop_triangles))
    return dict(vertices=np.asarray(vertices,np.float32),triangles=np.asarray(triangles,np.int32),
                instance=np.asarray(instances,np.int16))


def save_geometry(path, objects):
    buf = io.BytesIO()
    np.savez_compressed(buf,**geometry_arrays(objects))
    if buf.tell()<1_000_000:
        with atomic(path) as f:
            f.write(buf.getbuffer())


def render_scene(s, root, conditions=None):
    attached = s["generator_version"] == "v2"
    size = s["reference_size"]
    tick = time.perf_counter()
    safety = validate(s, conditions)
    timing = dict(validation=time.perf_counter()-tick, bvh=0., source_rays=0., eevee_png=0., destination_flow_visibility=0., write_fields=0.)
    if not safety['passed']:
        (root / 'rejected.json').write_text(json.dumps(dict(parent=s['id'], scene_hash=s['scene_hash'], reason=safety)))
        return
    rng = np.random.default_rng(s['seed'])
    if conditions is None:
        conditions = ['absent', 'static', 'moving'] if s['split'] == 'test' else ['static']
    compact = s.get("storage")=="compact-v2"
    checks = {}
    parent_errors = ParentErrors(s) if compact else None
    first_present = None
    started = time.monotonic()
    for condition in conditions:
        dest = root / condition
        dest.mkdir(exist_ok=True)
        # Keep the same Blender meshes for all matched target-present conditions.
        # Rebuilding procedural meshes can change their triangle tessellation.
        if not attached or condition == 'absent' or first_present is None:
            bpy.ops.object.select_all(action='SELECT')
            bpy.ops.object.delete(use_global=False)
            for block in list(bpy.data.materials):
                bpy.data.materials.remove(block)
            for collection in [bpy.data.meshes, bpy.data.cameras, bpy.data.lights]:
                for block in list(collection):
                    if block.users == 0:
                        collection.remove(block)
            scene = bpy.context.scene
            scene.render.engine = 'BLENDER_EEVEE_NEXT'
            scene.render.resolution_x = scene.render.resolution_y = s["size"]
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = 'PNG'
            scene.render.image_settings.color_mode = 'RGB'
            scene.render.fps = s.get("fps",90)
            scene.render.use_persistent_data = attached
            scene.render.use_motion_blur = False
            scene.eevee.taa_render_samples = 64
            scene.world.color = (0.3, 0.3, 0.3)
            scene.view_settings.view_transform = 'Standard'
            rng = np.random.default_rng(s['seed'])
            objects = []
            for i, b in enumerate(s['boxes']):
                bpy.ops.mesh.primitive_cube_add(size=1, location=b['center'])
                o = bpy.context.object
                o.dimensions = b['size']
                o.data.materials.append(material(rng, f'background_{i}', attached))
                objects.append(o)
            for i, spec in enumerate(s['diverse_objects']):
                o = shape(spec)
                o["instance"] = i+1
                o.data.materials.append(material(rng, f'irregular_{i}', attached))
                objects.append(o)
            target_mat = material(rng, 'target', attached)
            target = None
            if condition != 'absent':
                target = shape(dict(family=s['target_family'], seed=s['target_mesh_seed'], center=s['target']['center'], size=s['target']['size'], rotation=s['target_rotation']))
                target.data.materials.append(target_mat)
                target['target'] = True
                objects.append(target)
            if attached:
                for obj in objects:
                    bake_scale(obj)
            bpy.ops.object.light_add(type='AREA', location=(0, 0, 3))
            bpy.context.object.data.use_shadow = s["shadows"]
            bpy.context.object.data.energy = 250
            bpy.context.object.data.size = 6
            bpy.ops.object.camera_add()
            camera = bpy.context.object
            scene.camera = camera
            camera.data.lens = 18 / math.tan(math.radians(s["fov_deg"] / 2))
            camera.data.sensor_width = 36
            camera.data.sensor_fit = 'HORIZONTAL'
            camera.data.clip_start = 0.03
            camera.data.clip_end = 200
        fields = []
        trees = []
        for t in range(s['frames']):
            R, C = pose(s, t)
            M = np.eye(4)
            M[:3, :3] = R
            M[:3, 3] = C
            camera.matrix_world = Matrix(M.tolist())
            if target is not None:
                set_target_pose(target, s, condition, t)
            bpy.context.view_layer.update()
            tick = time.perf_counter()
            tree, flags = bvh(objects)
            timing["bvh"] += time.perf_counter()-tick
            tick = time.perf_counter()
            if compact and condition=="stationary" and t==0:
                save_geometry(root/"geometry.npz",objects)
            fields.append(reference(s, t, tree, flags))
            timing["source_rays"] += time.perf_counter()-tick
            trees.append(tree)
            scene.render.filepath = str(dest / f'{t:04d}.png')
            tick = time.perf_counter()
            if attached and t == 0 and condition != 'absent' and first_present is not None:
                first_path, first_field, first_mesh, first_tree = first_present
                current_mesh = geometry_arrays(objects)
                for key in first_mesh:
                    np.testing.assert_array_equal(current_mesh[key], first_mesh[key])
                # A matched initial pose has one reference ray cast, shared across conditions.
                fields[0] = first_field
                trees[0] = first_tree
                shutil.copyfile(first_path, scene.render.filepath)
            else:
                bpy.ops.render.render(write_still=True)
                if attached and t == 0 and condition != 'absent':
                    first_present = (scene.render.filepath, fields[0], geometry_arrays(objects), tree)
            timing["eevee_png"] += time.perf_counter()-tick
        bundle = CompactCondition(fields) if compact else None
        for t in range(s['frames'] - 1):
            points, Z, instance, finite = fields[t]
            mask = instance == 0
            arrays = {}
            tick = time.perf_counter()
            for k in s.get("flow_steps",[1]):
                if t+k >= s["frames"]:
                    continue
                moved = points.copy()
                if condition in ('moving','translating'):
                    moved[mask] += k*np.asarray(s['object_translation_per_frame'])
                if condition == 'rotating':
                    center = np.asarray(s['target']['center'])
                    moved[mask] = (points[mask] - center) @ spin_matrix(s, k).T + center
                end, z = project(s, moved, t + k, size)
                yy, xx = np.mgrid[:size, :size]
                flow = end - np.stack([xx, yy], -1)
                R, C = pose(s, t + k)
                valid = finite & (z > 0) & (end[..., 0] >= 0) & (end[..., 0] <= size - 1) & (end[..., 1] >= 0) & (end[..., 1] <= size - 1)
                occluded = np.zeros((size, size), bool)
                indices = np.flatnonzero(valid)
                delta = moved.reshape(-1,3)[indices] - C
                distances = np.linalg.norm(delta, axis=1)
                origin = Vector(C)
                ray_cast = trees[t+k].ray_cast
                lengths = np.fromiter((ray_cast(origin, Vector(ray), 200)[3] or 0.
                                       for ray in delta/distances[:,None]), dtype=float, count=len(indices))
                occluded.ravel()[indices] = abs(lengths-distances) > 0.01 + 0.001*distances
                valid &= ~occluded
                if not np.isfinite(flow).all() or not np.isfinite(Z).all() or (Z <= 0).any():
                    raise ValueError('Invalid world/camera: reject; do not impute')
                if compact:
                    bundle.add(s,condition,t,k,flow,valid,occluded,parent_errors)
                    continue
                arrays.update({f"flow_k{k}": flow.astype("float32"), f"valid_k{k}":valid, f"occluded_k{k}":occluded})
            timing["destination_flow_visibility"] += time.perf_counter()-tick
            tick = time.perf_counter()
            if compact:
                continue
            np.savez_compressed(dest / f'{t:04d}_reference.npz', flow=arrays["flow_k1"], valid=arrays["valid_k1"],
                                occluded=arrays["occluded_k1"], depth=Z.astype("float32"), occupancy=mask,
                                K_rgb=intrinsics(s["size"],s["fov_deg"]), K_reference=intrinsics(size,s["fov_deg"]),
                                dt=1/s.get("fps",90), **(dict(instance=instance, **arrays) if attached else
                                dict(K_flow=intrinsics(size,s["fov_deg"]))))
            timing["write_fields"] += time.perf_counter()-tick
        if compact:
            checks[condition] = bundle.stats
            if not passes(bundle.stats["float32"]):
                json_write(root/"failed.json",dict(condition=condition,checks=checks))
                return
            bundle.save(root/f"cond_{condition}.npz")
    if "camera_poses" in s:
        from hashlib import sha256
        first = {c: sha256((root/c/"0000.png").read_bytes()).hexdigest()
                 for c in conditions if c != "absent"}
        if len(set(first.values())) > 1:
            # PNG metadata can differ. Compare decoded pixels before rejecting.
            images = []
            for c in first:
                image = bpy.data.images.load(str(root/c/"0000.png"),check_existing=False)
                images.append(np.array(image.pixels[:]).reshape(-1,4))
                bpy.data.images.remove(image)
            mismatch = sum(int(np.any(im != images[0],axis=1).sum()) for im in images[1:])
            if mismatch:
                raise RuntimeError(f"Frame-zero RGB mismatch: {mismatch} differing pixels")
    json_write(root / 'complete.json',dict(self_check_passed=True if compact else None,pooled_flow_error=parent_errors.summary() if compact else None,checks=checks,timing=timing, scene_hash=s['scene_hash'], generator_version=s['generator_version'], config_hash=s['config_hash'], render_settings=dict(shared_initial_rgb=attached, persistent_data=scene.render.use_persistent_data, samples=scene.eevee.taa_render_samples, motion_blur=scene.render.use_motion_blur, shadows=s['shadows'], view_transform=scene.view_settings.view_transform, display=scene.display_settings.display_device, look=scene.view_settings.look, exposure=scene.view_settings.exposure, gamma=scene.view_settings.gamma, world_color=list(scene.world.color)), conditions=conditions, wall_seconds=time.monotonic() - started, blender=bpy.app.version_string, reference='World-space triangulated BVH, source rays and destination visibility, axial Z'))
    print('PARENT_COMPLETE', s['id'], time.monotonic() - started, flush=True)
