"""Geometric checks run in Blender, invoked by test_phase_a."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'generator'))
from renderer import bvh, collider, intersects, placement_check, shape
from worlds import make_scene

def cube(center, size):
    bpy.ops.mesh.primitive_cube_add(size=size, location=center)
    bpy.context.view_layer.update()
    return bpy.context.object

s = make_scene(1,'test',1,4)
floor = cube((0,0,-2),1)
target = cube((-2,0,0),0.5)
obstacle = cube((0,0,0),0.25)
s.update(boxes=[{}], target=dict(center=[-2,0,0]), target_rotation=[0,0,0],
         object_translation_per_frame=[2,0,0], target_spin_deg_s=2700)
assert placement_check(s,[floor,obstacle],target,["stationary"]) is None
assert placement_check(s,[floor,obstacle],target,["translating"])=="translating-target-sweep"
assert placement_check(s,[floor,obstacle,obstacle],target,["stationary"])=="clutter-clutter"
assert placement_check(s,[floor,floor],target,["stationary"])=="clutter-wall"
assert placement_check(s,[floor,target],target,["stationary"])=="stationary-target"
target.location=[0,0,0]
target.dimensions=[2.5,.1,.1]
s['target']['center']=[0,0,0]
obstacle.location=[0,.9,0]
bpy.context.view_layer.update()
assert placement_check(s,[floor,obstacle],target,["rotating"])=="rotating-target-frame"
print("PASS placement checks",flush=True)
