"""Static orthographic product views from the exported engineering solids.

blender -b --factory-startup --threads 2 --python-exit-code 1 \
 --python banks/render.py -- --models Q4-G4P T3 Q4
"""

import argparse
import sys
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

cli = argparse.ArgumentParser()
cli.add_argument("--root", type=Path, default=Path("output/bench/banks"))
cli.add_argument("--models", nargs="+", default=["Q4-G4P", "T3", "Q4"])
cli.add_argument("--samples", type=int, default=24)
cli.add_argument("--width", type=int, default=1600)
opt = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
opt.root = opt.root.resolve()


def place(key, data, loc, focus=None):
    obj = bpy.data.objects.new(key, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = loc
    if focus is not None:
        obj.rotation_euler = (
            (Vector(focus) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        )
    return obj


def light(name, at, target, size, power, color):
    box = bpy.data.lights.new(name, "AREA")
    box.energy = power
    box.size, box.size_y = size
    box.shape = "RECTANGLE"
    box.color = color
    place(name, box, at, target)


def coat(obj, color, roughness, metal):
    paint = bpy.data.materials.new(obj.name)
    paint.diffuse_color = (*color, 1.0)
    paint.use_nodes = True
    node = paint.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = paint.diffuse_color
    node.inputs["Roughness"].default_value = roughness
    node.inputs["Metallic"].default_value = metal
    obj.data.materials.clear()
    obj.data.materials.append(paint)


def camera(az, alt, ratio, pad, objects):
    a, h = radians(az), radians(alt)
    loc = Vector((cos(a) * cos(h), sin(a) * cos(h), sin(h))) * 1.4
    cam = place(
        "Ортографическая камера", bpy.data.cameras.new("Камера"), loc, (0.0, 0.0, 0.0)
    )
    rot = cam.rotation_euler.to_quaternion()
    bounds = []
    for obj in objects:
        coords = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        obj.data.vertices.foreach_get("co", coords)
        rigid = np.asarray(obj.matrix_world)
        points = coords.reshape(-1, 3) @ rigid[:3, :3].T + rigid[:3, 3]
        plane = points @ np.asarray(rot.to_matrix())
        bounds.extend([plane.min(0), plane.max(0)])
    bottom, top = np.min(bounds, axis=0), np.max(bounds, axis=0)
    x, y, _z = (top + bottom) * 0.5
    cam.location = loc + rot @ Vector((x, y - (top[1] - bottom[1]) * 0.018, 0.0))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = pad * max(top[0] - bottom[0], (top[1] - bottom[1]) * ratio)
    return cam


def draw(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = opt.samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 5
    sc.cycles.diffuse_bounces = 3
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -0.65
    sc.world = bpy.data.worlds.new("Фон")
    sc.world.use_nodes = True
    sky = sc.world.node_tree.nodes["Background"]
    sky.inputs[0].default_value = (0.75, 0.89, 1.0, 1.0)
    sky.inputs[1].default_value = 0.26
    bpy.ops.import_scene.gltf(
        filepath=str(opt.root / (name + ".glb")), merge_vertices=False
    )
    objects = [o for o in sc.objects if o.type == "MESH"]
    setup = {
        "Q4-G4P": (-38, 23, 1.97, 1.13),
        "Q4": (-74, 13, 2.22, 1.12),
        "T3": (-60, 20, 1.24, 1.20),
    }
    az, tilt, ratio, pad = setup[name]
    for obj in objects:
        if obj.name == "B_cassette":
            coat(obj, (0.041, 0.111, 0.149), 0.56, 0.025)
        elif obj.name == "B_mask":
            coat(obj, (0.69, 0.758, 0.771), 0.45, 0.15)
            obj.location.y -= 0.085
        elif obj.name == "B_gasket":
            coat(obj, (0.98, 0.355, 0.039), 0.49, 0.06)
            obj.location.y += 0.072
        else:
            raise ValueError(obj.name)
        obj.data.set_sharp_from_angle(angle=radians(26))
        for face in obj.data.polygons:
            face.use_smooth = True
    bpy.context.view_layer.update()
    sc.camera = camera(az, tilt, ratio, pad, objects)
    target = (0.0, 0.016, 0.015)
    light("Слева", (-0.34, -0.38, 0.5), target, (0.4, 0.29), 10, (0.854, 0.938, 1.0))
    light("Справа", (0.26, -0.20, 0.65), target, (0.38, 0.68), 6, (1.0, 0.94, 0.88))
    light("Сзади", (-0.05, 0.42, 0.24), target, (0.5, 0.15), 8, (0.85, 0.92, 1.0))
    light("Спереди", (0.13, -0.48, 0.04), target, (0.32, 0.18), 2, (1.0, 0.847, 0.695))
    floor = min((o.matrix_world @ Vector(c)).z for o in objects for c in o.bound_box)
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, floor - 0.00002))
    coat(bpy.context.object, (0.143, 0.196, 0.238), 0.65, 0.04)
    sc.render.resolution_x = opt.width
    sc.render.resolution_y = round(opt.width / ratio)
    sc.render.resolution_percentage = 100
    out = opt.root / "views"
    out.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(out / (name + ".png"))
    bpy.ops.render.render(write_still=True)


for model in opt.models:
    draw(model)
