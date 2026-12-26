"""Static assembly views and a glTF inspection model of the paper study.
Blender is launched from its CLI with --background --factory-startup.
"""

import argparse
import json
import sys
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
cli = argparse.ArgumentParser()
cli.add_argument("--source", type=Path, required=True)
cli.add_argument("--out", type=Path, default=Path("output/bench/P1/views"))
cli.add_argument("--width", type=int, default=1620)
cli.add_argument("--samples", type=int, default=20)
cli.add_argument(
    "--views",
    nargs="+",
    default=["slot", "vent", "separate", "eye", "sector", "cut", "cover"],
)
cli.add_argument("--export", action="store_true")
args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
args.out = args.out.resolve()
args.source = args.source.resolve()
args.out.mkdir(parents=True, exist_ok=True)


def place(label, data, group):
    obj = bpy.data.objects.new(label, data)
    group.objects.link(obj)
    return obj


def point(obj, target=(0, 0, 0)):
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def lamp(group, label, position, energy, tint, w, h):
    light = bpy.data.lights.new(label, "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y = w, h
    light.energy = energy
    light.color = tint
    a = place(label, light, group)
    a.location = position
    point(a)


def paper(page):
    mat = bpy.data.materials.new(page)
    mat.use_nodes = True
    surf = mat.node_tree.nodes["Principled BSDF"]
    surf.inputs["Roughness"].default_value = 0.73
    surf.inputs["Specular IOR Level"].default_value = 0.13
    ink = mat.node_tree.nodes.new("ShaderNodeTexImage")
    ink.location = (-425, 200)
    ink.image = bpy.data.images.load(
        str(args.source / (page + ".png")), check_existing=True
    )
    mat.node_tree.links.new(ink.outputs["Color"], surf.inputs["Base Color"])
    return mat


def unprinted_back(mat):
    """Keep glTF materials simple, then render the unprinted side white."""
    nodes = mat.node_tree.nodes
    ink = next(n for n in nodes if n.type == "TEX_IMAGE")
    mix = nodes.new("ShaderNodeMixRGB")
    mat.node_tree.links.new(
        nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"], mix.inputs[0]
    )
    mat.node_tree.links.new(ink.outputs["Color"], mix.inputs[1])
    mix.inputs[2].default_value = (0.85, 0.866, 0.895, 1.0)
    mat.node_tree.links.new(
        mix.outputs[0], nodes["Principled BSDF"].inputs["Base Color"]
    )


def panel(item, group, mat, shift):
    tri = np.asarray(item["vertices"]) * 0.001
    name = item["name"]
    data = bpy.data.meshes.new(name)
    data.from_pydata(
        tri.reshape(-1, 3).tolist(), [], np.arange(3 * len(tri)).reshape(-1, 3).tolist()
    )
    obj = place(name, data, group)
    data.materials.append(mat)
    layer = data.uv_layers.new(name="Paper")
    uv = np.asarray(item["print_mm"]).reshape(-1, 2)
    w, h = next(n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE").image.size
    uv[:, 0] *= 168 / 25.4 / w
    uv[:, 1] = 1 - uv[:, 1] * 168 / 25.4 / h
    for v, z in zip(layer.data, uv):
        v.uv = z
    if shift:
        obj.location = np.array(item["shift"]) * 0.001
    obj["pattern"] = item["page"]
    obj["category"] = item["part"]
    return obj


def pose(view, items):
    for ob in items:
        part = ob["part"]
        if view == "cut" and part in ("panel", "rim") and ob["side"] > 0:
            continue
        if view == "sector" and not ob["name"].startswith("B1"):
            continue
        if view == "eye" and part not in ("tube", "eye", "cell"):
            continue
        yield ob


def window(camera, objects, yaw, elev, ratio, padding):
    a, e = radians(yaw), radians(elev)
    location = Vector([cos(a) * cos(e), sin(a) * cos(e), sin(e)]) * 1.6
    camera.location = location
    point(camera)
    rot = camera.rotation_euler.to_quaternion()
    rotation = np.asarray(rot.to_matrix())
    bounds = []
    for o in objects:
        verts = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
        o.data.vertices.foreach_get("co", verts)
        m = np.asarray(o.matrix_world)
        world = verts.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        screen = world @ rotation
        bounds.extend([screen.min(axis=0), screen.max(axis=0)])
    lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
    centre = 0.5 * (lo + hi)
    camera.location = location + rot @ Vector((centre[0], centre[1], 0))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = (
        max((hi - lo)[0], (hi - lo)[1] * ratio) * padding / min(1.0, ratio)
    )


def render(view):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.length_unit = "MILLIMETERS"
    sc.render.engine = "CYCLES"
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.render.image_settings.file_format = "PNG"
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -0.58
    sc.render.film_transparent = view != "cover"
    sc.world = bpy.data.worlds.new("Sky")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.85, 0.91, 1.0, 1.0)
    bg.inputs[1].default_value = 0.35
    studio = bpy.data.collections.new("Studio")
    parts = bpy.data.collections.new("P1")
    sc.collection.children.link(studio)
    sc.collection.children.link(parts)
    camera = place("View", bpy.data.cameras.new("Projection"), studio)
    sc.camera = camera
    lamp(studio, "Main", (0.39, -0.36, 0.71), 6.6, (1, 0.948, 0.892), 0.57, 0.58)
    lamp(studio, "Top", (-0.11, -0.2, 0.37), 1.25, (0.95, 0.985, 1), 0.23, 0.38)
    lamp(studio, "Secondary", (0.59, 0.43, 0.14), 4.6, (0.797, 0.909, 1.0), 0.34, 0.53)
    lamp(studio, "Side", (-0.35, 0.32, 0.52), 7.2, (0.75, 0.876, 1.0), 0.24, 0.15)
    lamp(studio, "Eye", (-0.36, -0.43, 0.2), 3.7, (1.0, 0.96, 0.89), 0.37, 0.19)
    lamp(studio, "Fill", (0.21, -0.35, -0.18), 1.4, (0.85, 0.915, 1.0), 0.26, 0.24)
    variant = "vent" if view in ("vent", "cut") else "slot"
    details = json.loads((args.source / (variant + ".json")).read_text())
    mats = {}
    objects = []
    for it in pose(view, details):
        page = it["page"]
        if page not in mats:
            mats[page] = paper(page)
        objects.append(panel(it, parts, mats[page], view in ("eye", "separate")))
    bpy.context.view_layer.update()
    yaw, elev, ratio, pad = {
        "slot": (-61, 15, 1.08, 1.09),
        "vent": (-29, 34, 1.15, 1.09),
        "separate": (-34, 10, 0.94, 1.09),
        "cut": (-48, 27, 1.52, 1.09),
        "eye": (-25, 17, 1.83, 1.07),
        "sector": (-54, 32, 1.07, 1.09),
        "cover": (-60, 14, 1.25, 1.16),
    }[view]
    window(camera, objects, yaw, elev, ratio, pad)
    if view == "cover":
        wall = bpy.data.materials.new("Dark slate")
        wall.use_nodes = True
        surface = wall.node_tree.nodes["Principled BSDF"]
        surface.inputs["Base Color"].default_value = (0.025, 0.052, 0.095, 1.0)
        surface.inputs["Roughness"].default_value = 0.85
        bpy.ops.mesh.primitive_plane_add(size=3, location=(0, 0, -0.145))
        table = bpy.context.object
        table.name = "Surface"
        table.data.materials.append(wall)
    if args.export and view in ("slot", "vent", "separate"):
        bpy.ops.object.select_all(action="DESELECT")
        for ob in objects:
            ob.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(args.out / ("AIR-A-P1-" + view + ".glb")),
            export_format="GLB",
            export_apply=True,
            export_animations=False,
            use_selection=True,
            export_cameras=False,
            export_lights=False,
        )
    for mat in mats.values():
        unprinted_back(mat)
    sc.render.resolution_x = args.width
    sc.render.resolution_y = round(args.width / ratio)
    sc.render.filepath = str(args.out / (view + ".png"))
    bpy.ops.render.render(write_still=True)


for key in args.views:
    render(key)
