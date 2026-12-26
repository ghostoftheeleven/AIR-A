"""Static engineering views generated from the exported design meshes.

blender -b --factory-startup --threads 4 --python-exit-code 1 \
  --python prototype/render_bench.py -- --render assembled exploded section
"""
import sys
import argparse
from pathlib import Path
from math import cos,radians,sin
import json
import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode=True
cli=argparse.ArgumentParser()
cli.add_argument("--source",type=Path,default=Path("output/bench/mechanical"))
cli.add_argument("--out",type=Path,default=Path("output/bench/views"))
cli.add_argument("--render",nargs="+",default=["assembled","section","exploded"])
cli.add_argument("--resolution",type=int,default=1680)
cli.add_argument("--samples",type=int,default=32)
cli.add_argument("--save",action="store_true")
args=cli.parse_args(sys.argv[sys.argv.index("--")+1:])
args.out=args.out.resolve()
args.out.mkdir(exist_ok=True,parents=True)
args.source=args.source.resolve()
data=json.loads((args.source/"assembly.json").read_text())
descriptions={a["name"]:a for a in data["parts"]}


def finish(title,color,roughness,metal=0):
    mat=bpy.data.materials.new(title)
    mat.diffuse_color=(*color,1.)
    mat.use_nodes=True
    node=mat.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value=mat.diffuse_color
    node.inputs["Roughness"].default_value=roughness
    node.inputs["Metallic"].default_value=metal
    return mat


def place(name,data,collection):
    item=bpy.data.objects.new(name,data)
    collection.objects.link(item)
    return item


def aim(obj,target):
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()


def softbox(name,at,color,power,w,h):
    lamp=bpy.data.lights.new(name,"AREA")
    lamp.energy=power
    lamp.color=color
    lamp.shape="RECTANGLE"
    lamp.size=w;lamp.size_y=h
    obj=place(name,lamp,studio)
    obj.location=at
    aim(obj,(0.,0.,0.))


def window(camera,objects,yaw,elev,ratio,padding):
    a,e=radians(yaw),radians(elev)
    location=Vector([cos(a)*cos(e),sin(a)*cos(e),sin(e)])*1.6
    camera.location=location
    aim(camera,(0,0,0))
    rot=camera.rotation_euler.to_quaternion()
    rotation=np.asarray(rot.to_matrix())
    bounds=[]
    for o in objects:
        verts=np.empty(len(o.data.vertices)*3,dtype=np.float32)
        o.data.vertices.foreach_get("co",verts)
        m=np.asarray(o.matrix_world)
        world=verts.reshape(-1,3)@m[:3,:3].T+m[:3,3]
        screen=world@rotation
        bounds.extend([screen.min(axis=0),screen.max(axis=0)])
    lo,hi=np.min(bounds,axis=0),np.max(bounds,axis=0)
    centre=.5*(lo+hi)
    camera.location=location+rot@Vector((centre[0],centre[1]-.015*(hi[1]-lo[1]),0))
    camera.data.type="ORTHO"
    camera.data.ortho_scale=max((hi-lo)[0],(hi-lo)[1]*ratio)*padding
    return centre


def assembly(key):
    global studio
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.unit_settings.system="METRIC"
    sc.unit_settings.length_unit="MILLIMETERS"
    sc.render.engine="CYCLES"
    sc.cycles.samples=args.samples
    sc.cycles.use_denoising=True
    sc.cycles.max_bounces=6
    sc.cycles.diffuse_bounces=3
    sc.cycles.use_adaptive_sampling=True
    sc.cycles.adaptive_threshold=.015
    sc.render.image_settings.file_format="PNG"
    sc.render.resolution_percentage=100
    sc.view_settings.view_transform="AgX"
    sc.view_settings.look="AgX - Medium High Contrast"
    sc.view_settings.exposure=-.64
    sc.world=bpy.data.worlds.new("Фон")
    sc.world.use_nodes=True
    bg=sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value=(.85,.91,1.,1.)
    bg.inputs[1].default_value=.26
    studio=bpy.data.collections.new("Студия")
    sc.collection.children.link(studio)
    camera=place("Камера",bpy.data.cameras.new("Камера"),studio)
    sc.camera=camera
    colors={
        "face":finish("A · Лицевая сторона",(.82,.84,.83),.39,.06),
        "flank":finish("B · Боковая сторона",(.52,.63,.695),.4,.04),
        "mask":finish("Сменный образец шва",(.88,.315,.044),.39,.14),
        "screen":finish("Светоловушка",(.029,.047,.064),.51,.02),
        "steel":finish("Крепёж",(.55,.61,.62),.26,.84),
        "seal":finish("Уплотнение",(.028,.036,.039),.74),
        "brass":finish("Закладная гайка",(.67,.475,.132),.26,.69),
        "fan":finish("F0 · Условный габарит",(.064,.102,.127),.34,.1),
    }
    cross=finish("Плоскость разреза",(.92,.378,.035),.45,.12)
    suffix={"section":"-section","exploded":"-exploded"}.get(key,"")
    file=args.source/("AIR-A-B1"+suffix+".glb")
    bpy.ops.import_scene.gltf(filepath=str(file),merge_vertices=False)
    objects=[o for o in sc.objects if o.type=="MESH"]
    for o in objects:
        desc=descriptions[o.name]
        mat=colors[desc["material"]]
        o.data.materials.clear()
        o.data.materials.append(mat)
        o["code"]=desc["code"]
        o["assembly_group"]=desc["group"]
        if key=="section":
            o.data.materials.append(cross)
            poly=o.data.polygons
            centres=np.empty(3*len(poly),dtype=np.float32)
            normals=np.empty_like(centres)
            poly.foreach_get("center",centres);poly.foreach_get("normal",normals)
            face_mask=(abs(centres[::3])<1e-7)&(normals[::3]>.9999)
            poly.foreach_set("material_index",face_mask.astype(np.int32))
        # Smooth tessellated arcs, while all shoulder and sheet edges remain hard.
        o.data.set_sharp_from_angle(angle=radians(26))
        for poly in o.data.polygons:poly.use_smooth=True
    bpy.context.view_layer.update()
    softbox("Сверху",(0.42,-.34,.78),(1,.954,.874),11.8,.7,.39)
    softbox("Со стороны шва",(.64,.53,.16),(.797,.909,1.),6.2,.37,.61)
    softbox("Грань",(-.34,.31,.52),(.75,.876,1.),9.4,.3,.13)
    softbox("Блик",(-.29,-.48,.24),(1,.953,.909),5.4,.41,.13)
    softbox("Заполнение",(.44,-.15,-.1),(.85,.913,1),2.3,.28,.16)
    yaw,elev,ratio,pad={
        "assembled":(-17,28,1.56,1.17),
        "exploded":(-9,27,2.,1.12),
        "section":(0,0,2.1,1.10),
        "overhead":(0,90,1.48,1.14),
        "frame":(128,26,1.55,1.18),
    }[key]
    if key in ("assembled","overhead","frame"):
        surface=finish("Поверхность",(.225,.278,.325),.63)
        bpy.ops.mesh.primitive_plane_add(size=10,location=(0,0,-.08215))
    else:
        surface=finish("Поверхность",(.048,.075,.106),.69)
        bpy.ops.mesh.primitive_plane_add(size=10,location=(-.285,0.,0.),rotation=(0,radians(90),0))
    table=bpy.context.object
    table.name="Фон"
    for old in list(table.users_collection):old.objects.unlink(table)
    studio.objects.link(table)
    table.data.materials.append(surface)
    sc.render.resolution_x=args.resolution
    sc.render.resolution_y=round(args.resolution/ratio)
    window(camera,objects,yaw,elev,ratio,pad)
    bpy.ops.object.select_all(action="DESELECT")
    if args.save:
        for screen in bpy.data.screens:
            for a in screen.areas:
                if a.type=="VIEW_3D":
                    a.spaces.active.region_3d.view_rotation=camera.rotation_euler.to_quaternion()
                    a.spaces.active.region_3d.view_distance=camera.data.ortho_scale
                    a.spaces.active.region_3d.view_perspective="ORTHO"
                    a.spaces.active.shading.color_type="MATERIAL"
                    a.spaces.active.overlay.show_overlays=False
        sc.render.filepath="//"+key+".png"
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out/("B1-"+key+".blend")),compress=True)
    sc.render.filepath=str(args.out/(key+".png"))
    bpy.ops.render.render(write_still=True)


for key in args.render:assembly(key)
