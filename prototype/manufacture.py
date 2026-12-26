"""Export bench-only STEP, checked print meshes, gasket templates and a small sample.

Run from AIR-A: python -m prototype.manufacture. No connection to a printer.
STEP and STL lengths are mm. GLB is metres, Y up. Sheet files use 1:1 mm.
"""
from argparse import ArgumentParser
import csv
from dataclasses import asdict
from pathlib import Path
import tempfile
import json
import numpy as np
import cadquery as cq
import ezdxf
import trimesh as tr

from . import parts as p
from . import layout as b
from . import fit

LABELS={
    "A":"Переходник у лицевой грани",
    "B":"Переходник у боковой грани",
    "Q":"Кассета с изогнутыми перегородками",
    "S":"Контрольная кассета с прямыми перегородками",
    "M648":"Сменная рамка шва 64,8 мм",
    "M848":"Сменная рамка шва 84,8 мм",
    "T1":"Пробная деталь с тремя каналами",
    "T2":"Пробный карман под гайку",
    "G0":"Уплотнение у вентилятора",
    "G1":"Уплотнение у кассеты",
    "W":"Прокладка под шайбу для сборки без рамок",
}


def print_pose(code,item):
    # Each slat then grows from its own edge on the build plate and never
    # has to bridge the whole stack at the far transverse wall.
    obj=item.rotate((0,0,0),(1,0,0),-90 if code=="B" else 90)
    bb=obj.BoundingBox()
    return obj.translate((-(bb.xmin+bb.xmax)/2,-(bb.ymin+bb.ymax)/2,-bb.zmin))


def master(size):
    return {"T1":p.coupon(size),"T2":p.nut_coupon(size),"W":p.shim(),
            "A":p.adapter(size,"face"),"B":p.adapter(size,"flank"),
            "Q":p.cartridge(size),"S":p.cartridge(size,"straight"),
            "M648":p.mask(b.MASKS[0]),"M848":p.mask(b.MASKS[1])}


def template(code,root):
    """Laser or hand-cut template, no kerf compensation, no separate cut labels."""
    square=code=="G0"
    w,h=(b.PAD_W,b.PAD_W) if square else (b.FRAME_W,b.FRAME_H)
    doc=ezdxf.new("R2010")
    doc.units=ezdxf.units.MM
    sp=doc.modelspace()
    shapes=[]
    def outline(x,y,dx,dy):
        sp.add_lwpolyline([(x,y),(x+dx,y),(x+dx,y+dy),(x,y+dy)],close=True)
        shapes.append(f'<rect x="{x}" y="{y}" width="{dx}" height="{dy}"/>')
    def bore(x,z,r):
        x+=w/2;z+=h/2
        sp.add_circle((x,z),r)
        shapes.append(f'<circle cx="{x}" cy="{z}" r="{r}"/>')
    outline(0,0,w,h)
    if square:
        bore(0,0,b.FAN_RADIUS)
        for x,z in b.CORNERS:bore(x,z,2.2)
    else:
        outline((w-b.ACTIVE_W)/2,(h-b.ACTIVE_H)/2,b.ACTIVE_W,b.ACTIVE_H)
        for x,z in b.AXES:bore(x,z,b.HOLE/2)
    doc.saveas(root/(code+".dxf"))
    drawing=(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w+4}mm" height="{h+4}mm" '
             f'viewBox="-2 -2 {w+4} {h+4}">\n<title>{code} — {LABELS[code]}</title>\n'
             '<g fill="none" stroke="#111" stroke-width="0.15">\n'+'\n'.join(shapes)+'</g>\n</svg>\n')
    (root/(code+".svg")).write_text(drawing,encoding="utf-8")
    check=ezdxf.readfile(root/(code+".dxf"))
    if check.units!=ezdxf.units.MM or len(check.modelspace())!=6:
        raise ValueError(f"{code}: drawing")


def verify_step(path,count):
    obj=cq.importers.importStep(str(path))
    solids=obj.solids().vals()
    if len(solids)!=count or not all(i.isValid() and i.Volume()>0 for i in solids):
        raise ValueError(f"STEP {path} has {len(solids)} solids, expected {count}")
    return sum(i.Volume() for i in solids)


def make_prints(size,root):
    table=[]
    for code,part in master(size).items():
        obj=print_pose(code,part)
        path=root/"stl"/(code+".stl")
        obj.exportStl(str(path),tolerance=.014,angularTolerance=.045,relative=False,parallel=False)
        mesh=tr.load_mesh(path)
        exact=part.Volume()
        if (not mesh.is_volume or mesh.body_count!=1 or abs(mesh.volume/exact-1)>.003
             or abs(mesh.bounds[0,2])>.005):
            raise ValueError(f"Bad STL {code} | {mesh.is_volume}, {mesh.body_count}, "
                          f"{mesh.volume/exact:.6f}, {mesh.bounds[0,2]}")
        fit.manifold(mesh)
        step=root/"step"/(code+".step")
        cq.exporters.export(part,str(step))
        vol=verify_step(step,1)
        if abs(vol/exact-1)>.0005:
            raise ValueError(f"STEP reimport volume {code}: {vol} instead of {exact}")
        # Screening only. Flat underside contacts the bed, negative normal
        # more than 45 deg from vertical sides flags likely support regions.
        over=(mesh.face_normals[:,2]<-np.sqrt(.5)-1e-6)&(mesh.triangles_center[:,2]>.05)
        row=dict(code=code,label=LABELS[code],qty=8 if code=="W" else 1 if code in ("A","B","T1","T2") else 2,
                 solid_cm3=round(exact*.001,3),
                 **{f"bed_{i}_mm":round(float(j),2) for i,j in zip("xyz",mesh.extents)},
                 facets=len(mesh.faces),overhang_cm2=round(float(mesh.area_faces[over].sum()/100),3),
                 watertight=mesh.is_watertight,stl_delta_pct=round(100*(mesh.volume/exact-1),5),
                 step_delta_pct=round(100*(vol/exact-1),5))
        table.append(row)
        print(code,mesh.extents.round(1),row["overhang_cm2"],"cm2 overhang",flush=True)
    with (root/"prints.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=table[0]);writer.writeheader()
        writer.writerows(table)
    for code in ("G0","G1"):template(code,root/"cut")


def explode(size,group):
    for side in b.OFFSETS:
        e=size.port(side)
        delta=np.array([0,e.sign*70.,0])
        if group==side:
            return delta
        if group.startswith(side+"_"):
            depth={"seal":28,"cassette":48,"mask":92,"hardware":178,"nuts":0}
            return delta+depth[group.partition("_")[2]]*e.normal
    if group=="core_bolt":return np.array([0.,-140.,0])
    if group=="core_disc":return np.array([0.,-82.,0])
    if group=="core_ring":return np.array([0.,82.,0])
    if group=="core_lock":return np.array([0.,100.,0])
    return np.zeros(3)


def make_assembly(size,root):
    kit=p.assembly(size,opening=b.MASKS[1])
    model=cq.Assembly(name="B1")
    rows=[];scene=tr.Scene();opened=tr.Scene()
    for part in kit:
        rgb=b.PALETTE[part.material]
        col=cq.Color(*(x/255 for x in rgb))
        model.add(part.solid,name=part.name,color=col)
        rows.append(dict(name=part.name,group=part.group,code=part.code,
                         material=part.material,solid_cm3=part.solid.Volume()/1000,
                         explode=explode(size,part.group).tolist()))
        mesh=fit.triangulate(part.solid)
        mesh.visual=tr.visual.TextureVisuals(material=tr.visual.material.PBRMaterial(
            name=part.material,baseColorFactor=list(rgb)+[255],
            metallicFactor=.48 if part.material in ("steel","brass") else .05,
            roughnessFactor=.42))
        for sc,is_open in ((scene,False),(opened,True)):
            work=mesh.copy()
            if is_open:work.apply_translation(explode(size,part.group))
            # glTF coordinates (+U,+Z,-V). Conversion to metres is explicit.
            work.apply_transform(np.array([[.001,0,0,0],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]]))
            sc.add_geometry(work,geom_name=part.name,node_name=part.name)
    step=root/"AIR-A-B1.step"
    model.export(str(step))
    check=verify_step(step,len(kit))
    nominal=sum(part.solid.Volume() for part in kit)
    if abs(check/nominal-1)>.0005:
        raise ValueError("Check assembly STEP")
    for sc,file in [(scene,"AIR-A-B1.glb"),(opened,"AIR-A-B1-exploded.glb")]:
        path=root/file
        sc.export(file_obj=str(path))
        reread=tr.load_scene(path)
        if len(reread.geometry)!=len(kit) or not np.allclose(sc.bounds,reread.bounds,atol=.000001):
            raise ValueError(f"{file} reimport")
    result={"cadquery":cq.__version__,"size":asdict(size),"parts":rows,
            "step_delta_pct":100*(check/nominal-1),"mm_assembly":(scene.extents[[0,2,1]]*1000).tolist()}
    (root/"assembly.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Assembly STEP and GLB reread",len(kit),scene.extents*1000,flush=True)


def section(root):
    """True clipping at local U=0. Preserve the cut edges at the slat contours."""
    sc=tr.load_scene(root/"AIR-A-B1.glb")
    target=tr.Scene()
    for key,mesh in sc.geometry.items():
        if mesh.bounds[0,0]>=0:continue
        if mesh.bounds[1,0]>0:
            cut=fit.manifold(mesh).trim_by_plane((-1,0,0),0.)
            if cut.is_empty():
                raise ValueError(f"{key} lost in section")
            data=cut.to_mesh64()
            segment=tr.Trimesh(np.asarray(data.vert_properties)[:,:3].copy(),
                               np.array(data.tri_verts),process=False)
            if not segment.is_volume:
                raise ValueError(key)
            segment.visual=mesh.visual.copy()
            mesh=segment
        target.add_geometry(mesh,node_name=key,geom_name=key)
    path=root/"AIR-A-B1-section.glb"
    target.export(file_obj=str(path))
    after=tr.load_scene(path)
    if len(target.geometry)!=len(after.geometry) or abs(float(after.bounds[1,0]))>1e-7:
        raise ValueError("Section reimport")


def build(size,root):
    size.validate()
    for child in ("step","stl","cut"):
        (root/child).mkdir(parents=True,exist_ok=True)
    make_prints(size,root)
    make_assembly(size,root)
    section(root)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=Path("output/bench/mechanical"))
    args=cli.parse_args()
    build(b.Sector(),args.out)
