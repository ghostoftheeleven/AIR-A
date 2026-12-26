"""Static checks for bench sector B1. These checks do not certify a print.

B-rep interference between parts is computed in OpenCASCADE, containment
in the reference shell by Manifold boolean operations on dense tessellations.
The triangulated shell closes the ports on the nominal skin centre planes.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import tempfile
import json
import numpy as np
import manifold3d as md
import trimesh as tr
import cadquery as cq
from . import parts as p
from . import layout as b
from . import geometry as g


def triangulate(item, tolerance=.018):
    # Absolute chordal deflection keeps the small clearances resolved.
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/"part.stl"
        if not item.exportStl(str(path),tolerance=tolerance,angularTolerance=.065,
                              relative=False,parallel=False):
            raise RuntimeError("STL export failed")
        mesh=tr.load_mesh(path)
        if not mesh.is_volume or mesh.body_count!=1:
            raise ValueError(f"Bad mesh: {mesh.is_volume}, {mesh.body_count} components")
    return mesh


def manifold(mesh):
    obj=md.Manifold(md.Mesh64(np.array(mesh.vertices,dtype=np.float64),
                               np.array(mesh.faces,dtype=np.uint64)))
    if obj.status()!=md.Error.NoError or obj.is_empty():
        raise ValueError("Invalid input to mesh check")
    return obj


def reference(travel):
    pts=g.reference_shell(travel).reshape(-1,3)
    mesh=tr.Trimesh(pts,np.arange(len(pts)).reshape(-1,3))
    if not mesh.is_volume:
        raise ValueError("Reference mesh")
    return manifold(mesh)


def contained(kit):
    """Exclude masks and their longer bolts. These fixtures are bench-only."""
    shell={f"skin_{travel}_mm":reference(travel) for travel in (0,10)}
    gas=np.array([-g.ARM,0,0])
    rad=.58*g.R
    results={}
    for part in kit:
        if part.group.endswith("mask"):
            raise ValueError("Check body without bench mask")
        mesh=triangulate(part.solid)
        solid=manifold(mesh)
        entry={}
        for name,outer in shell.items():
            cut=solid-outer
            if cut.status()!=md.Error.NoError or cut.volume()>1e-4:
                raise ValueError(f"Interference of {part.name} with {name}, {cut.volume()} mm³")
            # Minimum boundary separation to the exact skin triangles:
            # use the complement inside a surrounding cube.
            box=md.Manifold.cube((3500.,3500.,3500.),center=True)
            exterior=box-outer
            entry[name]=float(exterior.min_gap(solid,500.))
        # Exact centre-to-solid distance in OCC, minus nominal bladder radius.
        point=cq.Vertex.makeVertex(*gas)
        gas_gap=part.solid.distance(point)-rad
        if gas_gap<0:
            raise ValueError("Gas cell collision")
        entry["gas_mm"]=float(gas_gap)
        results[part.name]=entry
    minima={}
    for field in next(iter(results.values())):
        at=min(results,key=lambda key:results[key][field])
        minima[field]=dict(part=at,distance=results[at][field])
    return {"minimum":minima,"parts":results}


def interference(kit):
    pairs=0;bad=[]
    bounds={s.name:s.solid.BoundingBox() for s in kit}
    if len(bounds)!=len(kit):
        raise ValueError("Duplicate part name")
    for a,c in combinations(kit,2):
        ba,bc=bounds[a.name],bounds[c.name]
        if any(min(getattr(ba,i+"max"),getattr(bc,i+"max"))-
               max(getattr(ba,i+"min"),getattr(bc,i+"min"))< -1e-5 for i in "xyz"):
            continue
        overlap=a.solid.intersect(c.solid)
        pairs+=1
        if not overlap.isValid():
            raise ValueError(f"Bad intersection {a.name}, {c.name}")
        volume=overlap.Volume()
        if volume>1e-4:
            bad.append((a.name,c.name,volume))
    if bad:
        raise ValueError(f"Mutual interference: {bad}")
    return {"parts":len(kit),"pairs":len(kit)*(len(kit)-1)//2,
            "exact_brep_pairs":pairs,"overlap_gt_1e-4_mm3":len(bad)}


def passages(s):
    """Exact minimum between all opposing faces, not a local thickness."""
    records={}
    for side in b.OFFSETS:
        e=s.port(side)
        surfaces=[[cq.Face.makeRuledSurface(arc,line)
                   for arc,line in zip(*p.rings(s,e,inner))] for inner in (True,False)]
        distances=[[a.distance(c) for c in surfaces[1]] for a in surfaces[0]]
        relief=[p.port_install(e,p.cy(x,z,b.HOLE/2,s.seal,s.transition+b.SCREW_RELIEF))
                for x,z in b.AXES]
        holes=min(c.distance(hole) for c in surfaces[0] for hole in relief)
        records[side]={"minimum_mm":float(np.min(distances)),
                       "airway_to_bore_mm":holes,
                       "wall_distances_mm":distances}
        if min(np.min(distances),holes)<1.5:
            raise ValueError(f"Thin transition {side}")
    shape=s.profile()
    # |dy/dx| <= 16 sqrt(3)/9 * H/L. Lower bound on Euclidean spacing
    # of vertically translated graphs via the Lipschitz bound.
    slope=16*np.sqrt(3)/9*s.rise/s.length
    records["slat"]={"normal_min_bound_mm":s.blade/np.hypot(1.,slope),
                     "gap_min_bound_mm":s.gap/np.hypot(1.,slope),
                     "optical_margin_mm":shape.optical_margin(),
                     "optical_margin_pm0.5_mm":shape.optical_margin(.5)}
    return records


def service(size,kit):
    """Tool swept volumes. Assemble central module before attaching cassettes."""
    results={}
    for side in b.OFFSETS:
        e=size.port(side)
        horn=p.transition(size,e)
        end_plate=p.port_install(e,p.nut_plate(size))
        tool=[]
        for x,z in b.CORNERS:
            # Clear, straight shaft with 9.5 mm OD from the fan plate outwards.
            at=b.FAN_V+e.sign*b.FROM_AXIS
            outer=p.cy(x,z,4.75,at,at+e.sign*310.)
            tool.extend(outer.distance(item) for item in (horn,end_plate))
        # M3 cassette screw: insertion from the outside of either mask.
        screw=[]
        for x,z in b.AXES:
            # An unobstructed driver exterior of the mouth through the air.
            sweep=p.port_install(e,p.cy(x,z,4.75,-220.,-b.SETBACK-.01))
            for part in kit:
                if part.group.endswith(("_hardware","_mask")):continue
                screw.append(sweep.distance(part.solid))
        if min(tool)<.1 or min(screw)<.1:
            raise ValueError(f"Obstructed access on {side} {min(tool)} {min(screw)}")
        results[side]={"axial_clearance_beyond_r4.75_mm":min(tool),
                       "cassette_driver_beyond_r4.75_mm":min(screw)}
    # Axial stack from under the bolt head. Washers 0.5, max nut
    # location at far side of the pocket; include no thread lead allowance.
    results["engagement"]={
        "central_projection_after_4_mm_nut":45-2*b.FROM_AXIS-1.-4.,
        "free_projection_after_far_slot_edge":50-.5-b.SHIM-size.seal-b.NUT_T1,
        "masked_projection_after_far_slot_edge":60-.5-b.SETBACK-size.seal-b.NUT_T1,
        "free_bolt_tip_clearance":size.transition+b.SCREW_RELIEF+b.SHIM-49.5,
        "masked_bolt_tip_clearance":size.transition+b.SCREW_RELIEF+b.SETBACK-59.5}
    if min(results["engagement"].values())<.4:
        raise ValueError("Check bolt length")
    return results


def validate(size=None):
    size=(size or b.Sector()).validate()
    kit=p.assembly(size)
    result={"passages":passages(size)}
    print("B-rep opposing surfaces checked",flush=True)
    result["access"]=service(size,kit)
    print("Tool passages checked",flush=True)
    result["assembly"]={"no_mask":interference(kit)}
    for opening in b.MASKS:
        model=p.assembly(size,opening=opening)
        result["assembly"][str(opening)]=interference(model)
        print(f"Checked {len(model)} parts, {opening} mm mask",flush=True)
    result["fit"]=contained(kit)
    return result


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=Path("output/bench/mechanical/fit.json"))
    args=cli.parse_args()
    state=validate()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(state,indent=2)+"\n")
    print(state["fit"]["minimum"])
