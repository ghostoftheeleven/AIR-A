"""Editable CadQuery geometry for a static AIR-A sector test article.

All dimensions are in mm. One continuous solid per printed part. Hardware
is a clearance envelope. No fan internals are modelled or manufactured.
"""
from math import cos, sin, pi, sqrt
from dataclasses import dataclass
import cadquery as cq
import numpy as np

from . import layout as b


def v(p):
    return cq.Vector(*map(float,p))


def single(item):
    solids=item.Solids()
    if len(solids)!=1 or not item.isValid() or item.Volume()<=0:
        raise ValueError(f"Invalid B-rep: {len(solids)} solids, volume {item.Volume()}")
    return solids[0]


def box(x0,x1,y0,y1,z0,z1):
    return cq.Solid.makeBox(x1-x0,y1-y0,z1-z0,(x0,y0,z0))


def cy(x,z,r,a,b_):
    return cq.Solid.makeCylinder(r,abs(b_-a),(x,min(a,b_),z),(0.,1.,0.))


def xy_frame(w,h,y0,y1):
    return box(-w/2,w/2,y0,y1,-h/2,h/2)


def drill(item,pattern,d,y0,y1):
    return item.cut(*(cy(x,z,d/2,y0,y1) for x,z in pattern))


def port_install(end,item):
    return item.rotate((0,0,0),(0,0,1),b.port_rotation(end)).translate(v(end.centre))


def transition_end(size, inner):
    return (b.ACTIVE_W,b.ACTIVE_H) if inner else (b.HORN_W,b.FRAME_H)


def rings(size, end, inner):
    """Four sector arcs and their matching straight edges. No twist at seam."""
    r=b.FAN_RADIUS if inner else b.OUTER_RADIUS
    points=b.rect(end,size.transition,*transition_end(size,inner))
    arcs=[]; lines=[]
    alpha=b.angles()
    for i,(lo,hi) in enumerate(zip(alpha,alpha[1:])):
        q=b.rim(end,r,[lo,(lo+hi)/2,hi])
        arcs.append(cq.Edge.makeThreePointArc(*map(v,q)))
        lines.append(cq.Edge.makeLine(v(points[i]),v(points[(i+1)%4])))
    return arcs,lines


def transition(size, end):
    """Annular ruled transition. Sewing explicitly pairs surfaces at both ends."""
    outer=rings(size,end,False)
    inner=rings(size,end,True)
    caps=[]
    for a,c in zip(outer,inner):
        caps.append(cq.Face.makeFromWires(cq.Wire.assembleEdges(a),[cq.Wire.assembleEdges(c)]))
    walls=[cq.Face.makeRuledSurface(arc,line)
           for sections in (outer,inner) for arc,line in zip(*sections)]
    return single(cq.Solid.makeSolid(cq.Shell.makeShell(caps+walls)))


def flange(end):
    y0=b.FAN_V+end.sign*b.BASE
    y1=b.FAN_V+end.sign*b.FROM_AXIS
    y2=b.FAN_V+end.sign*b.START
    plate=box(-b.MOUNT_SPAN/2,b.MOUNT_SPAN/2,min(y0,y1),max(y0,y1),b.PLATE_Z0,b.PLATE_Z1)
    outer=plate.fuse(cy(0,0,b.OUTER_RADIUS,y1,y2))
    bounds=(min(y0,y2)-1,max(y0,y2)+1)
    item=outer.cut(cy(0,0,b.FAN_RADIUS,*bounds))
    item=drill(item,b.CORNERS,b.HOLE,*bounds)
    return single(drill(item,b.BRACKET,b.BRACKET_HOLE,*bounds))


def nut_plate(size):
    """Insert ordinary M3 hex nuts from the sides. Slots are outside the air seal."""
    a,d=size.seal,size.transition
    solid=xy_frame(b.FRAME_W,b.FRAME_H,a,d)
    solid=solid.cut(xy_frame(b.ACTIVE_W,b.ACTIVE_H,a-1,d+1))
    solid=drill(solid,b.AXES,b.HOLE,a-1,d+1)
    for x,z in b.AXES:
        i,j=b.NUT_START,b.FRAME_W/2+1
        lo,hi=(i,j) if x>0 else (-j,-i)
        solid=solid.cut(box(lo,hi,a+b.NUT_T0,a+b.NUT_T1,
                             z-b.NUT_FLATS/2,z+b.NUT_FLATS/2))
    return single(solid)


def adapter(size,side):
    end=size.port(side)
    body=transition(size,end)
    mount=flange(end)
    rim=port_install(end,nut_plate(size))
    shape=body.fuse(mount,rim)
    ends=[port_install(end,cy(x,z,b.HOLE/2,size.transition-.2,size.transition+b.SCREW_RELIEF))
          for x,z in b.AXES]
    return single(shape.cut(*ends).clean())


def passage_wire(profile, i, x):
    """Analytic quartic via Bernstein polynomials, constant vertical clearance."""
    p=profile
    z0,z1=p.opening(0,i)
    length=p.length
    if p.kind not in ("quartic","straight"):
        raise ValueError("Only the two CAD drawing profiles are implemented")
    def edge(z):
        if p.kind=="straight":
            return cq.Edge.makeLine((x,0,z),(x,length,z))
        return cq.Edge.makeBezier([cq.Vector(x,length*j/4,z+(8*p.rise/3 if j==2 else 0))
                                   for j in range(5)])
    sides=[cq.Edge.makeLine((x,t,z0),(x,t,z1)) for t in (0,length)]
    return cq.Wire.assembleEdges([edge(z0),sides[1],edge(z1),sides[0]])


def passages(p,axes):
    body=xy_frame(p.width,p.height,0,p.length)
    openings=[cq.Solid.extrudeLinear(passage_wire(p,i,-p.clear_width/2),[],(p.clear_width,0,0))
              for i in range(p.count)]
    body=drill(body.cut(*openings),axes,b.HOLE,-1,p.length+1)
    return single(body.clean())


def cartridge(size,kind="quartic"):
    return passages(size.profile(kind),b.AXES)


def coupon(size):
    """Small 3-passage cross-section at 1:1, including two lateral screw bores."""
    from dataclasses import replace
    profile=size.profile()
    sub=replace(profile,width=44.8,height=profile.height-(profile.count-3)*profile.pitch,count=3)
    return passages(sub,[(-16.4,0),(16.4,0)])


def nut_coupon(size):
    """One full-size edge and M3 pocket cut from the cassette flange."""
    zone=box(91.,107.,size.seal-1,size.transition+1,10.,30.)
    return single(nut_plate(size).intersect(zone)).translate((-83.6,0,-20.))


def rear_gasket(size):
    plate=xy_frame(b.FRAME_W,b.FRAME_H,size.length,size.seal)
    plate=plate.cut(xy_frame(b.ACTIVE_W,b.ACTIVE_H,size.length-1,size.seal+1))
    return single(drill(plate,b.AXES,b.HOLE,size.length-1,size.seal+1))


def pad(sign):
    a,d=sorted((b.FAN_V+sign*b.FAN_DEPTH/2,b.FAN_V+sign*b.BASE))
    part=xy_frame(b.PAD_W,b.PAD_W,a,d).cut(cy(0,0,b.FAN_RADIUS,a-1,d+1))
    return single(drill(part,b.CORNERS,4.4,a-1,d+1))


def mock_fan():
    """Unprinted integration envelope without corner pads. No blade geometry."""
    a,d=b.FAN_V-b.FAN_DEPTH/2,b.FAN_V+b.FAN_DEPTH/2
    part=xy_frame(b.FRAME,b.FRAME,a,d).cut(cy(0,0,56,a-1,d+1))
    return single(drill(part,b.CORNERS,4.3,a-1,d+1))


def rect_wire(w,h,y):
    pts=[(x*w/2,y,z*h/2) for x,z in ((1,1),(-1,1),(-1,-1),(1,-1))]
    return cq.Wire.makePolygon(pts,close=True)


def mask(opening):
    """External bench fixture with a thin lip and a shared expansion behind it."""
    if opening not in b.MASKS:
        raise ValueError("Use one of the tested mask sizes")
    at=-b.SETBACK
    thru=at+b.MASK_GAUGE
    blank=xy_frame(b.FRAME_W,b.MASK_HEIGHT,at,0)
    inside=cq.Solid.makeLoft([rect_wire(190.,89.,thru),rect_wire(b.ACTIVE_W,b.ACTIVE_H,0)],ruled=True)
    opening=xy_frame(188.,opening,at-1,thru)
    skin=blank.cut(inside,opening)
    return single(drill(skin,b.AXES,b.HOLE,at-1,1))


def hexnut(x,z,y0,flats=5.5,height=2.4):
    pts=[(x+flats/sqrt(3)*cos(i*pi/3),y0,z+flats/sqrt(3)*sin(i*pi/3)) for i in range(6)]
    nut=cq.Solid.extrudeLinear(cq.Wire.makePolygon(pts,close=True),[],(0,height,0))
    return single(nut.cut(cy(x,z,1.55,y0-.5,y0+height+.5)))


def washer(x,z,at):
    return single(cy(x,z,3.5,at,at+.5).cut(cy(x,z,1.6,at-1,at+1)))


def shim(x=0,z=0):
    return single(cy(x,z,4.,-b.SHIM,0).cut(cy(x,z,b.HOLE/2,-b.SHIM-1,1)))


def bolt(x,z,y0,length):
    shank=cy(x,z,1.5,y0,y0+length)
    head=cy(x,z,2.75,y0-3,y0)
    return single(head.fuse(shank).clean())


@dataclass
class Part:
    name:str
    solid:cq.Shape
    material:str
    group:str
    code:str=""


def assembly(size=None,kind="quartic",opening=None,fixings=True):
    size=(size or b.Sector()).validate()
    kit=[Part("F0",mock_fan(),"fan","hub","F0")]
    cart=cartridge(size,kind)
    seal=rear_gasket(size)
    front=mask(opening) if opening is not None else None
    for side in b.OFFSETS:
        e=size.port(side)
        k="A" if side=="face" else "B"
        kit.append(Part(k+"_adapter",adapter(size,side),side,side,k))
        kit.append(Part(k+"_pad",pad(e.sign),"seal","hub","G0"))
        kit.append(Part(k+"_gasket",port_install(e,seal),"seal",side+"_seal","G1"))
        kit.append(Part(k+"_cassette",port_install(e,cart),"screen",side+"_cassette",
                        "Q" if kind=="quartic" else "S"))
        if front is not None:
            kit.append(Part(k+"_mask",port_install(e,front),"mask",side+"_mask",
                            "M"+str(round(opening*10))))
        if fixings:
            for i,(x,z) in enumerate(b.AXES):
                t=-b.SETBACK if front is not None else -b.SHIM
                if front is None:
                    kit.append(Part(f"{k}_shim_{i}",port_install(e,shim(x,z)),
                                    "screen",side+"_hardware","W"))
                for code,s,mat in (("cap",bolt(x,z,t-.5,60 if front is not None else 50),"steel"),
                               ("disc",washer(x,z,t-.5),"steel"),
                               ("nut",hexnut(x,z,size.seal+b.NUT_T0),"brass")):
                    kit.append(Part(f"{k}_{code}_{i}",port_install(e,s),mat,
                                    side+"_hardware" if code!="nut" else side+"_nuts"))
    if fixings:
        a=b.FAN_V-b.FROM_AXIS
        d=b.FAN_V+b.FROM_AXIS
        for i,(x,z) in enumerate(b.CORNERS):
            for code,s in (("bolt",bolt(x,z,a-.5,45)),("disc",washer(x,z,a-.5)),
                           ("ring",washer(x,z,d)),("lock",hexnut(x,z,d+.5,height=4.))):
                kit.append(Part(f"C_{code}_{i}",s,"steel","core_"+code))
    return kit
