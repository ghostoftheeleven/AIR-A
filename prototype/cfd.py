"""Reproducible 2D CFD of one passage of the repeated screen using OpenFOAM v1912.

The device under test is one planar section of a louver; the blades are
extruded in empty Z dimension. Pre- and post-duct sections are cyclic in Y.
Speed is the bulk speed in one channel, not the room or frontal velocity.
"""
import argparse
from dataclasses import asdict,dataclass,replace
import json
import os
from math import pi, log, ceil
from pathlib import Path as FS
import re
import subprocess
import time
from .louver import Path

RHO=1.20412884
NU=1.51e-5

@dataclass(frozen=True)
class Run:
    shape: Path
    speed: float = 1.
    resolution: int = 24
    entry: float = 25.
    exit: float = 55.
    steps: int = 1600
    scheme: str = "linearUpwind"
    transient: bool = False
    duration: float = 0.4
    step: float = 0.00005
    write_interval: float = 0.005
    relax: float = .65
    max_co: float = .55
    def __post_init__(self):
        if (self.resolution<8 or self.speed<=0 or self.steps<=0 or
            min(self.duration,self.step,self.write_interval,self.relax,self.max_co,self.entry,self.exit)<=0 or
            self.scheme not in ("upwind","linearUpwind","limitedLinearV","linear")):
            raise ValueError("Invalid run")
    @property
    def periodic(self):
        return self.shape.kind!="pipe"
    @property
    def face_speed(self):
        return self.speed * (self.shape.gap/self.shape.pitch if self.periodic else 1.)
    @property
    def ny(self):
        return self.resolution
    @property
    def nx(self):
        return 2*ceil(self.shape.length/(2*self.shape.gap)*self.ny*.9)
    @property
    def tip_n(self):
        return max(2,round(self.ny*self.shape.blade*.5/self.shape.gap))

def foamfile(name,cls="dictionary"):
    return ('FoamFile\n{\n    version 2.0;\n    format ascii;\n    class '
            +cls+';\n    object '+name+';\n}\n')

def block_mesh(run):
    p=run.shape
    L,g,r=p.length,p.gap,.5*p.blade
    n,m,k=run.nx,run.ny,run.tip_n
    vertices={}
    blocks=[]
    groups={i:[] for i in ("inlet","outlet","lower","upper","walls","sides")}
    def index(point):
        key=tuple(0 if abs(z)<1e-10 else round(z,10) for z in point)
        if key not in vertices:
            vertices[key]=len(vertices)
        return vertices[key]
    def add(a,b,l0,l1,h0,h1,nx,ny,w,e,low,hi,ratio=1.):
        ids=[index((x,y,z)) for z in (0,1.) for x,y in
             ((a,l0),(b,l1),(b,h1),(a,h0))]
        def face(ijk):
            return "("+" ".join(str(ids[int(j)]) for j in ijk)+")"
        blocks.append("hex "+face("01234567")+f" ({nx} {ny} 1) simpleGrading ({ratio} 1 1)")
        for name,ids_s in ((w,'0473'),(e,'1265'),(low,'0154'),(hi,'3762'),
                          ("sides",'0321'),("sides",'4567')):
            if name:
                groups[name].append(face(ids_s))

    for i in range(n):
        a,b=i*L/n,(i+1)*L/n
        l0,l1=p.offset(a),p.offset(b)
        w="inlet" if not run.periodic and i==0 else None
        e="outlet" if not run.periodic and i==n-1 else None
        add(a,b,l0,l1,l0+g,l1+g,1,m,w,e,"walls","walls")
    if run.periodic:
        for inlet in (True,False):
            a,b=(-run.entry,0.) if inlet else (L,L+run.exit)
            ratio=1/3 if inlet else 4
            height=p.offset(0 if inlet else L)
            cells=ceil((b-a)*m/g*.57)
            for x1,x2,ny,lo,hi in (
                    (-r,0.,k,"lower",None),
                    (0.,g,m,None,None),
                    (g,g+r,k,None,"upper")):
                end="walls" if ny==k else None
                w,e=("inlet",end) if inlet else (end,"outlet")
                add(a,b,x1+height,x1+height,x2+height,x2+height,
                    cells,ny,w,e,lo,hi,ratio)
    result=foamfile("blockMeshDict")+"scale 0.001;\nvertices\n(\n"
    result+='\n'.join('    ('+' '.join(map(str,v))+')' for v in vertices)
    result+='\n);\nblocks\n(\n    '+'\n    '.join(blocks)+'\n);\nedges ();\nboundary\n(\n'
    for k,faces in groups.items():
        if not faces:continue
        typ={"inlet":"patch","outlet":"patch","sides":"empty",
             "walls":"wall","lower":"cyclic; neighbourPatch upper",
             "upper":"cyclic; neighbourPatch lower"}[k]
        result+=f"    {k}\n    {{\n        type {typ};\n        faces\n        (\n"
        result+='            '+'\n            '.join(faces)+'\n        );\n    }\n'
    return result+");\nmergePatchPairs ();\n"

def fluid(run):
    vel=run.face_speed
    if run.periodic:
        inj=f"uniform ({vel} 0 0)"
        cyclic="lower { type cyclic; }\n    upper { type cyclic; }\n"
    else:
        n=run.ny
        raw=[(i+.5)*(n-i-.5) for i in range(n)]
        inj=f"nonuniform List<vector> {n}\n        (\n"
        inj+='\n'.join(f"        ({u*n*vel/sum(raw):.13g} 0 0)" for u in raw)
        inj+='\n        )'
        cyclic=""
    u=foamfile("U","volVectorField")+f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform ({vel} 0 0);
boundaryField
{{
    inlet {{ type fixedValue; value {inj}; }}
    outlet {{ type zeroGradient; }}
    walls {{ type noSlip; }}
    sides {{ type empty; }}
    {cyclic}
}}
"""
    pres=foamfile("p","volScalarField")+"""dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls { type zeroGradient; }
    sides { type empty; }
    """+cyclic+"}\n"
    return u,pres

def schemes(r):
    scheme={"linearUpwind":"linearUpwind grad(U)", "upwind":"upwind",
            "linear":"linear","limitedLinearV":"limitedLinearV 1"}[r.scheme]
    ddt="backward" if r.transient else "steadyState"
    div=("" if r.transient else "bounded ")+"Gauss "+scheme
    return foamfile("fvSchemes")+f"""ddtSchemes {{ default {ddt}; }}
gradSchemes {{ default Gauss linear; }}
divSchemes
{{
    default none;
    div(phi,U) {div};
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
"""

def solution(r):
    text=foamfile("fvSolution")+"""solvers
{
    p
    {
        solver GAMG;
        tolerance 1e-9;
        relTol 0.05;
        smoother GaussSeidel;
        cacheAgglomeration true;
        nCellsInCoarsestLevel 12;
    }
    pFinal { $p; relTol 0; }
    U
    {
        solver smoothSolver;
        smoother symGaussSeidel;
        tolerance 1e-10;
        relTol 0.05;
    }
    UFinal { $U; relTol 0; }
}
"""
    if r.transient:
        return text+"""PIMPLE
{
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 1;
}
"""
    return text+"""SIMPLE
{
    nNonOrthogonalCorrectors 1;
    residualControl { p 2e-6; U 2e-7; }
}
relaxationFactors
{
    fields { p 0.24; }
    equations { U """+str(r.relax)+"""; }
}
"""

def control(r):
    app="pimpleFoam" if r.transient else "simpleFoam"
    end,dt,write,interval=(r.duration,r.step,"adjustableRunTime",r.write_interval) if r.transient else (r.steps,1,"timeStep",min(200,r.steps))
    auto="yes" if r.transient else "no"
    s=foamfile("controlDict")+f"""application {app};
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {end};
deltaT {dt};
adjustTimeStep {auto};
maxCo {r.max_co};
maxDeltaT {r.step*6};
writeControl {write};
writeInterval {interval};
purgeWrite {2 if not r.transient else 0};
writeFormat ascii;
writePrecision 11;
writeCompression off;
timeFormat general;
timePrecision 11;
runTimeModifiable false;
"""
    return s

def write_case(folder,r):
    folder=FS(folder).resolve()
    for part in ('0','constant','system'):
        (folder/part).mkdir(parents=True,exist_ok=True)
    u,p=fluid(r)
    texts={
        '0/U':u, '0/p':p,
        'system/blockMeshDict':block_mesh(r),
        'system/controlDict':control(r),
        'system/fvSchemes':schemes(r),
        'system/fvSolution':solution(r),
        'constant/transportProperties':foamfile("transportProperties")+
           f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {NU};\n",
        'constant/turbulenceProperties':foamfile("turbulenceProperties")+"simulationType laminar;\n",
        "parameters.json":json.dumps(asdict(r),indent=2,ensure_ascii=False)
    }
    for key,text in texts.items():
        (folder/key).write_text(text,encoding="utf-8")
    return folder

def execute(folder,r):
    folder=FS(folder).resolve()
    if (folder/"log.run").exists():
        raise FileExistsError("Use a new folder for each run")
    write_case(folder,r)
    solver="pimpleFoam" if r.transient else "simpleFoam"
    for cmd,log in ((["blockMesh"],"log.mesh"),(["checkMesh"],"log.check"),([solver,"-noFunctionObjects"],"log.run")):
        with (folder/log).open('w',encoding='utf-8') as f:
            proc=subprocess.run(cmd,cwd=folder,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"PWD":str(folder)})
        if proc.returncode:
            raise RuntimeError(f"{cmd} failed in {folder}\n"+(folder/log).read_text()[-1350:])
        if log=="log.check" and 'Mesh OK' not in (folder/log).read_text():
            raise ValueError("Mesh quality checks did not pass: "+str(folder))


def continue_case(folder,r):
    """Explicit restart after a stopped solver. Only completed output frames."""
    from .read_flow import times,fetch_run,observable
    folder=FS(folder).resolve()
    if not r.transient or fetch_run(folder)!=r:
        raise ValueError("Not the same transient case")
    saved=times(folder)
    if not saved:raise ValueError(f"No restart state in {folder}")
    at=saved[-1]
    observable(at)
    if not all((at/i).exists() for i in ("phi_0","U_0","uniform/time")):
        raise ValueError(f"Incomplete time history in {at}")
    file=folder/"system"/"controlDict"
    original=file.read_text()
    # A previous solver process might have been interrupted even during a
    # restart. Re-validate the complete frame first and resume from there.
    original=original.replace("startFrom latestTime;","startFrom startTime;")
    if "startFrom startTime;" not in original:
        raise ValueError("Unexpected controlDict before restart")
    if abs(float(at.name)-r.duration)<1.e-7:return
    file.write_text(original.replace("startFrom startTime;","startFrom latestTime;"))
    try:
        with (folder/"log.run").open("a",encoding="utf-8") as f:
            print(f"\nResuming at {at.name} s\n",file=f,flush=True)
            subprocess.run(["pimpleFoam","-noFunctionObjects"],cwd=folder,
                           stdout=f,stderr=subprocess.STDOUT,check=True,
                           env={**os.environ,"PWD":str(folder)})
    finally:
        file.write_text(original)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=FS)
    p.add_argument("--shape",default="cosine")
    p.add_argument("--speed",type=float,default=1.)
    p.add_argument("--length",type=float,default=40.)
    p.add_argument("--rise",type=float,default=9.2)
    p.add_argument("--gap",type=float,default=7.)
    p.add_argument("--n",type=int,default=24)
    p.add_argument("--steps",type=int,default=1600)
    p.add_argument("--duration",type=float,default=0.)
    p.add_argument("--scheme",default="linearUpwind")
    p.add_argument("--write-only",action='store_true')
    a=p.parse_args()
    conf=Run(Path(a.shape,a.length,a.rise,a.gap),speed=a.speed,resolution=a.n,
             steps=a.steps,scheme=a.scheme,transient=a.duration>0,duration=a.duration or .4)
    (write_case if a.write_only else execute)(a.folder,conf)
