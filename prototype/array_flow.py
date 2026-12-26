"""Finite 2D screen, pressure BC on the three open edges of a model room."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
import json
from pathlib import Path
import os
import subprocess
from .array_mesh import Array,Quads
from .cfd import Run,foamfile,schemes,solution,control,NU


def settings(r):
    return Run(r.profile,speed=r.speed,resolution=r.n,transient=True,duration=r.duration,
               step=.000055/r.speed,write_interval=r.duration/r.frames,
               scheme=r.scheme,max_co=r.max_co)


def init_fields(r,mesh):
    ub=r.feed_speed
    inputs=foamfile("U","volVectorField")+"""dimensions [0 1 -1 0 0 0 0];
internalField nonuniform List<vector>
"""
    n_air=mesh.extent["air"][0]
    inputs+=str(len(mesh.cells))+"\n(\n"+(
        f"({ub:.12g} 0 0)\n"*n_air+"(0 0 0)\n"*(len(mesh.cells)-n_air))+");\n"
    inputs+=f"""boundaryField
{{
    inlet {{ type fixedValue; value uniform ({ub:.12g} 0 0); }}
    walls {{ type noSlip; }}
    sides {{ type empty; }}
"""
    press=foamfile("p","volScalarField")+"""dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type zeroGradient; }
    walls { type zeroGradient; }
    sides { type empty; }
"""
    for key in ("outlet","above","below"):
        inputs+=f"    {key} {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}\n"
        condition="totalPressure; p0 uniform 0" if r.boundary=="total" else "fixedValue"
        press+=f"    {key} {{ type {condition}; value uniform 0; }}\n"
    return inputs+"}\n",press+"}\n"


def make_case(home,r):
    home=Path(home).resolve()
    if home.exists() and any(home.iterdir()):raise FileExistsError(home)
    for folder in ("0","system","constant"):(home/folder).mkdir(parents=True,exist_ok=True)
    mesh=Quads(r).build()
    mesh.write(home)
    generic=settings(r)
    u,p=init_fields(r,mesh)
    texts={
        '0/U':u, '0/p':p,
        'system/controlDict':control(generic),
        'system/fvSchemes':schemes(generic),
        'system/fvSolution':solution(generic),
        'constant/transportProperties':foamfile("transportProperties")+
           f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {NU};\n",
        'constant/turbulenceProperties':foamfile("turbulenceProperties")+"simulationType laminar;\n",
        "parameters.json":json.dumps(asdict(generic),indent=2,ensure_ascii=False)
    }
    for key,text in texts.items():(home/key).write_text(text,encoding="utf-8")
    print(f"{home.name}: {len(mesh.cells)} cells, duration {generic.duration:.5f} s",flush=True)


def call(home,cmd,log):
    home=Path(home).resolve()
    with (home/log).open('w',encoding='utf-8') as f:
        proc=subprocess.run(cmd,cwd=home,stdout=f,stderr=subprocess.STDOUT,
                            env={**os.environ,"PWD":str(home)})
    raw=(home/log).read_text()
    if proc.returncode or (log=="log.check" and 'Mesh OK' not in raw):
        raise RuntimeError(f"{cmd} failed in {home}\n"+raw[-1900:])


def run(home,r,mesh_only=False):
    make_case(home,r)
    call(home,["checkMesh"],"log.check")
    if mesh_only:return
    call(home,["pimpleFoam","-noFunctionObjects"],"log.run")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("--shape",default="quartic")
    cli.add_argument("--n",type=int,default=10)
    cli.add_argument("--opening",type=float,default=84.8)
    cli.add_argument("--flip",action="store_true")
    cli.add_argument("--speed",type=float,default=1.5)
    cli.add_argument("--passes",type=float,default=5.)
    cli.add_argument("--frames",type=int,default=180)
    cli.add_argument("--mesh-only",action="store_true")
    cli.add_argument("--boundary",default="static")
    a=cli.parse_args()
    run(a.work,Array(a.shape,a.opening,a.n,a.speed,flip=a.flip,passes=a.passes,frames=a.frames,boundary=a.boundary),
        a.mesh_only)

