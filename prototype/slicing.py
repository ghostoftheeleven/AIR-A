"""Offline test cuts using PrusaSlicer CLI. No hardware control.

The tool path is produced only in an isolated temporary directory for the
material and path audit. No machine file is installed or distributed. The
preset gives geometry assumptions only and is NOT a printer configuration.
"""
from argparse import ArgumentParser
import csv
from dataclasses import replace
from math import hypot
from pathlib import Path
import tempfile
import subprocess
import json
import numpy as np
from .layout import Sector

PARAM=Path(__file__).with_name("sampling.ini")


def perimeter_test(segments,profile):
    """Intersections of extrusion centre lines at five spans on every layer.
    The build height follows the passage. This is a continuity test only.
    """
    dt=np.arange(1,round(profile.length/.2)+1)*.2
    counts=[]
    rows=[]
    centreline_errors=[]
    for z in dt:
        t=z-.1
        for at in [-.45,-.25,0.,.25,.45]:
            x=125.+profile.clear_width*at
            strikes=[]
            for a,b,c,d in segments.get(round(z,3),[]):
                if min(a,c)<=x<max(a,c):
                    strikes.append(125.-(b+(d-b)*(x-a)/(c-a)))
            hits=sorted(strikes)
            counts.append(len(hits))
            if len(hits)!=2*(profile.count+1):
                continue
            for i in range(profile.count):
                lo,hi=hits[1+2*i:3+2*i]
                low,high=profile.opening(t,i)
                err=(lo+hi-low-high)/2
                centreline_errors.append(abs(err))
                if at==0:
                    rows.append((round(float(t),2),i,round(float(lo),4),round(float(hi),4),round(float(err),5)))
    result={"stations":len(counts),"contours_ok":int(sum(x==2*(profile.count+1) for x in counts)),
            "expected_hits":2*(profile.count+1),"hits_min":min(counts),"hits_max":max(counts)}
    if centreline_errors:
        result["peak_centreline_error_mm"]=max(centreline_errors)
    return result,rows


def scan(file,code,inspect=None):
    profile=None
    if code in ("Q","S","T1"):
        profile=Sector().profile("straight" if code=="S" else "quartic")
        if code=="T1":
            profile=replace(profile,width=44.8,height=39.,count=3)
    z=None;layers=0;x=y=0.;kind="";segments={}
    high={};notes=[]
    with file.open("r",encoding="utf-8") as src:
        for line in src:
            if line.startswith(";Z:"):
                layers+=1;z=float(line[3:])
            elif line.startswith(";TYPE:"):
                kind=line[6:].strip()
            elif line.startswith(("; filament used [","; estimated printing time (normal mode)")):
                notes.append(line.strip())
            elif line.startswith(("G0 ","G1 ")):
                fields={q[0]:float(q[1:]) for q in line.split(";")[0].split()[1:]
                        if len(q)>1 and q[0] in "XYE"}
                u,w=fields.get("X",x),fields.get("Y",y)
                if z is not None and fields.get("E",0)>0 and ("X" in fields or "Y" in fields):
                    if (profile or inspect) and kind in ("External perimeter","Overhang perimeter"):
                        segments.setdefault(round(z,3),[]).append((x,y,u,w))
                    if kind=="Bridge infill":
                        length=hypot(u-x,w-y)
                        high[z]=max(length,high.get(z,0.))
                x,y=u,w
    results={"n_layers":layers,"bridge_layers":len(high),
         "longest_bridge_track_mm":round(max(high.values(),default=0),3)}
    for line in notes:
        for key,name in (("[g]","mass_g"),("[mm]","length_mm"),("[cm3]","volume_cm3")):
            if key in line:results[name]=float(line.partition("=")[2])
    if not results.get("mass_g") or not layers:
        raise ValueError(f"{code}: missing material estimates")
    details={"bridge_tracks_mm":high}
    if profile:
        check,rows=perimeter_test(segments,profile)
        details["audit"]=check
        details["paths_t_slot_zlow_zhigh_deviation"]=rows
    if inspect:
        details.update(inspect(code,segments))
    return results,details


def run(root,work,exe,codes,extra=(),inspect=None):
    cli=subprocess.run([exe,"--help"],capture_output=True,check=True,text=True)
    version=(cli.stdout or cli.stderr).splitlines()[0]
    table=[];audits={"slicer":version,"variants":{}}
    with tempfile.TemporaryDirectory(prefix="air_a_print_check_",dir=work) as temp:
        for code in codes:
            output=Path(temp)/f"{code}.gcode"
            cmd=[exe,"--threads","2","--load",str(PARAM),"--center","125,125",
                 "--datadir",str(Path(temp)/"data"),*extra,
                 "--export-gcode","--output",str(output),str(root/"stl"/(code+".stl"))]
            res=subprocess.run(cmd,capture_output=True,text=True)
            log=res.stdout+res.stderr
            if res.returncode!=0 or not output.is_file():
                raise RuntimeError(log[-1000:])
            row,data=scan(output,code,inspect)
            warnings=[line.strip() for line in log.splitlines() if line.strip() and
                      "=>" not in line and "exported" not in line and ".stl" not in line]
            data["warnings"]=warnings
            output.unlink()
            audits["variants"][code]=data
            row={"code":code,**row,"warnings":" | ".join(warnings)}
            print(code,row["mass_g"],"g",data.get("audit",{}),warnings[:4],flush=True)
            table.append(row)
    return table,audits


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--root",type=Path,default=Path("output/bench/mechanical"))
    cli.add_argument("--temp",type=Path)
    cli.add_argument("--exe",default="prusa-slicer")
    cli.add_argument("--name",default="slicing")
    cli.add_argument("--angle",type=int)
    cli.add_argument("--codes",nargs="+",default=["T1","T2","W","Q","S","M648","M848","A","B"])
    args=cli.parse_args()
    extra=["--bridge-angle",str(args.angle)] if args.angle else []
    rows,info=run(args.root,args.temp,args.exe,args.codes,extra)
    with (args.root/(args.name+".csv")).open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader()
        writer.writerows(rows)
    (args.root/(args.name+".json")).write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
