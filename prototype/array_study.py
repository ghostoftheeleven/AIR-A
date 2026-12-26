"""Parametric studies of the finite screen with restartable checkpoints."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from itertools import product
from pathlib import Path
import tempfile
import json
from .array_flow import Array,run,settings
from .array_read import summarize
from .cfd import continue_case
from .series import write_table
from .read_flow import times


def cases(group):
    if group in ("pair","pair14"):
        n=10 if group=="pair" else 14
        # Compare configurations that could be built by turning a cassette
        # over about its axial centreline, keeping the same bell and mask.
        return [(f"{'inverted' if flip else 'quartic'}_{round(w*10)}_{round(100*speed)}",
                 Array(n=n,speed=speed,flip=flip,opening=w,boundary="total"))
                for w,speed,flip in product((64.8,84.8),(1.5,.75,2.25),(True,False))
                if speed!=1.5 or (flip and (w==64.8 or n==14))]
    if group=="center":
        # A true mirror-symmetric control. The original S is a different
        # control: identical port locations to Q, shifted down by 4.6 mm.
        return [(f"straight_center_{round(w*10)}",Array(kind="straight",opening=w,
                    n=10,rise=0.,boundary="total")) for w in (64.8,84.8,0.)]
    fine_masks={"finer":(84.8,),"finerN":(64.8,),"finer0":(0.,)}
    if group in ("first","open","base",*fine_masks):
        n={"first":10,"open":10,"base":14}.get(group,20)
        bc="static" if group=="first" else "total"
        cases=[(f"{kind}_{round(opening*10)}",Array(kind=kind,opening=opening,n=n,boundary=bc))
               for opening,kind in product(fine_masks.get(group,(84.8,64.8,0.)),("quartic","straight"))]
        if group in ("first","open"):
            cases.append(("inverted_848",Array(flip=True,n=n,boundary=bc)))
        return cases
    if group=="room":
        init=Array(n=14,boundary="total")
        return [("long",replace(init,passes=10.,frames=307)),
                ("wider",replace(init,outer=160.,radius=188.,frames=240)),
                ("long_feed",replace(init,entry=30.,frames=217))]
    raise ValueError(f"Unknown group {group}")


def single(key,r,work,out):
    saved=out/(key+".json")
    if saved.is_file():
        cfg=json.loads((out/(key+"_config.json")).read_text())["array"]
        if Array(**cfg)!=r:raise ValueError("Existing output differs from request")
        return json.loads(saved.read_text())
    match=list(work.glob(f"{key}_*/{key}/log.run"))
    if len(match)>1:raise ValueError("Multiple checkpoint folders for "+key)
    if match:
        home=match[0].parent
        cfg=json.loads((home/"geometry.json").read_text())["array"]
        if Array(**cfg)!=r:raise ValueError("Checkpoint does not match request")
        at=times(home)[-1].name
        print("Resuming",key,at,flush=True)
        continue_case(home,settings(r))
        (out/(key+"_restart.txt")).write_text(at+"\n")
        return summarize(home,out)
    with tempfile.TemporaryDirectory(prefix=key+"_",dir=work) as tmp:
        home=Path(tmp)/key
        run(home,r)
        return summarize(home,out)


def batch(group,work,out):
    work=work/group
    out=out/group
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    table=[]
    for key,r in cases(group):
        table.append(single(key,r,work,out))
        write_table(out/"summary.csv",table)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("group")
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path,default=Path("output/bench/array"))
    arg=cli.parse_args()
    from .exclusive import study_lock
    with study_lock(arg.work/arg.group),study_lock(arg.out/arg.group):
        batch(arg.group,arg.work,arg.out)
