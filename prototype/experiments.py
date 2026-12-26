"""Run a finite list of independent CFD groups, one solver per active group.

This is a convenience wrapper around series and array_study. Workers hold
the same work/output locks as their single-group counterparts. Stops when
the supplied list is done. No hardware connections.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from . import array_study,series
from .exclusive import study_lock


def group(name,root,work):
    try:
        cases=series.study(name)
    except ValueError:
        array_study.cases(name)
        cases=None
    subdir=work/("finite" if cases is None else "")/name
    out=root/("array" if cases is None else "cfd")/name
    print("Beginning",name,flush=True)
    with study_lock(subdir),study_lock(out):
        if cases is None:
            array_study.batch(name,subdir.parent,out.parent)
        else:
            series.batch(cases,subdir,out,1,temporary=True,resume=True,turns=True)
    print("Finished",name,flush=True)


def run(groups,root,work,workers):
    if len(set(groups))!=len(groups) or workers<=0:
        raise ValueError("Check groups and number of workers")
    errors=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(group,name,root,work):name for name in groups}
        for future in as_completed(tasks):
            name=tasks[future]
            try:
                future.result()
            except Exception as exc:
                import traceback
                print("Study failed",name,repr(exc),flush=True)
                traceback.print_exc()
                errors.append(name)
    if errors:raise RuntimeError("Incomplete studies "+str(errors))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("groups",nargs="+")
    cli.add_argument("--root",type=Path,default=Path("output/bench"))
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=2)
    a=cli.parse_args()
    run(a.groups,a.root,a.work,a.jobs)
