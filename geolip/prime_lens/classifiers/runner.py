"""Registered small classifier stage; CPU only, no Hub or network access."""
import os
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"

import argparse
import csv
import gzip
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import time
import numpy as np
import psutil
from threadpoolctl import threadpool_info
from ..metric import make_clock
from .core import init_params,loss_grad,metrics,fit_metric,direction
from .data import make_data,batches

ARMS=("adam","lens","prime","nonprime","scrambled","scalar")
INITIAL_RATES=(.001,.003,.01,.03,.1,.3)
STEPS=240
PROTOCOL_HASH="b9dd076e370e2b6a544fd910e494ee5e9944a971074bdc169e6c9b285e6f4f2a"
LIMITS={"tune":1200.,"evaluate":300.,"repeat":180.,"pilot":120.}

def clean(x):
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x): return None
    return x

def save(path,value):
    Path(path).write_text(json.dumps(clean(value),sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def implementation_hash():
    root=Path(__file__).parent
    paths=[root/n for n in ("core.py","data.py","runner.py")]+[root.parent/"metric.py"]
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n",b"\n") for p in paths)).hexdigest()

def memory_bytes():
    info=psutil.Process().memory_info()
    return int(getattr(info,"peak_wset",info.rss))

def add_diagnostics(total,diag):
    for key,value in diag.items():
        if isinstance(value,(int,float,np.number)) and (key.endswith("_seconds") or key.endswith("_calls") or
               key.endswith("_examples") or key.endswith("_count") or key.endswith("_hits") or
               key in ("zero_pullbacks","fallbacks","curvature_clips","factorizations","metric_solves",
                       "probe_forward_passes","jacobian_evaluations","curvature_refreshes","eigenvalue_clips")):
            total[key]=total.get(key,0)+float(value)

def target_met(ce,acc):
    return ce<=.5 and acc>=.85

def train_one(data,seed,arm,lr,deadline,held=False,steps=STEPS):
    """Train fixed horizon; test reads happen only after all parameter updates."""
    started=time.perf_counter()
    order=batches(data,seed,steps)
    theta=init_params(seed+110000)
    last_finite=theta.copy()
    target_theta=None
    m=np.zeros_like(theta);v=np.zeros_like(theta)
    clock=make_clock(len(data.probes)*10,seed+310000) if arm not in ("adam","lens") else None
    cache=None
    counts={"gradient_calls":0,"gradient_examples":0,"dev_calls":0,"dev_examples":0,
            "test_calls":0,"test_examples":0,"final_train_calls":0,"final_train_examples":0,
            "curvature_refreshes":0,"metric_steps":0,"fallbacks":0}
    timing={"gradient_seconds":0.,"dev_seconds":0.,"adam_seconds":0.,"held_read_seconds":0.}
    core_cost={}
    records=[]
    trace=[]
    status,reason="complete",""
    target_step,target_seconds=None,None
    peak=memory_bytes()
    step=0
    last_dev_ce,last_dev_acc=None,None
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            for step in range(steps+1):
                if time.perf_counter()>=deadline:
                    status,reason="resource_stop","phase wall deadline"
                    break
                if step==0 or step%10==0 or step==steps:
                    mark=time.perf_counter()
                    last_dev_ce,last_dev_acc=metrics(theta,data.X[data.dev],data.y[data.dev])
                    timing["dev_seconds"]+=time.perf_counter()-mark
                    counts["dev_calls"]+=1;counts["dev_examples"]+=len(data.dev)
                    peak=max(peak,memory_bytes())
                    if peak>1024**3:
                        status,reason="resource_stop","process RSS/peak exceeds 1 GiB"
                        break
                    if not np.isfinite(last_dev_ce) or last_dev_ce>100:
                        raise FloatingPointError("nonfinite or >100 dev cross-entropy")
                    new_target=target_step is None and target_met(last_dev_ce,last_dev_acc)
                    if new_target:
                        target_step=step
                        target_theta=theta.copy()
                    records.append({"step":step,"seconds":0.,"dev_ce":last_dev_ce,
                                    "dev_accuracy":last_dev_acc,"theta_norm":float(np.linalg.norm(theta)),
                                    "peak_process_bytes":peak})
                    elapsed=time.perf_counter()-started
                    records[-1]["seconds"]=elapsed
                    if new_target: target_seconds=elapsed
                if step==steps: break
                idx=order[step]
                mark=time.perf_counter()
                loss,g=loss_grad(theta,data.X[idx],data.y[idx])
                timing["gradient_seconds"]+=time.perf_counter()-mark
                counts["gradient_calls"]+=1;counts["gradient_examples"]+=len(idx)
                if not np.isfinite(loss) or loss>100 or not np.isfinite(g).all():
                    raise FloatingPointError("nonfinite gradient or >100 batch cross-entropy")
                if arm=="adam":
                    mark=time.perf_counter()
                    m=.9*m+.1*g; v=.999*v+.001*g*g
                    update=(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
                    timing["adam_seconds"]+=time.perf_counter()-mark
                else:
                    if step%5==0:
                        cache,cd=fit_metric(theta,data.X[data.probes],rho=.1)
                        add_diagnostics(core_cost,cd)
                        counts["curvature_refreshes"]+=1
                        if step%10==0: trace.append({"step":step,"kind":"curvature","diagnostics":clean(cd)})
                    update,dd=direction(theta,g,data.X[data.probes],cache,step,arm,clock)
                    add_diagnostics(core_cost,dd)
                    counts["metric_steps"]+=1
                    if step%10==0: trace.append({"step":step,"kind":"direction","diagnostics":clean(dd)})
                    if np.any(g!=0) and float(g@update)<=0:
                        raise FloatingPointError("non-descent curvature direction")
                candidate=theta-lr*update
                if not np.isfinite(candidate).all() or np.linalg.norm(candidate)>1e6:
                    raise FloatingPointError("nonfinite parameters or norm >1e6")
                theta=candidate
                last_finite=theta.copy()
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        status,reason="failed",type(exc).__name__+": "+str(exc)
        theta=last_finite.copy()
    training_seconds=time.perf_counter()-started
    mark=time.perf_counter()
    train_ce=train_acc=final_dev_ce=final_dev_acc=None
    final_test_ce=final_test_acc=target_test_ce=target_test_acc=None
    try:
        train_ce,train_acc=metrics(theta,data.X[data.train],data.y[data.train])
        final_dev_ce,final_dev_acc=metrics(theta,data.X[data.dev],data.y[data.dev])
        counts["final_train_calls"]+=1;counts["final_train_examples"]+=len(data.train)
        counts["dev_calls"]+=1;counts["dev_examples"]+=len(data.dev)
        if held:
            final_test_ce,final_test_acc=metrics(theta,data.X[data.test],data.y[data.test])
            counts["test_calls"]+=1;counts["test_examples"]+=len(data.test)
            if target_theta is not None:
                target_test_ce,target_test_acc=metrics(target_theta,data.X[data.test],data.y[data.test])
                counts["test_calls"]+=1;counts["test_examples"]+=len(data.test)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        status="failed"
        reason += " | final metrics: "+type(exc).__name__+": "+str(exc)
    timing["held_read_seconds"]=time.perf_counter()-mark
    peak=max(peak,memory_bytes())
    summary={"seed":seed,"arm":arm,"lr":lr,"status":status,"reason":reason,
             "updates":step,"target_reached":target_step is not None and status=="complete",
             "target_updates":target_step,"target_seconds":target_seconds,
             "training_seconds":training_seconds,"total_seconds":time.perf_counter()-started,
             "final_train_ce":train_ce,"final_train_accuracy":train_acc,
             "final_dev_ce":final_dev_ce,"final_dev_accuracy":final_dev_acc,
             "final_test_ce":final_test_ce,"final_test_accuracy":final_test_acc,
             "target_test_ce":target_test_ce,"target_test_accuracy":target_test_acc,
             "parameter_count":len(theta),"peak_process_bytes":peak,
             "counts":counts,"timing":timing,"core_cost":core_cost,"diagnostics":trace}
    return clean(summary),records,theta,target_theta

def score(rows):
    return (sum(r["status"]!="complete" for r in rows),
            sum(not r["target_reached"] for r in rows),
            float(np.median([r["target_updates"] if r["target_reached"] else STEPS+1 for r in rows])),
            float(np.median([r["final_dev_ce"] if r["final_dev_ce"] is not None else 1e300 for r in rows])),
            -float(np.median([r["final_dev_accuracy"] or 0. for r in rows])))

def choose(rows,grid):
    return {arm: min(grid,key=lambda lr:(score([r for r in rows if r["arm"]==arm and r["lr"]==lr]),lr)) for arm in ARMS}

def validate_selection(path,data,source):
    path=Path(path)
    selected=json.loads(path.read_text())
    manifest=json.loads((path.parent/"manifest.json").read_text())
    completion=json.loads((path.parent/"completion.json").read_text())
    required=("selected.json","completion.json","summary.json","split.json","environment.json","model.json")
    if not completion["complete"] or any(manifest.get(n)!=digest(path.parent/n) for n in required):
        raise ValueError("Tuning evidence incomplete or modified")
    summary=json.loads((path.parent/"summary.json").read_text())
    if len(summary)!=completion["completed_runs"] or len(summary)!=len(selected["grid"])*len(ARMS)*2:
        raise ValueError("Tuning census does not cover the registered arm/seed/grid product")
    if choose(summary,selected["grid"])!=selected["settings"]:
        raise ValueError("Selection does not follow the frozen dev scoring rule")
    for key,value in (("protocol_sha256",PROTOCOL_HASH),("source_sha",source),
                      ("implementation_sha256",implementation_hash()),("split_sha256",data.metadata["split_sha256"])):
        if selected.get(key)!=value: raise ValueError("Selection mismatch: "+key)
    return selected

def run(phase,out,selection,source):
    began=time.perf_counter()
    deadline=began+LIMITS[phase]
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/"weights").mkdir()
    data=make_data()
    if phase=="pilot":
        # Timing-only synthetic arrays; no real image accuracy read.
        data.X=np.random.default_rng(997).normal(size=data.X.shape)*.1
        data.y=np.arange(len(data.y))%10
    chosen=validate_selection(selection,data,source) if phase in ("evaluate","repeat") else None
    save(out/"split.json",data.metadata)
    save(out/"model.json",{"format":"numpy-npz-arrays-only","allow_pickle":False,"input_features":64,"hidden":6,"classes":10,"parameters":460,"activation":"tanh","input_scale":"raw_pixels/16","dtype":"float64","packing":"U(6,65) then V(10,7), row-major; biases last","checkpoint_rule":"final fixed240 steps plus first dev target crossing","weights_publication":"local only; no GitHub or Hub weight upload"})
    info={name:metadata.version(name) for name in ("numpy","scipy","scikit-learn","psutil","threadpoolctl","geolip-prime-lens")}
    env={"phase":phase,"python":platform.python_version(),"platform":platform.platform(),
         "processor":platform.processor(),"packages":info,"source_sha":source,
         "protocol_sha256":PROTOCOL_HASH,"implementation_sha256":implementation_hash(),
         "split_sha256":data.metadata["split_sha256"],"selection_sha256":digest(selection) if selection else None,
         "threadpools":[{k:p.get(k) for k in ("internal_api","num_threads","prefix","version")} for p in threadpool_info()],
         "wall_budget_seconds":LIMITS[phase],"parameter_count":460,"updates":STEPS,"batch_size":64}
    if any(p["num_threads"]!=1 for p in env["threadpools"]):
        raise RuntimeError("BLAS thread limit not one")
    save(out/"environment.json",env)
    rows=[];grid=list(INITIAL_RATES);round_number=0;complete=True;rounds=[]
    upper_expansions=0;lower_expansions=0
    rng=np.random.default_rng({"tune":5401,"evaluate":5402,"repeat":5403,"pilot":5404}[phase])
    with (out/"runs.jsonl").open("w",encoding="utf-8") as raw,gzip.open(out/"curves.csv.gz","wt",encoding="utf-8",newline="") as cf:
        writer=csv.DictWriter(cf,fieldnames=["run_id","seed","arm","lr","repeat","step","seconds","dev_ce","dev_accuracy","theta_norm","peak_process_bytes"])
        writer.writeheader()
        while True:
            if phase=="tune":
                new_rates=grid if round_number==0 else additions
                jobs=[(s,a,lr,0) for s in (301,302) for a in ARMS for lr in new_rates]
            elif phase=="pilot": jobs=[(997,a,.01,0) for a in ARMS]
            else:
                seeds=(401,402,403,404,405) if phase=="evaluate" else (401,)
                repeats=(0,) if phase=="evaluate" else (1,2)
                jobs=[(s,a,chosen["settings"][a],rep) for s in seeds for a in ARMS for rep in repeats]
            rng.shuffle(jobs)
            rounds.append({"round":round_number,"rates":new_rates if phase=="tune" else None,"expected_runs":len(jobs)})
            for number,(seed,arm,lr,repeat) in enumerate(jobs):
                if time.perf_counter()>=deadline:
                    complete=False;break
                row,curve,theta,target=train_one(data,seed,arm,lr,deadline,held=phase in ("evaluate","repeat"),steps=10 if phase=="pilot" else STEPS)
                rid=f"{phase}-r{round_number}-{len(rows):04d}-{arm}-s{seed}"
                weight_path=out/"weights"/(rid+".npz")
                np.savez_compressed(weight_path,final=theta,**({"target":target} if target is not None else {}))
                row.update(run_id=rid,repeat=repeat,round=round_number,weights="weights/"+weight_path.name,weights_sha256=digest(weight_path))
                save(weight_path.with_suffix(".json"),{"run_id":rid,"seed":seed,"arm":arm,"lr":lr,"repeat":repeat,"status":row["status"],"updates":row["updates"],"target_updates":row["target_updates"],"dataset_sha256":data.metadata["dataset_sha256"],"split_sha256":data.metadata["split_sha256"],"protocol_sha256":PROTOCOL_HASH,"source_sha":source,"implementation_sha256":implementation_hash(),"weights_sha256":digest(weight_path),"config":"../model.json","metrics":{k:v for k,v in row.items() if k.startswith("final_") or k.startswith("target_")},"allow_pickle":False})
                rows.append(row)
                raw.write(json.dumps(clean(row),allow_nan=False)+"\n");raw.flush()
                for point in curve: writer.writerow({"run_id":rid,"seed":seed,"arm":arm,"lr":lr,"repeat":repeat,**point})
                print(f"{phase} round {round_number}: {number+1}/{len(jobs)}; total {len(rows)}; elapsed {time.perf_counter()-began:.1f}s",flush=True)
                if row["status"]=="resource_stop":
                    complete=False;break
            if not complete or phase!="tune": break
            settings=choose(rows,grid)
            low=any(lr==min(grid) for lr in settings.values())
            high=any(lr==max(grid) for lr in settings.values())
            if round_number==2 or not (low or high): break
            additions=[]
            if low:
                additions += ([.0001,.0003] if lower_expansions==0 else [.00001,.00003])
                lower_expansions+=1
            if high:
                additions += ([1.,3.] if upper_expansions==0 else [10.,30.])
                upper_expansions+=1
            additions=[lr for lr in additions if lr not in grid]
            grid=sorted(grid+additions)
            round_number+=1
    save(out/"summary.json",[{k:v for k,v in r.items() if k!="diagnostics"} for r in rows])
    if phase=="tune" and complete:
        settings=choose(rows,grid)
        save(out/"selected.json",{"settings":settings,"grid":grid,"rounds":rounds,
             "boundary_arms":[a for a,lr in settings.items() if lr in (min(grid),max(grid))],
             "protocol_sha256":PROTOCOL_HASH,"implementation_sha256":implementation_hash(),
             "source_sha":source,"split_sha256":data.metadata["split_sha256"]})
    save(out/"completion.json",{"complete":complete,"completed_runs":len(rows),
          "expected_runs":sum(x["expected_runs"] for x in rounds),"phase_wall_seconds":time.perf_counter()-began,
          "max_process_bytes":max((r["peak_process_bytes"] for r in rows),default=memory_bytes()),"rounds":rounds})
    save(out/"manifest.json",{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name!="manifest.json"})
    print(json.dumps({"phase":phase,"complete":complete,"runs":len(rows),"out":str(out)}),flush=True)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=tuple(LIMITS))
    parser.add_argument("--out",required=True)
    parser.add_argument("--selection")
    parser.add_argument("--source-sha",required=True)
    args=parser.parse_args(argv)
    if args.phase in ("evaluate","repeat") and not args.selection: parser.error("--selection required")
    run(args.phase,args.out,args.selection,args.source_sha)

if __name__=="__main__":
    main()