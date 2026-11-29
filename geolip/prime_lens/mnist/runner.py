"""MNIST v3 runner; separate from the preserved v2 classifier implementation."""
import os
for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key]="1"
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
from threadpoolctl import threadpool_info
from ..classifiers.runner import clean,save,digest,memory_bytes,add_diagnostics
from ..metric import make_clock
from .core import Model
from .data import make_data,prepare

MODEL=Model()
ARMS=("adam","lens","prime","nonprime","scrambled","scalar")
INITIAL_RATES=(.0001,.0003,.001,.003,.01,.03)
PROTOCOL_HASH="f1f5d5d88abddf698d56785104d40e584d04204f1bfd16bfd4eb4b1246e0077a"
ADDENDUM_HASH="5dde027801c4f1035ce6761d9ea4fcf2fd1ddc61d11e9472563029386d1831e8"
LIMITS={"pilot":120.,"tune":1500.,"evaluate":600.,"repeat":300.}

def implementation_hash():
    root=Path(__file__).parent
    paths=[root/n for n in ("core.py","data.py","runner.py")]
    paths += [root.parent/"metric.py",root.parent/"classifiers/core.py",root.parent/"classifiers/runner.py"]
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n",b"\n") for p in paths)).hexdigest()

def batches(data,seed,steps):
    rng=np.random.default_rng(seed+210000);result=[]
    while len(result)<steps:
        order=rng.permutation(data.train)
        result.extend(order[i:i+256] for i in range(0,len(order),256))
    return result[:steps]

def measure(data,theta,indices):
    loss=accuracy=0.;n=len(indices)
    for begin in range(0,n,1024):
        idx=indices[begin:begin+1024];X,y=data.batch(idx)
        ce,acc=MODEL.metrics(theta,X,y)
        loss+=ce*len(idx);accuracy+=acc*len(idx)
    return loss/n,accuracy/n

def measure_test(test,theta):
    raw,y=test;loss=accuracy=0.;n=len(y)
    for begin in range(0,n,1024):
        X=raw[begin:begin+1024].astype(np.float64)/255.
        ce,acc=MODEL.metrics(theta,X,y[begin:begin+1024])
        loss+=ce*len(X);accuracy+=acc*len(X)
    return loss/n,accuracy/n

def train_one(data,seed,arm,lr,deadline,test=None,steps=1000):
    started=time.perf_counter()
    order=batches(data,seed,steps)
    theta=MODEL.init_params(seed+110000);last_finite=theta.copy();target_theta=None
    m=np.zeros_like(theta);v=np.zeros_like(theta)
    clock=make_clock(len(data.probes)*10,seed+310000) if arm not in ("adam","lens") else None
    cache=basis=None
    probes=data.batch(data.probes)[0] if arm!="adam" else None
    counts={"gradient_calls":0,"gradient_examples":0,"dev_calls":0,"dev_examples":0,
            "test_calls":0,"test_examples":0,"final_train_calls":0,"final_train_examples":0,
            "curvature_refreshes":0,"metric_steps":0,"fallbacks":0}
    timing={"gradient_seconds":0.,"dev_seconds":0.,"adam_seconds":0.,"held_read_seconds":0.}
    core_cost={};records=[];trace=[];scalar_trace=[];status,reason="complete",""
    target_step=target_seconds=None;peak=memory_bytes();step=0
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            for step in range(steps+1):
                if time.perf_counter()>=deadline:
                    status,reason="resource_stop","phase wall deadline";break
                if step==0 or step%25==0 or step==steps:
                    mark=time.perf_counter();ce,acc=measure(data,theta,data.dev)
                    timing["dev_seconds"]+=time.perf_counter()-mark
                    counts["dev_calls"]+=1;counts["dev_examples"]+=len(data.dev)
                    peak=max(peak,memory_bytes())
                    if peak>1024**3:
                        status,reason="resource_stop","process peak exceeds1GiB";break
                    if not np.isfinite(ce) or ce>100: raise FloatingPointError("nonfinite or >100 devCE")
                    new_target=target_step is None and ce<=.35 and acc>=.90
                    if new_target: target_step=step;target_theta=theta.copy()
                    records.append({"step":step,"seconds":0.,"dev_ce":ce,"dev_accuracy":acc,
                                    "theta_norm":float(np.linalg.norm(theta)),"peak_process_bytes":peak})
                    elapsed=time.perf_counter()-started;records[-1]["seconds"]=elapsed
                    if new_target: target_seconds=elapsed
                if step==steps: break
                idx=order[step];mark=time.perf_counter();X,y=data.batch(idx)
                loss,g=MODEL.loss_grad(theta,X,y)
                timing["gradient_seconds"]+=time.perf_counter()-mark
                counts["gradient_calls"]+=1;counts["gradient_examples"]+=len(idx)
                if not np.isfinite(loss) or loss>100 or not np.isfinite(g).all():
                    raise FloatingPointError("nonfinite gradient or >100 batchCE")
                if arm=="adam":
                    mark=time.perf_counter();m=.9*m+.1*g;v=.999*v+.001*g*g
                    update=(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
                    timing["adam_seconds"]+=time.perf_counter()-mark
                else:
                    if step%5==0:
                        cache,cd=MODEL.fit_metric(theta,probes,rho=.1,basis=basis)
                        basis=cache["basis"];add_diagnostics(core_cost,cd)
                        counts["curvature_refreshes"]+=1
                        if step%25==0: trace.append({"step":step,"kind":"curvature","diagnostics":clean(cd)})
                    update,dd=MODEL.direction(theta,g,probes,cache,step,arm,clock)
                    add_diagnostics(core_cost,dd);counts["metric_steps"]+=1
                    if arm=="scalar":
                        scalar_trace.append({"step":step,**{k:dd.get(k) for k in ("scalar_numerator","scalar_denominator","scalar_multiplier","scalar_zero_gradient","gradient_norm","pullback_floor_hits","norm_floor_hits","zero_pullbacks")}})
                    if step%25==0: trace.append({"step":step,"kind":"direction","diagnostics":clean(dd)})
                    if np.any(g!=0) and float(g@update)<=0: raise FloatingPointError("non-descent direction")
                candidate=theta-lr*update
                if not np.isfinite(candidate).all() or np.linalg.norm(candidate)>1e6:
                    raise FloatingPointError("nonfinite parameters or norm>1e6")
                theta=candidate;last_finite=theta.copy()
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        status,reason="failed",type(exc).__name__+": "+str(exc);theta=last_finite.copy()
    training_seconds=time.perf_counter()-started;mark=time.perf_counter()
    train_ce=train_acc=dev_ce=dev_acc=test_ce=test_acc=target_ce=target_acc=None
    try:
        train_ce,train_acc=measure(data,theta,data.train);dev_ce,dev_acc=measure(data,theta,data.dev)
        counts["final_train_calls"]+=1;counts["final_train_examples"]+=len(data.train)
        counts["dev_calls"]+=1;counts["dev_examples"]+=len(data.dev)
        if test is not None:
            test_ce,test_acc=measure_test(test,theta);counts["test_calls"]+=1;counts["test_examples"]+=len(test[1])
            if target_theta is not None:
                target_ce,target_acc=measure_test(test,target_theta);counts["test_calls"]+=1;counts["test_examples"]+=len(test[1])
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        status="failed";reason+=" | final metrics: "+type(exc).__name__+": "+str(exc)
    timing["held_read_seconds"]=time.perf_counter()-mark;peak=max(peak,memory_bytes())
    row={"seed":seed,"arm":arm,"lr":lr,"status":status,"reason":reason,"updates":step,
         "target_reached":target_step is not None and status=="complete","target_updates":target_step,
         "target_seconds":target_seconds,"training_seconds":training_seconds,"total_seconds":time.perf_counter()-started,
         "final_train_ce":train_ce,"final_train_accuracy":train_acc,"final_dev_ce":dev_ce,"final_dev_accuracy":dev_acc,
         "final_test_ce":test_ce,"final_test_accuracy":test_acc,"target_test_ce":target_ce,"target_test_accuracy":target_acc,
         "parameter_count":len(theta),"peak_process_bytes":peak,"counts":counts,"timing":timing,
         "core_cost":core_cost,"diagnostics":trace,"scalar_trace":scalar_trace}
    return clean(row),records,theta,target_theta

def score(rows,steps):
    return (sum(r["status"]!="complete" for r in rows),sum(not r["target_reached"] for r in rows),
            float(np.median([r["target_updates"] if r["target_reached"] else steps+1 for r in rows])),
            float(np.median([r["final_dev_ce"] if r["final_dev_ce"] is not None else 1e300 for r in rows])),
            -float(np.median([r["final_dev_accuracy"] or 0. for r in rows])))

def choose(rows,grid,steps):
    return {a:min(grid,key=lambda lr:(score([r for r in rows if r["arm"]==a and r["lr"]==lr],steps),lr)) for a in ARMS}

def pilot_horizon(rows):
    if len(rows)!=12 or any(r["status"]!="complete" or r["updates"]!=50 for r in rows):
        raise ValueError("All twelve pilot runs must complete50updates before choosing a horizon")
    times={a:max(r["training_seconds"] for r in rows if r["arm"]==a) for a in ARMS}
    estimates={str(h):120.+27.*sum(times.values())*h/50. for h in (1000,500,250)}
    return next((h for h in (1000,500,250) if estimates[str(h)]<=2100.),None),estimates

def validate_config(path,data,source):
    path=Path(path);config=json.loads(path.read_text());manifest=json.loads((path.parent/"manifest.json").read_text())
    for name in ("config.json","completion.json","summary.json","environment.json","split.json"):
        if manifest.get(name)!=digest(path.parent/name): raise ValueError("Pilot evidence missing or modified: "+name)
    completion=json.loads((path.parent/"completion.json").read_text());rows=json.loads((path.parent/"summary.json").read_text())
    horizon,estimates=pilot_horizon(rows)
    if not completion["complete"] or horizon is None or config["steps"]!=horizon or config["estimates"]!=estimates:
        raise ValueError("Pilot did not produce the registered resource choice")
    for k,v in (("source_sha",source),("implementation_sha256",implementation_hash()),
                ("protocol_sha256",PROTOCOL_HASH),("scalar_addendum_sha256",ADDENDUM_HASH),("dataset_sha256",data.metadata["dataset_sha256"])):
        if config.get(k)!=v: raise ValueError("Config mismatch: "+k)
    return config

def validate_selection(path,data,source,config_path,steps):
    path=Path(path);selected=json.loads(path.read_text());manifest=json.loads((path.parent/"manifest.json").read_text())
    completion=json.loads((path.parent/"completion.json").read_text())
    required=("selected.json","completion.json","summary.json","split.json","environment.json","model.json")
    if not completion["complete"] or any(manifest.get(n)!=digest(path.parent/n) for n in required):
        raise ValueError("Tuning evidence incomplete or modified")
    summary=json.loads((path.parent/"summary.json").read_text())
    expected={(a,s,lr) for a in ARMS for s in (501,502) for lr in selected["grid"]}
    actual=[(r["arm"],r["seed"],r["lr"]) for r in summary]
    if len(summary)!=completion["completed_runs"] or len(actual)!=len(expected) or set(actual)!=expected:
        raise ValueError("Tuning census does not cover registered arm/seed/grid")
    if choose(summary,selected["grid"],steps)!=selected["settings"]: raise ValueError("Selection violates dev scoring")
    for k,v in (("protocol_sha256",PROTOCOL_HASH),("scalar_addendum_sha256",ADDENDUM_HASH),("source_sha",source),("implementation_sha256",implementation_hash()),
                ("split_sha256",data.metadata["split_sha256"]),("config_sha256",digest(config_path)),("steps",steps)):
        if selected.get(k)!=v: raise ValueError("Selection mismatch: "+k)
    return selected

def run(phase,out,selection,source,cache_root,config_path=None):
    began=time.perf_counter();deadline=began+LIMITS[phase]
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/"weights").mkdir()
    data=make_data(cache_root,pilot=phase=="pilot")
    config=validate_config(config_path,data,source) if phase!="pilot" else None
    steps=50 if phase=="pilot" else config["steps"]
    chosen=validate_selection(selection,data,source,config_path,steps) if phase in ("evaluate","repeat") else None
    test=None
    if phase in ("evaluate","repeat"):
        # Official test is accessible only after BOTH scientific locks validate.
        prepare(cache_root,include_test=True);test=data.load_test();save(out/"test-provenance.json",data.test_metadata)
    save(out/"split.json",data.metadata)
    save(out/"model.json",{"format":"numpy-npz-arrays-only","allow_pickle":False,"input_features":784,"hidden":8,
         "classes":10,"parameters":6370,"activation":"tanh","input_scale":"raw_pixels/255","dtype":"float64",
         "packing":"U(8,785) then V(10,9), row-major; biases last","steps":steps,
         "checkpoint_rule":"final fixed horizon plus first dev target crossing","weights_publication":"local only"})
    info={n:metadata.version(n) for n in ("numpy","scipy","scikit-learn","psutil","threadpoolctl","geolip-prime-lens")}
    env={"phase":phase,"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),
         "packages":info,"source_sha":source,"protocol_sha256":PROTOCOL_HASH,"scalar_addendum_sha256":ADDENDUM_HASH,"implementation_sha256":implementation_hash(),
         "split_sha256":data.metadata["split_sha256"],"selection_sha256":digest(selection) if selection else None,
         "config_sha256":digest(config_path) if config_path else None,"wall_budget_seconds":LIMITS[phase],
         "parameter_count":6370,"updates":steps,"batch_size":256,"official_test_accessed":test is not None,
         "threadpools":[{k:p.get(k) for k in ("internal_api","num_threads","prefix","version")} for p in threadpool_info()]}
    if any(p["num_threads"]!=1 for p in env["threadpools"]): raise RuntimeError("BLAS threads must equal1")
    save(out/"environment.json",env)
    rows=[];grid=list(INITIAL_RATES);round_number=0;complete=True;rounds=[];upper_expansions=lower_expansions=0
    rng=np.random.default_rng({"tune":6401,"evaluate":6402,"repeat":6403,"pilot":6404}[phase])
    with (out/"runs.jsonl").open("w",encoding="utf-8") as raw,gzip.open(out/"curves.csv.gz","wt",encoding="utf-8",newline="") as cf:
        writer=csv.DictWriter(cf,fieldnames=["run_id","seed","arm","lr","repeat","step","seconds","dev_ce","dev_accuracy","theta_norm","peak_process_bytes"]);writer.writeheader()
        while True:
            if phase=="tune":
                new_rates=grid if round_number==0 else additions
                jobs=[(s,a,lr,0) for s in (501,502) for a in ARMS for lr in new_rates]
            elif phase=="pilot": jobs=[(s,a,.003,0) for s in (901,902) for a in ARMS]
            else:
                seeds=(601,602,603,604,605) if phase=="evaluate" else (601,)
                repeats=(0,) if phase=="evaluate" else (1,2)
                jobs=[(s,a,chosen["settings"][a],rep) for s in seeds for a in ARMS for rep in repeats]
            rng.shuffle(jobs);rounds.append({"round":round_number,"rates":new_rates if phase=="tune" else None,"expected_runs":len(jobs)})
            for number,(seed,arm,lr,repeat) in enumerate(jobs):
                if time.perf_counter()>=deadline: complete=False;break
                row,curve,theta,target=train_one(data,seed,arm,lr,deadline,test=test,steps=steps)
                rid=f"{phase}-r{round_number}-{len(rows):04d}-{arm}-s{seed}";wp=out/"weights"/(rid+".npz")
                np.savez_compressed(wp,final=theta,**({"target":target} if target is not None else {}))
                row.update(run_id=rid,repeat=repeat,round=round_number,weights="weights/"+wp.name,weights_sha256=digest(wp))
                save(wp.with_suffix(".json"),{"run_id":rid,"seed":seed,"arm":arm,"lr":lr,"repeat":repeat,"status":row["status"],
                     "updates":row["updates"],"target_updates":row["target_updates"],"dataset_sha256":data.metadata["dataset_sha256"],
                     "split_sha256":data.metadata["split_sha256"],"protocol_sha256":PROTOCOL_HASH,"scalar_addendum_sha256":ADDENDUM_HASH,"source_sha":source,
                     "implementation_sha256":implementation_hash(),"weights_sha256":digest(wp),"config":"../model.json",
                     "metrics":{k:v for k,v in row.items() if k.startswith("final_") or k.startswith("target_")},"allow_pickle":False})
                rows.append(row);raw.write(json.dumps(clean(row),allow_nan=False)+"\n");raw.flush()
                for point in curve: writer.writerow({"run_id":rid,"seed":seed,"arm":arm,"lr":lr,"repeat":repeat,**point})
                print(f"{phase} round{round_number}: {number+1}/{len(jobs)}; {arm}; {row['status']}; total{len(rows)}; elapsed{time.perf_counter()-began:.1f}s",flush=True)
                if row["status"]=="resource_stop": complete=False;break
            if not complete or phase!="tune": break
            settings=choose(rows,grid,steps);low=any(lr==min(grid) for lr in settings.values());high=any(lr==max(grid) for lr in settings.values())
            if round_number==2 or not (low or high): break
            additions=[]
            if low:
                additions+=([.00001,.00003] if lower_expansions==0 else [.000001,.000003]);lower_expansions+=1
            if high:
                additions+=([.1,.3] if upper_expansions==0 else [1.,3.]);upper_expansions+=1
            additions=[lr for lr in additions if lr not in grid];grid=sorted(grid+additions);round_number+=1
    save(out/"summary.json",[{k:v for k,v in r.items() if k!="diagnostics"} for r in rows])
    if phase=="tune" and complete:
        save(out/"selected.json",{"settings":choose(rows,grid,steps),"grid":grid,"rounds":rounds,
             "boundary_arms":[a for a,lr in choose(rows,grid,steps).items() if lr in (min(grid),max(grid))],
             "protocol_sha256":PROTOCOL_HASH,"scalar_addendum_sha256":ADDENDUM_HASH,"implementation_sha256":implementation_hash(),"source_sha":source,
             "split_sha256":data.metadata["split_sha256"],"config_sha256":digest(config_path),"steps":steps})
    if phase=="pilot" and complete:
        try:
            horizon,estimates=pilot_horizon(rows)
            save(out/"config.json",{"steps":horizon,"estimates":estimates,"protocol_sha256":PROTOCOL_HASH,"scalar_addendum_sha256":ADDENDUM_HASH,
                 "implementation_sha256":implementation_hash(),"source_sha":source,"dataset_sha256":data.metadata["dataset_sha256"]})
        except ValueError as exc: save(out/"pilot-stop.json",{"reason":str(exc)})
    save(out/"completion.json",{"complete":complete,"completed_runs":len(rows),"expected_runs":sum(r["expected_runs"] for r in rounds),
         "phase_wall_seconds":time.perf_counter()-began,"max_process_bytes":max((r["peak_process_bytes"] for r in rows),default=memory_bytes()),"rounds":rounds})
    save(out/"manifest.json",{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name!="manifest.json"})
    print(json.dumps({"phase":phase,"complete":complete,"runs":len(rows),"out":str(out)}),flush=True)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","profile")+tuple(LIMITS))
    parser.add_argument("--out");parser.add_argument("--selection");parser.add_argument("--config")
    parser.add_argument("--cache",required=True);parser.add_argument("--source-sha")
    a=parser.parse_args(argv)
    if a.phase=="prepare": print(json.dumps(prepare(a.cache,include_test=False)));return
    if not a.out or not a.source_sha: parser.error("--out and --source-sha required")
    if a.phase=="profile":
        from .profile import run_profile
        run_profile(a.out,a.source_sha);return
    if a.phase!="pilot" and not a.config: parser.error("--config required")
    if a.phase in ("evaluate","repeat") and not a.selection: parser.error("--selection required")
    run(a.phase,a.out,a.selection,a.source_sha,a.cache,a.config)

if __name__=="__main__": main()
