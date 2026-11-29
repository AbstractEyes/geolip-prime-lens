"""Preregistered toy runner. No data downloads, GPU, or secret access."""
import os
# Set before NumPy import; explicit task-scoped resource limits.
for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import gzip
import hashlib
import importlib.metadata as metadata
import io
import json
from pathlib import Path
import platform
import time
import numpy as np
from .metric import make_clock, modulation, metric_direction
from .problems import make_problem, bounded_curvature

ARMS = ("adam","gd","lens","prime","nonprime","scrambled","monotone","scalar","prime_identity")
TASKS = ("quadratic","nonlinear")
MAX_STEPS = 800
ALPHA = .2
PROTOCOL_HASH = "b20d6839e5d79c308651787e5aab4a366c893b4e7cd642b5914133c42eece3d7"
ADDENDUM_HASH = "3b3cc0db8f6596bd522e28a0777b8bf7cd56469a4f8bc69df4b677c289110f5a"

def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [clean(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value

def json_write(path, value):
    Path(path).write_text(json.dumps(clean(value),indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def implementation_hash():
    root = Path(__file__).parent
    return hashlib.sha256(b"".join((root/name).read_bytes().replace(b"\r\n",b"\n") for name in ("benchmark.py","metric.py","problems.py"))).hexdigest()

def validate_selection(selection, source_sha):
    path = Path(selection)
    selected = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads((path.parent/"manifest.json").read_text(encoding="utf-8"))
    completion_path = path.parent/"completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if manifest.get(path.name) != hash_file(path) or manifest.get("completion.json") != hash_file(completion_path):
        raise ValueError("Selection or tuning completion changed after manifest lock")
    if not completion["complete"] or completion["completed_runs"] != 324:
        raise ValueError("Selection requires all 324 preregistered tuning runs")
    for key,expected in (("protocol_sha256",PROTOCOL_HASH),("addendum_sha256",ADDENDUM_HASH),
                         ("implementation_sha256",implementation_hash()),("source_sha",source_sha)):
        if selected.get(key) != expected:
            raise ValueError("Selection does not match frozen "+key)
    for task in TASKS:
        for arm in ARMS:
            if selected["settings"][task][arm] not in rates(task,arm):
                raise ValueError("Selection contains an unregistered learning rate")
    return selected

def rates(task,arm):
    if arm == "adam":
        return [.003,.01,.03,.1,.3,1.]
    if task == "quadratic" and arm in ("gd","prime_identity"):
        return [1e-6,3e-6,1e-5,3e-5,1e-4,1.5e-4]
    return [.01,.03,.1,.3,.6,1.]

def run_one(task, seed, arm, lr, max_steps=MAX_STEPS):
    """Return a full summary and update/time curve; exceptions become failed rows."""
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    problem = make_problem(task,seed)
    curve = []
    start = time.perf_counter()
    x = problem.x0.copy()
    m,v = np.zeros_like(x),np.zeros_like(x)
    B = np.eye(len(x))
    uses_modulation = arm in ("prime","nonprime","scrambled","monotone","scalar","prime_identity")
    clock = None
    stats = {"objective_evaluations":0,"gradient_evaluations":0,
             "jacobian_evaluations":0,"curvature_refreshes":0,"metric_solves":0,
             "fallbacks":0,"zero_pullbacks":0,"pullback_floor_hits":0,"norm_floor_hits":0}
    components = {"loss_gradient_seconds":0.,"consumer_seconds":0.,
                  "curvature_seconds":0.,"pullback_modulation_seconds":0.,
                  "metric_solve_seconds":0.}
    history = []
    first_loss = None
    status, reason, step = "budget_exhausted", "", 0
    last_loss, last_error = float("nan"), problem.error(x)
    last_finite_theta = x.copy()
    last_finite_step = 0
    max_spectral, max_frob, max_trace = 0.,0.,0.
    min_raw_norm = float("inf")
    curv_diag = {}
    try:
        clock = make_clock(len(problem.A),seed+100000) if uses_modulation else None
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            for step in range(max_steps+1):
                mark = time.perf_counter()
                loss,g = problem.loss_grad(x)
                components["loss_gradient_seconds"] += time.perf_counter()-mark
                stats["objective_evaluations"] += 1
                stats["gradient_evaluations"] += 1
                # The nonlinear loss/gradient obtains its Jacobian once.
                stats["jacobian_evaluations"] += int(task == "nonlinear")
                if first_loss is None:
                    first_loss = max(loss,1e-300)
                error = problem.error(x)
                if not np.isfinite(loss) or not np.isfinite(g).all() or not np.isfinite(error):
                    raise FloatingPointError("nonfinite loss, gradient or parameter error")
                last_loss,last_error = loss,error
                last_finite_theta,last_finite_step = x.copy(),step
                curve.append({"step":step,"seconds":time.perf_counter()-start,
                              "loss":loss,"relative_loss":loss/first_loss,
                              "parameter_error":error})
                if loss/first_loss <= 1e-6 and error <= 1e-3:
                    status = "converged"
                    break
                if step == max_steps:
                    break
                if arm == "adam":
                    mark = time.perf_counter()
                    m = .9*m+.1*g
                    v = .999*v+.001*g*g
                    direction = (m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
                    components["metric_solve_seconds"] += time.perf_counter()-mark
                elif arm == "gd":
                    direction = g
                else:
                    if arm != "prime_identity" and step % 5 == 0:
                        mark = time.perf_counter()
                        raw = problem.raw_curvature(x)
                        stats["jacobian_evaluations"] += int(task == "nonlinear")
                        B,curv_diag = bounded_curvature(raw)
                        components["curvature_seconds"] += time.perf_counter()-mark
                        stats["curvature_refreshes"] += 1
                    S = np.zeros_like(B)
                    if uses_modulation:
                        mark = time.perf_counter()
                        z,J = problem.consumer(x)
                        components["consumer_seconds"] += time.perf_counter()-mark
                        stats["jacobian_evaluations"] += 1
                        mark = time.perf_counter()
                        mode = "prime" if arm in ("scalar","prime_identity") else arm
                        S,sd = modulation(z,J,step,clock,mode=mode)
                        components["pullback_modulation_seconds"] += time.perf_counter()-mark
                        # Retain complete diagnostics for all calls, including floor events.
                        history.append({"step":step,**clean(sd)})
                        stats["zero_pullbacks"] += sd["zero_pullbacks"]
                        stats["pullback_floor_hits"] += sd["pullback_floor_hits"]
                        stats["norm_floor_hits"] += sd["modulation_floor_hits"]
                        min_raw_norm = min(min_raw_norm,sd["raw_frobenius_norm"])
                        max_spectral=max(max_spectral,float(np.linalg.norm(S,2)))
                        max_frob=max(max_frob,float(np.linalg.norm(S)))
                        max_trace=max(max_trace,abs(float(np.trace(S))))
                    mark = time.perf_counter()
                    result = metric_direction(g,B,S,alpha=ALPHA if uses_modulation else 0.,scalar=arm=="scalar")
                    direction = result.direction
                    if uses_modulation:
                        history[-1]["metric"] = clean(result.diagnostics)
                    components["metric_solve_seconds"] += time.perf_counter()-mark
                    stats["metric_solves"] += 1
                if not np.isfinite(direction).all():
                    raise FloatingPointError("nonfinite update direction")
                if float(g@g)>0 and (arm != "adam") and float(g@direction)<=0:
                    raise FloatingPointError("non-descent direction for nonzero gradient")
                x = x-lr*direction
                if not np.isfinite(x).all():
                    raise FloatingPointError("nonfinite parameter update")
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        status,reason = "failed",type(exc).__name__+": "+str(exc)
    elapsed = time.perf_counter()-start
    result = {
        "task":task,"seed":seed,"arm":arm,"lr":lr,"status":status,"reason":reason,
        "updates":step,"total_seconds":elapsed,"final_loss":last_loss,
        "relative_loss":last_loss/first_loss if first_loss else None,
        "parameter_error":last_error,"final_theta":x.tolist(),
        "metrics_at_last_finite_iterate":status=="failed",
        "last_finite_theta":last_finite_theta.tolist(),"last_finite_step":last_finite_step,
        "components":components,"counts":stats,"last_curvature":curv_diag,
        "min_raw_modulation_norm":min_raw_norm if uses_modulation else None,
        "max_S_spectral":max_spectral,"max_S_frobenius":max_frob,"max_abs_trace_S":max_trace,
        "clock":clean(clock),"modulation_diagnostics":history,
        "data_sha256":problem.metadata()["data_sha256"],
    }
    return clean(result),curve

def score(rows):
    failures = sum(r["status"]!="converged" for r in rows)
    steps = np.median([r["updates"] if r["status"]=="converged" else MAX_STEPS+1 for r in rows])
    errors = np.median([r["parameter_error"] if r["parameter_error"] is not None else 1e300 for r in rows])
    return failures,float(steps),float(errors)

def run_phase(phase,out,selection=None,source_sha="unversioned"):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter()
    np.linalg.eigh(np.eye(6))  # shared library warmup, outside individual arm timings
    selected = validate_selection(selection,source_sha) if selection else None
    if phase != "tune" and selected is None:
        raise ValueError("evaluate/repeat requires locked --selection")
    seeds = [101,102,103] if phase=="tune" else ([201,202,203,204,205] if phase=="evaluate" else [201])
    repeats = [0] if phase!="repeat" else [1,2]
    jobs = []
    for repeat in repeats:
        for task in TASKS:
            for seed in seeds:
                for arm in ARMS:
                    lrs = rates(task,arm) if phase=="tune" else [selected["settings"][task][arm]]
                    jobs.extend((task,seed,arm,lr,repeat) for lr in lrs)
    np.random.default_rng({"tune":901,"evaluate":902,"repeat":903}[phase]).shuffle(jobs)
    env = {
        "phase":phase,"protocol_sha256":PROTOCOL_HASH,
        "addendum_sha256":ADDENDUM_HASH,"implementation_sha256":implementation_hash(),
        "protocol_addendum":"2026-11-29-v1-pre-evaluation-clarification.md",
        "source_sha":source_sha,"python":platform.python_version(),"platform":platform.platform(),
        "machine":platform.machine(),"processor":platform.processor(),"numpy":np.__version__,
        "distribution_version":metadata.version("geolip-prime-lens"),
        "seeds":seeds,"repeats":repeats,"max_steps":MAX_STEPS,"alpha":ALPHA,
        "thread_limits":{k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")},
        "selection_sha256":hash_file(selection) if selection else None,
        "seed_policy":"explicit preregistered integers; intentional deviation from historical name-derived seeds",
        "timer_definition":"full in-memory optimizer loop; shared data creation and disk serialization only in phase wall time",
    }
    json_write(out/"environment.json",env)
    json_write(out/"problems.json",{f"{t}-{s}":make_problem(t,s).metadata() for t in TASKS for s in seeds})
    rows=[]
    with (out/"runs.jsonl").open("w",encoding="utf-8") as runfile, gzip.open(out/"curves.csv.gz","wt",encoding="utf-8",newline="") as curvefile:
        writer = csv.DictWriter(curvefile,fieldnames=["run_id","task","seed","arm","lr","repeat","step","seconds","loss","relative_loss","parameter_error"])
        writer.writeheader()
        for number,(task,seed,arm,lr,repeat) in enumerate(jobs):
            if time.perf_counter()-began>600:
                json_write(out/"budget_stop.json",{"remaining_jobs":jobs[number:],"completed":number})
                break
            row,curve=run_one(task,seed,arm,lr)
            run_id=f"{phase}-{number:04d}-{task}-{arm}-s{seed}-r{repeat}"
            row.update(run_id=run_id,repeat=repeat)
            rows.append(row)
            runfile.write(json.dumps(row,allow_nan=False)+"\n")
            runfile.flush()
            for point in curve:
                writer.writerow({"run_id":run_id,"task":task,"seed":seed,"arm":arm,"lr":lr,"repeat":repeat,**point})
            if (number+1)%30==0:
                print(f"{phase}: {number+1}/{len(jobs)} runs complete",flush=True)
    compact=[{k:v for k,v in r.items() if k not in ("clock","modulation_diagnostics")} for r in rows]
    json_write(out/"summary.json",compact)
    if phase=="tune" and len(rows)==len(jobs):
        settings={task:{} for task in TASKS}
        scores={}
        for task in TASKS:
            for arm in ARMS:
                options=[(score([r for r in rows if r["task"]==task and r["arm"]==arm and r["lr"]==lr]),lr) for lr in rates(task,arm)]
                best=sorted(options)[0]
                settings[task][arm]=best[1]
                scores[f"{task}/{arm}"]=options
        json_write(out/"selected.json",{"settings":settings,"scores":scores,"protocol_sha256":PROTOCOL_HASH,"addendum_sha256":ADDENDUM_HASH,"implementation_sha256":implementation_hash(),"source_sha":source_sha})
    json_write(out/"completion.json",{"completed_runs":len(rows),"expected_runs":len(jobs),"complete":len(rows)==len(jobs),"phase_wall_seconds":time.perf_counter()-began})
    json_write(out/"manifest.json",{p.name:hash_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="manifest.json"})
    print(json.dumps({"phase":phase,"completed":len(rows),"expected":len(jobs),"out":str(out)},sort_keys=True),flush=True)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("tune","evaluate","repeat"))
    parser.add_argument("--out",required=True)
    parser.add_argument("--selection")
    parser.add_argument("--source-sha",default="unversioned")
    args=parser.parse_args(argv)
    if args.phase!="tune" and not args.selection:
        parser.error("--selection is required for held evaluation and repeat")
    run_phase(args.phase,args.out,args.selection,args.source_sha)

if __name__=="__main__":
    main()