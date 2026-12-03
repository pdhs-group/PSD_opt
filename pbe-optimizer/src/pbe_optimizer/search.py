"""Optuna search with transactional ask/tell checkpoints and optional Ray workers.

Run directories contain trusted Python snapshots and must stay in the same
software environment. The database commits each score with the sampler and
pending batch. Uncommitted evaluations may be recomputed after interruption.
"""
from __future__ import annotations
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import cloudpickle
from filelock import FileLock
import numpy as np
import optuna
from .objective import evaluate


def _json(value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f"cannot record {type(x).__name__}")
    return json.dumps(value, default=convert, allow_nan=False, sort_keys=True)


def _distribution(spec):
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    kind, *args = spec
    if kind == "choice":
        return CategoricalDistribution(args)
    low, high = args
    if kind == "int":
        if type(low) is not int or type(high) is not int:
            raise ValueError("integer endpoints required")
        return IntDistribution(low, high)
    if kind not in ("linear", "log"):
        raise ValueError(f"unknown search scale {kind}")
    return FloatDistribution(low, high, log=kind == "log")


def _connect(run):
    path = Path(run) / "run.sqlite"
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(path)


def new_run(run, problem, space, *, sampler, search_seed, batch_size=1, warm_points=()):
    """Create a new directory. Bounds are physical values, inclusive for integers."""
    if len(set(problem.variables)) != len(problem.variables) or set(space) != set(problem.variables):
        raise ValueError("search space must match problem variables")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    distributions = {k:_distribution(v) for k,v in space.items()}
    algorithms = {"TPE":optuna.samplers.TPESampler, "CMA-ES":optuna.samplers.CmaEsSampler,
                  "GP":optuna.samplers.GPSampler, "NSGA-III":optuna.samplers.NSGAIIISampler,
                  "QMC":optuna.samplers.QMCSampler}
    options = {"scramble":True} if sampler == "QMC" else {}
    study = optuna.create_study(direction="minimize", sampler=algorithms[sampler](seed=search_seed, **options))
    for point in warm_points:
        if point.keys() != distributions.keys():
            raise ValueError("warm candidate keys differ")
        for key, dist in distributions.items():
            if not dist._contains(dist.to_internal_repr(point[key])):
                raise ValueError(f"warm candidate outside {key} distribution")
        study.enqueue_trial(dict(point))
    manifest = dict(space=space, sampler=sampler, search_seed=search_seed, batch_size=batch_size,
                    reduction=problem.reduction, strict_checks=problem.strict_checks,
                    cases=[dict(name=c.name, seeds=c.seeds, weight=c.weight, fixed=c.fixed,
                                observations=[dict(name=o.name, quantity=o.request.quantity,
                                                   basis=o.request.basis, unit=o.request.unit,
                                                   times=o.request.times, metric=o.metric, weight=o.weight)
                                              for o in c.observations]) for c in problem.cases],
                    optuna=optuna.__version__, python=list(sys.version_info[:3]))
    specification = cloudpickle.dumps(problem)
    digest = hashlib.sha256(specification).hexdigest() if problem.strict_checks else None
    checkpoint = cloudpickle.dumps((study, {}))
    path = Path(run)
    path.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(path / "run.sqlite")) as db, db:
        db.execute("create table config (manifest text, problem blob, digest text)")
        db.execute("insert into config values (?,?,?)", (_json(manifest), specification, digest))
        db.execute("create table state (id integer primary key, checkpoint blob)")
        db.execute("insert into state values (1,?)", (checkpoint,))
        db.execute("create table trials (number integer primary key, candidate text, score real, details text)")
        db.execute("create table confirmations (label text primary key, candidate text, score real, details text)")


def _config(db):
    raw, problem, digest = db.execute("select manifest,problem,digest from config").fetchone()
    config = json.loads(raw)
    if config["optuna"] != optuna.__version__ or config["python"] != list(sys.version_info[:3]):
        raise ValueError("run checkpoint requires its original Python and Optuna versions")
    if digest is not None and hashlib.sha256(problem).hexdigest() != digest:
        raise ValueError("problem snapshot failed integrity check")
    return config, cloudpickle.loads(problem)


def _summary(problem, candidate):
    result = evaluate(problem, candidate)
    details = {k:dict(parameters=v.parameters, seeds=v.seeds, losses=v.losses, loss=v.loss)
               for k,v in result.cases.items()}
    return result.loss, _json(details)


def run_search(run, total, *, use_ray=False):
    """Reach total completed trials. Resume exactly from this run's saved problem."""
    if type(total) is not int or total < 1:
        raise ValueError("total must be a positive integer")
    with FileLock(str(Path(run)/"driver.lock"), timeout=0), closing(_connect(run)) as db:
        config, problem = _config(db)
        study, pending = cloudpickle.loads(db.execute("select checkpoint from state where id=1").fetchone()[0])
        distributions = {k:_distribution(v) for k,v in config["space"].items()}
        n, = db.execute("select count(*) from trials").fetchone()
        if total < n + len(pending):
            raise ValueError("total is below completed and already issued trials")
        if use_ray:
            import ray
            if not ray.is_initialized():
                raise RuntimeError("initialize Ray in the entry script before running a parallel search")
            worker = ray.remote(num_cpus=1)(_summary)
            reference = ray.put(problem)
        def save():
            db.execute("update state set checkpoint=? where id=1", (cloudpickle.dumps((study,pending)),))
        def finish(number, score, details):
            candidate = pending.pop(number)
            study.tell(number, score)
            with db:
                db.execute("insert into trials values (?,?,?,?)", (number,_json(candidate),score,details))
                save()
        while n < total:
            if not pending:
                for _ in range(min(config["batch_size"], total-n)):
                    trial = study.ask(fixed_distributions=distributions)
                    pending[trial.number] = trial.params
                with db:
                    save()
            if use_ray:
                tasks = {worker.remote(reference, point):i for i,point in pending.items()}
                try:
                    while tasks:
                        ready, _ = ray.wait(list(tasks), num_returns=1)
                        ref, = ready
                        finish(tasks.pop(ref), *ray.get(ref))
                        n += 1
                finally:
                    for ref in tasks:
                        ray.cancel(ref)
            else:
                for number, point in list(pending.items()):
                    finish(number, *_summary(problem,point))
                    n += 1
        return study.best_trial.params, study.best_value


def replay(run, trial_number):
    with closing(_connect(run)) as db:
        _, problem = _config(db)
        row = db.execute("select candidate from trials where number=?", (trial_number,)).fetchone()
        if row is None:
            raise KeyError(trial_number)
        return evaluate(problem, json.loads(row[0]))


def confirm(run, label, candidate, seeds_by_case):
    """Score a finalist or baseline with explicitly chosen independent repeat seeds."""
    with closing(_connect(run)) as db, db:
        _, problem = _config(db)
        if seeds_by_case.keys() != {c.name for c in problem.cases}:
            raise ValueError("confirmation needs seeds for every case")
        cases = []
        for case in problem.cases:
            seeds = tuple(seeds_by_case[case.name])
            if bool(case.seeds) != bool(seeds) or set(seeds) & set(case.seeds):
                raise ValueError("confirmation requires fresh seeds for stochastic cases")
            cases.append(replace(case, seeds=seeds))
        score, details = _summary(replace(problem, cases=tuple(cases)), candidate)
        db.execute("insert into confirmations values (?,?,?,?)", (label,_json(candidate),score,details))
        return score


def warm_candidates(database, *, limit, legacy_data_name=None, variables=None):
    """Re-evaluate selected historical points. No sampler state is imported."""
    if type(limit) is not int or limit < 1:
        raise ValueError("positive limit required")
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        if legacy_data_name is None:
            rows = db.execute("select candidate from trials order by score,number limit ?", (limit,))
        else:
            rows = db.execute("select param_json from warm_params where data_name=? order by score,id limit ?",
                              (legacy_data_name,limit))
        points = [json.loads(row[0]) for row in rows]
        if variables is not None:
            return [{key:point[key] for key in variables} for point in points]
        return points
