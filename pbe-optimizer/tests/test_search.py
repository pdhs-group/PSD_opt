from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from pbe_optimizer import Case, Problem, Observation, Request, ModelOutput, evaluate
from pbe_optimizer.search import new_run, run_search, replay, warm_candidates
import pbe_optimizer.search as search


def linear(initial, parameters, seeds, requests):
    return ModelOutput({k:parameters["a"] * r.times + initial for k,r in requests.items()}, parameters)


def affine(initial, parameters, seeds, requests):
    return ModelOutput({k:parameters["a"]*r.times + parameters["b"] for k,r in requests.items()}, parameters)


def simple_problem():
    r = Request("scalar","none","m",np.array([1.,2.]),None)
    o = Observation("value",r,np.array([.2,.4]),"MSE",1.)
    return Problem((Case("a",linear,0.,{},(),(o,),1.),), ("a",),"sum",True)


def make_run(path, batch):
    new_run(path,simple_problem(),{"a":("linear",.1,2.)},sampler="TPE",search_seed=42,batch_size=batch)


def records(path):
    with closing(sqlite3.connect(path/"run.sqlite")) as db:
        return db.execute("select number,candidate,score,details from trials order by number").fetchall()


class Recovery(unittest.TestCase):
    def test_cmaes_resume_and_history_only(self):
        from dataclasses import replace
        p = simple_problem()
        p = replace(p, variables=("a","b"), cases=(replace(p.cases[0],model=affine),))
        space = {k:("linear",.1,2.) for k in p.variables}
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"continuous", Path(tmp)/"resumed"
            for path in (a,b):
                new_run(path,p,space,sampler="CMA-ES",search_seed=5)
            run_search(a,18)
            run_search(b,9)
            run_search(b,18)
            self.assertEqual(records(a),records(b))
            history = Path(tmp)/"old.sqlite"
            with closing(sqlite3.connect(history)) as db, db:
                db.execute("create table warm_params(id integer, data_name text, param_json text, score real)")
                db.execute("insert into warm_params values(1,'Q0',?,1)", (json.dumps({"a":.2,"b":.4,"max_reuse":50}),))
            self.assertEqual(warm_candidates(history,limit=1,legacy_data_name="Q0",variables=p.variables),
                             [{"a":.2,"b":.4}])
    def test_checkpoint(self):
        for batch in (1,3):
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as tmp:
                a,b = Path(tmp)/"a",Path(tmp)/"b"
                make_run(a,batch)
                make_run(b,batch)
                with self.assertRaises(FileExistsError):
                    make_run(b,batch)
                run_search(a,15)
                original = search._summary
                calls = 0
                def interrupt(problem, point):
                    nonlocal calls
                    calls += 1
                    if calls == 5:
                        raise KeyboardInterrupt()
                    return original(problem,point)
                with patch.object(search,"_summary",interrupt), self.assertRaises(KeyboardInterrupt):
                    run_search(b,15)
                self.assertEqual(len(records(b)),4)
                run_search(b,15)
                self.assertEqual(records(a),records(b))
                idx,point,score,_ = records(a)[0]
                self.assertEqual(replay(a,idx).loss,score)
                c = Path(tmp)/"hot"
                points = warm_candidates(a/"run.sqlite",limit=2)
                new_run(c,simple_problem(),{"a":("linear",.1,2.)},sampler="TPE",search_seed=24,warm_points=points)
                run_search(c,2)
                self.assertEqual([json.loads(row[1]) for row in records(c)], points)

    def test_spaces(self):
        self.assertEqual(search._distribution(("int",2,4)).high,4)
        self.assertEqual(search._distribution(("choice","x","y")).choices,("x","y"))
        self.assertTrue(search._distribution(("log",1e-7,1e-5)).log)
        with self.assertRaises(ValueError):
            search._distribution(("log",-7,-5))
