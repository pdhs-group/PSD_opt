from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from pbe_optimizer import Case, Problem, Observation, Request, ModelOutput, evaluate
from pbe_optimizer.backends import dpbe, wmcpbe
from pbe_optimizer.data import read_case, read_excel, read_hdf5, read_initial_particles
from pbe_optimizer.search import new_run, run_search, confirm
from reference_cases import baseline, recipe, DP_SETTINGS, DP_TIMES, REFERENCE, SEEDS
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"))
from fit_case import model, sample_files


def constant(initial, parameters, seeds, requests):
    return ModelOutput({key:np.full(r.times.shape, initial + parameters["rate"] + parameters["offset"])
                        for key,r in requests.items()}, parameters)


def scalar_case(name, initial, offset, weight, grid, times):
    r = Request("x50","volume","um",np.array(times),np.array(grid))
    expected = np.full(len(times), initial + offset + 1.)
    obs = (Observation("median1",r,expected+2,"MAE",1.), Observation("median2",r,expected+3,"MAE",1.))
    return Case(name,constant,initial,{"offset":offset},(),obs,weight)


def real_problem(key):
    data = json.loads(REFERENCE.read_text())[key]
    r = Request("Q","volume",data["unit"],np.array(data["times"]),np.array(data["grid"]))
    o = Observation("Q3",r,np.array(data["target"]),"MSE",1.)
    if key == "dpbe":
        initial = dpbe.DiscreteInitial(1, DP_TIMES, None)
        var = "CORR_BETA"
        c = Case(key,dpbe.simulate,initial,{k:v for k,v in DP_SETTINGS.items() if k != var},(),(o,),1.)
    else:
        var = "agglomeration.correction"
        c = Case(key,wmcpbe.simulate,recipe(),{},SEEDS,(o,),1.)
    return Problem((c,), (var,), "sum", True), {var:1e-16},data


class Calibration(unittest.TestCase):
    def test_direct_references(self):
        fresh = baseline()
        for key in ("dpbe","wmcpbe"):
            problem,p,data = real_problem(key)
            np.testing.assert_allclose(fresh[key]["Q"],data["Q"],rtol=2e-12,atol=1e-14)
            if key == "wmcpbe":
                self.assertEqual(fresh[key]["source_sha256"], data["source_sha256"])
            result = evaluate(problem,p)
            np.testing.assert_allclose(result.cases[key].predictions["Q3"],data["Q"],rtol=2e-12,atol=1e-14)
            self.assertAlmostEqual(result.loss,data["mse"],places=13)
            fast = evaluate(replace(problem,strict_checks=False),p)
            self.assertEqual(fast.loss,result.loss)
            np.testing.assert_array_equal(result.cases[key].predictions["Q3"], fast.cases[key].predictions["Q3"])
            case, = problem.cases
            obs, = case.observations
            request = replace(obs.request,times=obs.request.times[1:])
            sub = replace(obs,request=request,values=obs.values[:,1:])
            subresult = evaluate(replace(problem,cases=(replace(case,observations=(sub,)),)),p)
            np.testing.assert_array_equal(subresult.cases[key].predictions["Q3"],result.cases[key].predictions["Q3"][:,1:])

    def test_mc_estimator_median_and_density(self):
        problem,p,data = real_problem("wmcpbe")
        c, = problem.cases
        o, = c.observations
        requests = {k:replace(o.request,quantity=k) for k in ("Q","q","x50")}
        both = wmcpbe.simulate(c.initial,p,c.seeds,requests).predictions
        singles = [wmcpbe.simulate(c.initial,p,(seed,),{"Q":o.request}).predictions["Q"] for seed in c.seeds]
        np.testing.assert_array_equal(both["Q"], np.mean(singles,axis=0))
        self.assertGreater(np.mean([np.mean((v-o.values)**2) for v in singles]), evaluate(problem,p).loss)
        np.testing.assert_allclose(np.cumsum(both["q"][1:]*np.diff(o.request.grid)[:,None],axis=0),both["Q"][1:])
        self.assertTrue(np.all(both["x50"] > 0))
        with self.assertRaises(ValueError):
            wmcpbe.simulate(c.initial,{"sample_num":2},c.seeds,requests)
        repeated = replace(c, observations=(o,replace(o,name="repeat")))
        self.assertAlmostEqual(evaluate(replace(problem,cases=(repeated,)),p).loss,2*data["total"])

    def test_real_case_isolation(self):
        problem, point, _ = real_problem("wmcpbe")
        a, = problem.cases
        obs, = a.observations
        def with_median(name, recipe, grid, times):
            request = replace(obs.request, quantity="x50", grid=grid, times=times)
            term = replace(obs, request=request, values=np.full(len(times), 1.5e-6))
            return replace(a, name=name, initial=recipe, observations=(term,))
        a = with_median("A", a.initial, obs.request.grid, obs.request.times)
        population = a.initial.initial
        b = with_median("B", replace(a.initial, initial=replace(population,
                            component_volumes=population.component_volumes * 1.5)),
                        np.linspace(0., 4e-6, 11), obs.request.times[1:])
        expected = {c.name:evaluate(replace(problem,cases=(c,)), point).cases[c.name] for c in (a,b)}
        for order in ((a,b), (b,a), (a,)):
            actual = evaluate(replace(problem,cases=order), point)
            for name, result in actual.cases.items():
                np.testing.assert_array_equal(result.predictions["Q3"], expected[name].predictions["Q3"])
                self.assertEqual(result.loss,expected[name].loss)

    def test_dpbe_kde_and_explicit_initial(self):
        from dpbe.dpbe_base import DPBESolver
        from sklearn.neighbors import KernelDensity
        p, candidate, _ = real_problem("dpbe")
        c, = p.cases
        d = DPBESolver(dim=1,t_vec=DP_TIMES,load_attr=False,**DP_SETTINGS)
        d.core.full_init(calc_alpha=False)
        numbers = d.N[:,0].copy()
        d.core.solve_PBE(t_vec=DP_TIMES)
        native = d.post.calc_x_uni()
        x = np.linspace(0.,native[-1],12)
        req = Request("Q","volume","um",DP_TIMES,x)
        result = dpbe.simulate(replace(c.initial,numbers=numbers,smoothing=True), DP_SETTINGS, (), {"Q":req})
        expected = []
        for i in range(len(DP_TIMES)):
            w, = d.post.return_distribution(t=i,flag="sum_uni",q_type="q3")
            kde = KernelDensity(kernel="epanechnikov",bandwidth="scott")
            kde.fit(native[1:,None],sample_weight=np.where(w[1:] <= 0,1e-20,w[1:]))
            density = np.exp(kde.score_samples(x[1:,None]))
            density /= d.post.calc_Qx(x[1:],density)[-1]
            density = np.r_[0,density]
            density /= d.post.calc_Qx(x,density).max()
            expected.append(d.post.calc_Qx(x,density))
        np.testing.assert_allclose(result.predictions["Q"],np.column_stack(expected),rtol=2e-12)

    def test_objective_and_order(self):
        a = scalar_case("mixed",1,7,2,[0,1],[0,1])
        b = scalar_case("pure M",2,0,1,[0,2,4],[0,2,3])
        b = replace(b,observations=b.observations[:1])
        c = replace(b,name="pure NM",weight=1.)
        p = Problem((a,b,c),("rate",),"sum",True)
        candidate = {"rate":1.}
        r = evaluate(p,candidate)
        self.assertEqual(r.cases["mixed"].losses,{"median1":2,"median2":3})
        self.assertEqual(r.loss,14)
        self.assertEqual(evaluate(replace(p,reduction="mean"),candidate).loss,3.5)
        for sequence in [(b,a),(a,), (b,)]:
            again = evaluate(replace(p,cases=sequence), candidate)
            for name, actual in again.cases.items():
                np.testing.assert_array_equal(actual.predictions["median1"],r.cases[name].predictions["median1"])
                self.assertEqual(actual.parameters,r.cases[name].parameters)
        with self.assertRaises(ValueError):
            evaluate(replace(p,cases=(replace(a,fixed={"rate":7}),)),candidate)
        changed = replace(a,observations=(replace(a.observations[0],values=np.full(2,np.nan)),))
        for strict in (False, True):
            with self.assertRaises(ValueError):
                evaluate(replace(p,cases=(changed,),strict_checks=strict),candidate)

    def test_params_and_kl(self):
        from pbe_optimizer.objective import _loss
        par = dpbe.aggregation_parameters({"corr_agg":[.05,.1,.2]},2,"main")
        self.assertEqual(par["CORR_BETA"],1)
        np.testing.assert_array_equal(par["alpha_prim"],[.05,.1,.1,.2])
        m = np.array([[.25],[.75]])
        e = np.array([[.5],[.5]])
        self.assertAlmostEqual(_loss(e,m,"KL"),.25*np.log(.5)+.75*np.log(1.5))

    def test_formats_and_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample_files(root)
            case = Case("experiment",model,1.,{},(),(),1.)
            spec = dict(times=np.array([0.,1.]),unit="um",basis="number",quantity="Q",name="size",metric="MSE",weight=1.)
            a = read_case(case,read_excel,root/"example.xlsx",[dict(spec,sheet="Q0")])
            b = read_case(case,read_hdf5,root/"example.h5",[spec])
            outputs = []
            for i,c in enumerate((a,b)):
                p = Problem((c,),("growth",),"sum",True)
                self.assertEqual(evaluate(p,{"growth":1.}).loss,0.)
                new_run(root/str(i),p,{"growth":("linear",.25,2.)},sampler="TPE",search_seed=42)
                outputs.append(run_search(root/str(i),3))
            np.testing.assert_array_equal(a.observations[0].values,b.observations[0].values)
            self.assertEqual(outputs[0],outputs[1])
            import h5py
            with h5py.File(root/"example.h5","r+") as h5:
                h5["0"]["d_agg"] = [1e-6,2e-6]
                h5["0"].attrs["Vc"] = .01
            volumes,vc = read_initial_particles(root/"example.h5",0)
            self.assertEqual(vc,.01)
            np.testing.assert_allclose(volumes,np.pi/6*np.array([1e-18,8e-18]),atol=0)

    def test_finalist_recheck(self):
        p,base,_ = real_problem("wmcpbe")
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)/"fit"
            new_run(run,p,{"agglomeration.correction":("log",1e-17,2e-16)},sampler="TPE",search_seed=42)
            best,_ = run_search(run,3)
            fresh = {"wmcpbe":[81,82,83,84]}
            scores = [confirm(run,label,candidate,fresh) for label,candidate in [("finalist",best),("baseline",base)]]
            self.assertTrue(np.isfinite(scores).all())
            with closing(sqlite3.connect(run/"run.sqlite")) as db:
                self.assertEqual(db.execute("select count(*) from confirmations").fetchone()[0],2)
            with self.assertRaises(ValueError):
                confirm(run,"invalid",best,{"wmcpbe":SEEDS})
