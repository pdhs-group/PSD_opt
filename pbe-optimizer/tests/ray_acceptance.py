"""Two real Ray workers plus recovery of a partially committed parallel batch."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import ray
import pbe_optimizer.search as search
from test_search import make_run, records
import json
from test_calibration import real_problem


if __name__ == "__main__":
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False,
             runtime_env={"env_vars":{"PYTHONPATH": str(Path(__file__).resolve().parent)}})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/"parallel"
            make_run(run,2)
            original = ray.get
            count = 0
            def interrupted(ref, *args, **kwargs):
                global count
                value = original(ref, *args, **kwargs)
                count += 1
                if count == 2:
                    raise KeyboardInterrupt()
                return value
            try:
                with patch.object(ray,"get",interrupted):
                    search.run_search(run,6,use_ray=True)
            except KeyboardInterrupt:
                pass
            assert len(records(run)) == 1
            search.run_search(run,6,use_ray=True)
            rows = records(run)
            assert [r[0] for r in rows] == list(range(6))
            for number, _, score, details in rows:
                local = search.replay(run,number)
                assert local.loss == score and local.cases["a"].losses == json.loads(details)["a"]["losses"]
            print("Six distinct trials, local/remote losses match, pending batch recovered.")
            problem, point, _ = real_problem("wmcpbe")
            mc = Path(tmp)/"mc"
            search.new_run(mc, problem, {"agglomeration.correction":("log", 1e-17, 2e-16)},
                           sampler="TPE", search_seed=7, warm_points=[point])
            _, remote_score = search.run_search(mc, 1, use_ray=True)
            assert remote_score == search.replay(mc, 0).loss
            print("Refactored WMCPBE recipe and explicit repeat seeds replay identically.")
    finally:
        ray.shutdown()
