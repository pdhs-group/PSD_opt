"""Evaluate one complete candidate. No search engine or solver imports."""
from copy import deepcopy
from math import fsum, isfinite
import numpy as np
from .problem import CaseResult, Evaluation, Problem


def indices(axis, selected):
    axis = np.asarray(axis)
    idx = np.searchsorted(axis, selected)
    if np.any(idx >= len(axis)) or not np.array_equal(axis[idx], selected):
        raise ValueError("requested times must be present on the simulation time axis")
    return idx


def _loss(observed, predicted, metric):
    if observed.shape != predicted.shape or observed.size == 0:
        raise ValueError(f"observation/prediction shape mismatch: {observed.shape}, {predicted.shape}")
    if metric == "MAE":
        return float(np.mean(np.abs(predicted - observed)))
    if metric in ("MSE", "RMSE"):
        mse = np.mean(np.square(predicted - observed))
        return float(mse if metric == "MSE" else np.sqrt(mse))
    if metric == "KL":
        from scipy.stats import entropy
        if predicted.ndim != 2:
            raise ValueError("KL requires distributions with (size, time) axes")
        # Historical directional KL: floor both distributions, normalize columns in entropy.
        return float(entropy(np.maximum(predicted, 1e-19), np.maximum(observed, 1e-19), axis=0).mean())
    raise ValueError(f"unknown metric {metric!r}")


def evaluate(problem: Problem, candidate: dict) -> Evaluation:
    if set(candidate) != set(problem.variables) or len(candidate) != len(problem.variables):
        raise ValueError("candidate keys must match the distinct search variables")
    if not problem.cases or problem.reduction not in ("sum", "mean"):
        raise ValueError("specify cases and a sum or mean reduction")
    results = {}
    for case in problem.cases:
        if case.name in results or not isfinite(case.weight) or case.weight <= 0:
            raise ValueError("case names must be distinct and case weights positive")
        if case.fixed.keys() & candidate.keys():
            raise ValueError(f"{case.name}: fixed and search parameters overlap")
        requests = {obs.name: obs.request for obs in case.observations}
        if not requests or len(requests) != len(case.observations):
            raise ValueError(f"{case.name}: expected distinct named observations")
        if problem.strict_checks:
            for obs in case.observations:
                if not np.all(np.isfinite(obs.values)):
                    raise ValueError(f"{obs.name}: nonfinite observation")
        output = case.model(case.initial, deepcopy(case.fixed | candidate), case.seeds, requests)
        if output.predictions.keys() != requests.keys():
            raise ValueError(f"{case.name}: prediction names differ from requests")
        losses = {}
        for obs in case.observations:
            pred = np.asarray(output.predictions[obs.name], dtype=float)
            if problem.strict_checks and not np.all(np.isfinite(pred)):
                raise ValueError(f"{obs.name}: nonfinite prediction")
            losses[obs.name] = _loss(np.asarray(obs.values, dtype=float), pred, obs.metric)
        value = fsum(o.weight * losses[o.name] for o in case.observations)
        if not isfinite(value):
            raise ValueError(f"{case.name}: nonfinite loss")
        results[case.name] = CaseResult(output.predictions, output.parameters, case.seeds, losses, value)
    total = fsum(c.weight * results[c.name].loss for c in problem.cases)
    if problem.reduction == "mean":
        total /= fsum(c.weight for c in problem.cases)
    if not isfinite(total):
        raise ValueError("nonfinite total loss")
    return Evaluation(total, results)
