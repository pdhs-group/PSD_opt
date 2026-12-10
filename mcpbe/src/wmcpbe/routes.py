"""Public dry-route entry points; construction always starts from a recipe."""
from .config import RunRecipe


def create_solver(recipe: RunRecipe):
    from .dry.solver import MCPBESolver

    if not isinstance(recipe, RunRecipe):
        raise TypeError("recipe must be a RunRecipe")
    return MCPBESolver(recipe)


def _run(recipe, process_type):
    if recipe.process_type != process_type:
        raise ValueError(f"this entry requires {process_type}, got {recipe.process_type}")
    solver = create_solver(recipe)
    return solver.solve()


def run_agglomeration(recipe: RunRecipe):
    return _run(recipe, "agglomeration")


def run_breakage(recipe: RunRecipe):
    return _run(recipe, "breakage")


def run_mixed(recipe: RunRecipe):
    return _run(recipe, "mix")


def run_granulation(recipe):
    from .granulation.solver import run_granulation as run_wet
    return run_wet(recipe)
