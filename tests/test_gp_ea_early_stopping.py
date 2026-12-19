from deap import base

from alpha_factory.gp.ea import _extract_monitor_score, eaMuPlusLambda_NSGA2


class _Fitness:
    def __init__(self) -> None:
        self.values = ()
        self.valid = False


class _Ind:
    def __init__(self, value: int = 0) -> None:
        self.value = value
        self.fitness = _Fitness()

    def __str__(self) -> str:
        return str(self.value)


class _Stats:
    def __init__(self, score_fn) -> None:
        self.score_fn = score_fn
        self.fields = ["max"]

    def compile(self, population) -> dict:
        return {"max": self.score_fn()}


def _run(ngen: int, score_fn, stats=None, **kwargs):
    state = {"gen": 0}

    def evaluate(ind):
        return (ind.value,)

    def select(population, k):
        state["gen"] += 1
        return population[:k]

    toolbox = base.Toolbox()
    toolbox.register("clone", lambda ind: _Ind(ind.value))
    toolbox.register("mate", lambda a, b: (a, b))
    toolbox.register("mutate", lambda ind: (ind,))
    toolbox.register("evaluate", evaluate)
    toolbox.register("select", select)

    if stats is None:
        stats = _Stats(lambda: score_fn(state["gen"]))
    population = [_Ind(i) for i in range(4)]
    return eaMuPlusLambda_NSGA2(
        population,
        toolbox,
        mu=4,
        lambda_=4,
        cxpb=0.0,
        mutpb=0.0,
        ngen=ngen,
        stats=stats,
        verbose=False,
        **kwargs,
    )


def test_extract_monitor_score_handles_scalar_and_tuples() -> None:
    assert _extract_monitor_score({"max": (1.0, 2.0)}, "max", 0) == 1.0
    assert _extract_monitor_score({"max": (1.0, 2.0)}, "max", 1) == 2.0
    assert _extract_monitor_score({"max": 3.5}, "max", 0) == 3.5
    assert _extract_monitor_score({}, "max", 0) is None
    assert _extract_monitor_score({"max": (1.0,)}, "max", 5) is None
    assert _extract_monitor_score({"max": (float("nan"),)}, "max", 0) is None


def test_early_stopping_triggers_after_stagnant_generations() -> None:
    _, logbook = _run(ngen=20, score_fn=lambda _: 1.0, early_stopping_rounds=3)
    # gen1 首次更新 best，之后连续 3 代（gen2~gen4）停滞触发早停
    assert logbook.select("gen") == [0, 1, 2, 3, 4]


def test_early_stopping_runs_full_ngen_when_score_improves() -> None:
    _, logbook = _run(
        ngen=5,
        score_fn=lambda gen: float(gen),
        early_stopping_rounds=2,
        delta=1e-4,
    )
    assert logbook.select("gen") == [0, 1, 2, 3, 4, 5]


def test_early_stopping_disabled_when_rounds_not_positive() -> None:
    _, logbook = _run(ngen=5, score_fn=lambda _: 1.0, early_stopping_rounds=0)
    assert logbook.select("gen") == [0, 1, 2, 3, 4, 5]


def test_early_stopping_monitors_configured_objective_index() -> None:
    # 以恒定停滞的 index 0 监控 → 早停
    _, lb0 = _run(
        ngen=10,
        score_fn=lambda _: 1.0,
        stats=_Stats(lambda: (0.0, 123.0)),
        early_stopping_rounds=2,
        early_stopping_index=0,
    )
    assert lb0.select("gen") == [0, 1, 2, 3]

    # index 0 恒为 0 但 index 1 逐代提升 → 监控 index 1 时跑满
    class _CountingStats:
        fields = ["max"]

        def __init__(self) -> None:
            self.n = 0

        def compile(self, population) -> dict:
            self.n += 1
            return {"max": (0.0, float(self.n))}

    _, lb1 = _run(
        ngen=4,
        score_fn=lambda _: 1.0,
        stats=_CountingStats(),
        early_stopping_rounds=2,
        early_stopping_index=1,
    )
    assert lb1.select("gen") == [0, 1, 2, 3, 4]


def test_no_early_stopping_when_metric_missing() -> None:
    def stats_fn(gen):
        return {"avg": (float(gen),)}

    class _AvgStats:
        fields = ["avg"]

        def compile(self, population) -> dict:
            return {"avg": (0.0,)}

    _, logbook = _run(
        ngen=4,
        score_fn=lambda _: 1.0,
        stats=_AvgStats(),
        early_stopping_rounds=1,
    )
    assert logbook.select("gen") == [0, 1, 2, 3, 4]
