"""Constraints written in Python (subclasses of vegam.constraint.LinearConstraint)."""

import gc
import pathlib
import re
import runpy
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

import vegam
from vegam import algorithm
from vegam import constraint as c

DOF = 4
VLIM = np.array([2.0, 1.5, 2.5, 3.0])
ALIM = np.array([5.0, 4.0, 6.0, 8.0])
JLIM = np.array([40.0, 30.0, 50.0, 60.0])


def make_path(seed=0, n=6):
    rng = np.random.default_rng(seed)
    return vegam.SplineInterpolator(rng.uniform(-1, 1, (n, DOF)), np.linspace(0, 1, n), bc_type="clamped")


class Velocity(c.LinearConstraint):
    """JointVelocity as a bound on x = sd^2."""

    def __init__(self, vlim):
        super().__init__(has_xbound=True)
        self.vlim = np.asarray(vlim, dtype=float)

    def compute_constraint_params(self, path, gridpoints):
        qs = path(gridpoints, 1)
        with np.errstate(divide="ignore"):
            xmax = np.min((self.vlim / np.abs(qs)) ** 2, axis=1)
        return None, None, None, None, None, None, np.column_stack([np.zeros_like(xmax), xmax])

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        return np.abs(qd) / self.vlim


class Acceleration(c.LinearConstraint):
    """JointAcceleration as linear inequalities, with one F for all positions or one per position."""

    def __init__(self, alim, constant_f=True):
        dof = len(alim)
        super().__init__(nb_constraints=2 * dof, nb_variables=dof, constant_f=constant_f)
        self._constant_f = constant_f
        self.alim = np.asarray(alim, dtype=float)
        self.calls = []

    def compute_constraint_params(self, path, gridpoints):
        qs, qss = path(gridpoints, 1), path(gridpoints, 2)
        dof = qs.shape[1]
        F = np.vstack([np.eye(dof), -np.eye(dof)])
        g = np.concatenate([self.alim, self.alim])
        if not self._constant_f:
            F = np.broadcast_to(F, (len(gridpoints),) + F.shape)
            g = np.tile(g, (len(gridpoints), 1))
        return qs, qss, np.zeros_like(qs), F, g, None, None

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        self.calls.append((s.shape, q.shape, qd.shape, qdd.shape, qddd.shape))
        return np.abs(qdd) / self.alim


class Jerk(c.LinearConstraint):
    """JointJerk as a third-order constraint."""

    def __init__(self, jlim):
        super().__init__(order=3)
        self.jlim = np.asarray(jlim, dtype=float)

    def compute_third_order_params(self, s, q, qs, qss, qsss):
        G = np.concatenate([self.jlim, self.jlim])
        return np.hstack([qs, -qs]), np.hstack([3 * qss, -3 * qss]), np.hstack([qsss, -qsss]), None, None, G

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        return np.abs(qddd) / self.jlim


class PathAcceleration(c.LinearConstraint):
    """|sdd| <= limit, a bound on u."""

    def __init__(self, limit):
        super().__init__(has_ubound=True)
        self.limit = limit

    def compute_constraint_params(self, path, gridpoints):
        return None, None, None, None, None, [-self.limit, self.limit], None


def builtin_second_order():
    return [c.JointVelocity(VLIM), c.JointAcceleration(ALIM)]


@pytest.mark.parametrize("constant_f", [True, False])
def test_second_order_matches_the_builtin_constraints(constant_f):
    path = make_path()
    python = [Velocity(VLIM), Acceleration(ALIM, constant_f)]
    for enforcement in (0, None):
        durations = []
        for constraints in (builtin_second_order(), python):
            options = vegam.PlanOptions()
            if enforcement is not None:
                options.enforcement = vegam.LimitEnforcementOptions(max_iterations=enforcement)
            traj = algorithm.TOPPRA(path, constraints, options).compute_trajectory()
            assert traj is not None
            durations.append(traj.duration)
        assert durations[1] == pytest.approx(durations[0], rel=1e-9)
    reference = vegam.plan(path, builtin_second_order(), options=vegam.fast_plan_options(algorithm="toppra"))
    result = vegam.plan(path, python, options=vegam.fast_plan_options(algorithm="toppra"))
    assert result.ok and result.data.limits_satisfied
    assert result.trajectory.duration == pytest.approx(reference.trajectory.duration, rel=1e-9)


def test_third_order_matches_joint_jerk():
    path = make_path(1)
    reference = vegam.plan(path, builtin_second_order() + [c.JointJerk(JLIM)])
    result = vegam.plan(path, builtin_second_order() + [Jerk(JLIM)])
    assert result.ok and result.data.limits_satisfied
    assert result.trajectory.duration == pytest.approx(reference.trajectory.duration, rel=2e-3)
    ref_grid = vegam.plan(
        path, builtin_second_order() + [c.JointJerk(JLIM)], options=vegam.fast_plan_options(intervals=60)
    )
    res_grid = vegam.plan(path, builtin_second_order() + [Jerk(JLIM)], options=vegam.fast_plan_options(intervals=60))
    assert ref_grid.ok and res_grid.ok
    assert res_grid.trajectory.duration == pytest.approx(ref_grid.trajectory.duration, rel=1e-4)
    traj = result.trajectory
    _, _, _, qddd = traj.eval_derivatives(np.linspace(0, traj.duration, 20001))
    assert np.max(np.abs(qddd) / JLIM) <= 1 + 1e-3
    opts = vegam.fast_plan_options()
    opts.intervals = 60
    via_class = algorithm.TOPPRA3(path, builtin_second_order() + [Jerk(JLIM)], opts).compute_trajectory()
    assert via_class is not None
    assert via_class.duration == pytest.approx(res_grid.trajectory.duration, rel=1e-9)


def test_bounds_on_the_path_acceleration():
    path = make_path(2)
    limit = 0.5
    data = algorithm.TOPPRA(path, builtin_second_order() + [PathAcceleration(limit)]).compute_parameterization()
    assert data.status == vegam.ReturnCode.OK
    x = np.maximum(data.path_velocities_squared, 0.0)
    sdd = np.diff(x) / (2.0 * np.diff(data.gridpoints))
    assert np.max(np.abs(sdd)) <= limit * (1 + 1e-6)
    assert np.max(np.abs(sdd)) >= 0.9 * limit


def test_hooks_dataclasses_and_trampoline_overrides():
    class HookVelocity(c.LinearConstraint):
        def __init__(self, vlim):
            super().__init__()
            self.vlim = np.asarray(vlim, dtype=float)

        @property
        def is_position_dependent(self) -> bool:
            return False

        def compute_xbound(self, path, gridpoints):
            qs = path(gridpoints, 1)
            with np.errstate(divide="ignore"):
                xmax = np.min((self.vlim / np.abs(qs)) ** 2, axis=1)
            return np.column_stack([np.zeros_like(xmax), xmax])

        def compute_limit_ratios(self, s, q, qd, qdd, qddd):
            return np.abs(qd) / self.vlim

    class DataclassAccel(c.LinearConstraint):
        has_static_part = True

        def __init__(self, alim):
            super().__init__()
            self.alim = np.asarray(alim, dtype=float)

        @property
        def is_position_dependent(self) -> bool:
            return False

        def compute_constraint_params(self, path, gridpoints):
            qs, qss = path(gridpoints, 1), path(gridpoints, 2)
            dof = qs.shape[1]
            return c.SecondOrderParams(
                a=qs,
                b=qss,
                c=np.zeros_like(qs),
                F=np.vstack([np.eye(dof), -np.eye(dof)]),
                g=np.concatenate([self.alim, self.alim]),
            )

        def compute_limit_ratios(self, s, q, qd, qdd, qddd):
            return np.abs(qdd) / self.alim

    class AutoOrderJerk(c.LinearConstraint):
        def __init__(self, jlim):
            super().__init__()
            self.jlim = np.asarray(jlim, dtype=float)

        @property
        def is_position_dependent(self) -> bool:
            return False

        def compute_third_order_params(self, s, q, qs, qss, qsss):
            return c.ThirdOrderParams(
                Fa=np.hstack([qs, -qs]),
                Fb=np.hstack([3 * qss, -3 * qss]),
                Fc=np.hstack([qsss, -qsss]),
                G=np.concatenate([self.jlim, self.jlim]),
            )

        def compute_limit_ratios(self, s, q, qd, qdd, qddd):
            return np.abs(qddd) / self.jlim

    hv, da, aj = HookVelocity(VLIM), DataclassAccel(ALIM), AutoOrderJerk(JLIM)
    path = make_path(4)
    grid = np.linspace(0, 1, 11)
    assert hv.order == 2 and not hv.is_position_dependent
    assert not hv.has_static_part(path, grid)
    assert da.order == 2 and not da.is_position_dependent and da.has_static_part
    assert aj.order == 3 and not aj.is_position_dependent

    ref = vegam.plan(path, [*builtin_second_order(), c.JointJerk(JLIM)])
    got = vegam.plan(path, [hv, da, aj])
    assert got.trajectory.duration == pytest.approx(ref.trajectory.duration, rel=1e-4)


def test_overrides_can_call_the_base_implementation():
    class Gravity(c.LinearConstraint):
        def has_static_part(self, path, gridpoints):
            return not super().has_static_part(path, gridpoints)

        @property
        def is_position_dependent(self):
            return not super().is_position_dependent

        def compute_xbound(self, path, gridpoints):
            return np.column_stack([np.zeros(len(gridpoints)), np.full(len(gridpoints), 4.0)])

    gravity, path, grid = Gravity(), make_path(4), np.linspace(0, 1, 11)
    assert gravity.has_static_part(path, grid)
    assert not gravity.is_position_dependent  # the base default is True
    assert vegam.plan(path, [gravity]).ok
    # A built-in constraint still reports its own C++ override.
    carried = c.ToolAccelerationNorm(lambda q, qd, qdd: qdd[:3] + np.array([0, 0, 9.81]), 12.0)
    assert carried.has_static_part(path, grid)


@pytest.mark.parametrize(
    "declarations",
    [
        {"nb_constraints": 2, "nb_variables": 1, "constant_f": True},
        {"has_xbound": True},
    ],
)
def test_custom_hooks_infer_components_alongside_explicit_declarations(declarations):
    class AccelerationAndSpeed(c.LinearConstraint):
        def compute_inequalities(self, path, gridpoints):
            return 1.0, 0.0, 0.0, [[1.0], [-1.0]], [2.0, 2.0]

        def compute_xbound(self, path, gridpoints):
            return [0.0, 1.0]

    path = vegam.SplineInterpolator([0.0, 1.0])
    combined = AccelerationAndSpeed(**declarations)
    result = vegam.plan(path, [combined])
    reference = vegam.plan(path, [c.JointAcceleration([2.0]), c.JointVelocity([1.0])])
    assert result.trajectory.duration == pytest.approx(reference.trajectory.duration, rel=1e-9)


def test_limit_ratios_are_computed_in_batches():
    path = make_path(3)
    acc = Acceleration(ALIM)
    result = vegam.plan(path, [c.JointVelocity(VLIM), acc])
    assert result.ok and result.data.limits_satisfied
    assert 0 < len(acc.calls) <= 10
    for s, q, qd, qdd, qddd in acc.calls:
        n = s[0]
        assert n > 100 and s == (n,) and q == qd == qdd == qddd == (n, DOF)
    # The methods of every constraint use them, one sample at a time.
    sample = np.zeros(DOF), np.zeros(DOF), np.ones(DOF), np.zeros(DOF)
    np.testing.assert_allclose(acc.limit_ratios(0.3, *sample), 1 / ALIM)
    assert acc.limit_ratios(0.3, *sample).max() == pytest.approx(np.max(1 / ALIM))


def test_constraints_without_limit_ratios_are_not_checked():
    class Unchecked(Acceleration):
        compute_limit_ratios = None

    class NotCheckable(Acceleration):
        def compute_limit_ratios(self, s, q, qd, qdd, qddd):
            return None

    sample = np.zeros(DOF), np.zeros(DOF), np.ones(DOF), np.zeros(DOF)
    for cls in (Unchecked, NotCheckable):
        acc = cls(ALIM)
        assert acc.limit_ratios(0.0, *sample).max() < 0
        result = vegam.plan(
            make_path(), [c.JointVelocity(VLIM), acc], options=vegam.fast_plan_options(algorithm="toppra")
        )
        assert result.ok


def test_properties_and_validation():
    acc = Acceleration(ALIM, constant_f=False)
    assert isinstance(c.JointVelocity(VLIM), c.LinearConstraint)
    assert (acc.order, acc.is_position_dependent) == (2, True)
    jerk = Jerk(JLIM)
    assert jerk.order == 3
    invalid: list[dict[str, Any]] = [
        {"order": 4, "has_xbound": True},
        {"nb_constraints": 2},
        {"nb_constraints": -1, "nb_variables": 1},
        {"order": 3, "has_ubound": True},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError):
            c.LinearConstraint(**kwargs)
    with pytest.raises(TypeError):
        c.LinearConstraint(2)  # ty: ignore[too-many-positional-arguments]  # keyword arguments only


def returning(**changes):
    """An Acceleration constraint whose results are changed."""

    class Changed(Acceleration):
        def compute_constraint_params(self, path, gridpoints):
            result: dict[str, Any] = dict(
                zip(
                    "a b c F g ubound xbound".split(), super().compute_constraint_params(path, gridpoints), strict=False
                )
            )
            for key, change in changes.items():
                result[key] = change(result[key]) if callable(change) else change
            return tuple(result.values())

    return Changed(ALIM)


@pytest.mark.parametrize(
    "constraint, message",
    [
        (returning(a=lambda a: a[:, :2]), "a has shape"),
        (returning(F=np.zeros((3, 3))), "F has shape"),
        (returning(g="text"), "g is not an array of numbers"),
        (returning(xbound=np.zeros((2,))), "xbound must be None"),
        (returning(b=None), "b is None"),
    ],
)
def test_wrong_results_raise_value_errors(constraint, message, expect_invalid_input):
    expect_invalid_input(algorithm.TOPPRA(make_path(), [constraint]), re.escape(message))
    result = vegam.plan(make_path(), [constraint])
    assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert message in result.data.message


def test_wrong_number_of_results(expect_invalid_input):
    class Short(Acceleration):
        def compute_constraint_params(self, path, gridpoints):
            return super().compute_constraint_params(path, gridpoints)[:6]

    expect_invalid_input(algorithm.TOPPRA(make_path(), [Short(ALIM)]), r"must return \(a, b, c, F, g, ubound, xbound\)")


def test_missing_methods(expect_invalid_input):
    class NoParams(c.LinearConstraint):
        def __init__(self):
            super().__init__(has_xbound=True)

    class NoThirdOrder(c.LinearConstraint):
        def __init__(self):
            super().__init__(order=3)

    result = vegam.plan(make_path(), [NoParams()])
    assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert "must implement compute_constraint_params" in result.data.message
    expect_invalid_input(
        algorithm.TOPPRA3(make_path(), builtin_second_order() + [NoThirdOrder()]),
        "must implement compute_third_order_params",
    )


def test_python_exceptions_become_a_status_and_interrupts_propagate():
    class Failing(Acceleration):
        def compute_constraint_params(self, path, gridpoints):
            raise KeyError("no dynamics model")

    instance = algorithm.TOPPRA(make_path(), [Failing(ALIM)])
    assert instance.compute_trajectory() is None
    assert instance.problem_data.status == vegam.ReturnCode.ERR_UNKNOWN
    assert "no dynamics model" in instance.problem_data.message
    result = vegam.plan(make_path(), [Failing(ALIM)])
    assert result.status == vegam.ReturnCode.ERR_UNKNOWN
    assert "no dynamics model" in result.data.message

    class Interrupted(Acceleration):
        def compute_constraint_params(self, path, gridpoints):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        vegam.plan(make_path(), [Interrupted(ALIM)])
    with pytest.raises(KeyboardInterrupt):
        algorithm.TOPPRA(make_path(), [Interrupted(ALIM)]).compute_trajectory()
    with pytest.raises(KeyboardInterrupt):
        algorithm.TOPPRA(make_path(), [Interrupted(ALIM)]).compute_feasible_sets()


def test_the_algorithms_keep_the_constraints_alive():
    acc = Acceleration(ALIM)
    alive = weakref.ref(acc)
    algo = algorithm.TOPPRA(make_path(), [c.JointVelocity(VLIM), acc])
    algo._constraints = ()
    del acc
    gc.collect()
    assert alive() is not None
    assert algo.compute_trajectory() is not None
    del algo
    gc.collect()
    assert alive() is None


def test_plans_in_threads():
    paths = [make_path(seed) for seed in range(6)]

    def run(path):
        constraints = [Velocity(VLIM), Acceleration(ALIM), Jerk(JLIM)]
        return vegam.plan(path, constraints).trajectory.duration

    serial = [run(path) for path in paths]
    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(run, paths)) == serial


def test_example_runs(capsys):
    example = pathlib.Path(__file__).resolve().parents[2] / "examples" / "custom_constraints.py"
    if not example.is_file():
        pytest.skip("the examples are not in the source distribution")
    runpy.run_path(str(example), run_name="__main__")
    out = capsys.readouterr().out
    ratios = [float(line.split("limit ratio")[1].split()[0]) for line in out.splitlines() if "limit ratio" in line]
    assert len(ratios) == 3 and all(0.9 < r <= 1 + 1e-3 for r in ratios)


@pytest.mark.parametrize("method", ["toppra", "toppra3"])
def test_stretch_rechecks_custom_minimum_speed(method):
    class MinimumSpeed(c.LinearConstraint):
        def compute_xbound(self, path, gridpoints):
            interior = (gridpoints > 0.25) & (gridpoints < 0.75)
            return np.column_stack((0.02 * interior, np.ones_like(gridpoints)))

    path = vegam.SplineInterpolator([0.0, 1.0])
    limits = [MinimumSpeed(), c.JointAcceleration([2])]
    assert vegam.plan(path, limits, options=vegam.fast_plan_options(algorithm=method)).ok
    result = vegam.plan(path, limits, options=vegam.fast_plan_options(algorithm=method, duration=20))
    assert result.status == vegam.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert not result.data.limits_satisfied


def test_unfinished_refinement_checks_custom_jerk_rows():
    class ModelOnlyJerk(Jerk):
        compute_limit_ratios = None

    path = vegam.SplineInterpolator([0.0, 1.0])
    limits = [c.JointVelocity([1]), c.JointAcceleration([2]), ModelOnlyJerk([0.01])]
    result = vegam.plan(path, limits, options=vegam.fast_plan_options(toppra3=vegam.TOPPRA3Options(max_iterations=0)))
    assert not result.ok
    assert not result.data.limits_satisfied


def test_terminal_path_acceleration_applies_to_final_interval():
    class TerminalBound(c.LinearConstraint):
        def compute_ubound(self, path, gridpoints):
            limit = np.where(gridpoints == 1, 0.1, 2.0)
            return np.column_stack((-limit, limit))

    result = vegam.plan(vegam.SplineInterpolator([0.0, 1.0]), [TerminalBound(), c.JointVelocity([1])])
    assert result.ok
    assert abs(result.trajectory(result.trajectory.duration, 2)[0]) <= 0.1 + 1e-9
