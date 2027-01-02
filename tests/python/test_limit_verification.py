"""Check limits against the returned trajectory, including model-only constraints."""

from typing import Any

import numpy as np
import pytest

import vegam
from vegam import constraint as c


def line():
    return vegam.SplineInterpolator([0.0, 1.0])


def limits():
    return [c.JointVelocity([1.0]), c.JointAcceleration([2.0])]


class TerminalAcceleration(c.LinearConstraint):
    def __init__(self, lower, upper):
        super().__init__()
        self.end = lower, upper

    def compute_ubound(self, path, gridpoints):
        bounds = np.tile([-2.0, 2.0], (len(gridpoints), 1))
        bounds[-1] = self.end
        return bounds


def test_feasible_quintic_terminal_bound():
    # A TOPPRA quintic has zero acceleration at rest. The unrestricted result
    # already satisfies this additional terminal bound.
    kwargs: dict[str, Any] = dict(intervals=4, output="QuinticSpline")
    reference = vegam.plan(line(), limits(), options=vegam.fast_plan_options(**kwargs))
    assert reference.ok
    t = reference.trajectory
    assert abs(t.eval_path_position(t.duration)[2]) < 1e-9
    r = vegam.plan(line(), [*limits(), TerminalAcceleration(-0.1, 0.1)], options=vegam.fast_plan_options(**kwargs))
    assert r.ok, (r.data.message, r.data.max_limit_ratio)


def test_quintic_cannot_accept_required_negative_terminal_acceleration():
    r = vegam.plan(
        line(),
        [*limits(), TerminalAcceleration(-2.0, -0.2)],
        options=vegam.fast_plan_options(intervals=4, output="QuinticSpline"),
    )
    assert r.status == vegam.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert not r.data.limits_satisfied


def test_toppra3_const_accel_checks_the_selected_output():
    # ConstAccel warns that acceleration jumps are omitted from jerk checks.
    # The bound under test is on the terminal acceleration itself.
    with pytest.warns(RuntimeWarning, match="ConstAccel output"):
        r = vegam.plan(
            line(),
            [*limits(), TerminalAcceleration(-0.1, 0.1), c.JointJerk([10.0])],
            options=vegam.fast_plan_options(intervals=4, output="ConstAccel"),
        )
    if r.ok:
        t = r.trajectory
        assert abs(t.eval_path_position(t.duration)[2]) <= 0.10001
    else:
        assert r.status == vegam.ReturnCode.ERR_LIMITS_NOT_SATISFIED
        assert not r.data.limits_satisfied


@pytest.mark.parametrize("option", ["duration", "cycle_time"])
def test_time_stretch_checks_both_ends_of_each_interpolated_row(option):
    class Brake(c.LinearConstraint):
        def compute_inequalities(self, path, gridpoints):
            n = len(gridpoints)
            g = np.where(gridpoints == 0.75, -0.4, 2.0)
            return np.ones(n), np.zeros(n), np.zeros(n), np.ones((n, 1, 1)), g[:, None]

    constraints = [*limits(), Brake()]
    assert vegam.plan(line(), constraints, options=vegam.fast_plan_options(intervals=4)).ok
    # The outgoing acceleration still satisfies the row after stretching,
    # but the incoming acceleration no longer supplies the required braking.
    stretch: dict[str, Any] = {option: 2.4}
    r = vegam.plan(line(), constraints, options=vegam.fast_plan_options(intervals=4, **stretch))
    assert r.status == vegam.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert not r.data.limits_satisfied
    assert r.data.max_limit_ratio is not None
    assert r.data.max_limit_ratio > 2


def test_finite_third_order_knot_between_unbounded_rows():
    class ZoneJerk(c.LinearConstraint):
        def compute_third_order_params(self, s, q, qs, qss, qsss):
            cap = np.where((s >= 0.4) & (s <= 0.6), 0.001, np.inf)
            fa = np.hstack([qs, -qs])
            zeros = np.zeros_like(fa)
            return fa, zeros, zeros, None, None, np.column_stack([cap, cap])

    r = vegam.plan(line(), [*limits(), ZoneJerk()], options=vegam.fast_plan_options(intervals=4))
    assert r.ok, r.data.message
    t = r.trajectory
    mid = t.time_at_path_position(0.5)
    for sample in [np.nextafter(mid, 0.0), mid]:
        assert abs(t(sample, 3)[0]) <= 0.0010001


def test_explicit_sample_checks_a_known_slow_zone():
    trajectory = vegam.plan(line(), limits(), options=vegam.fast_plan_options(intervals=4)).trajectory
    speed = c.JointVelocity([1.0], scale=lambda s: 0.05 if 0.501 < s < 0.502 else 1.0)
    t = trajectory.time_at_path_position(0.5015)
    assert speed.limit_ratios(trajectory, [t]).max() == pytest.approx(20.0)


@pytest.mark.parametrize("output, order", [("ConstAccel", 2), ("QuinticSpline", 3)])
def test_exact_terminal_time_keeps_the_last_interval_derivative(output, order):
    p = vegam.SplineInterpolator([0.0, 0.35])
    r = vegam.plan(p, limits(), options=vegam.fast_plan_options(intervals=20, output=output))
    assert r.ok
    t = r.trajectory
    assert t.eval_path_position(t.duration)[0] == t.gridpoints[-1]
    previous = np.nextafter(t.duration, 0.0)
    assert abs(t(t.duration, order)[0]) > 1
    assert t(t.duration, order)[0] == pytest.approx(t(previous, order)[0], abs=1e-9)
    assert t(np.nextafter(t.duration, np.inf), order)[0] == pytest.approx(t(t.duration, order)[0], abs=1e-9)
    assert t(t.duration + 1e-8 * max(t.duration, 1.0), order)[0] == 0


@pytest.mark.parametrize("method", ["scale", "callable"])
def test_zero_jerk_rejected_even_without_verification(method):
    if method == "scale":
        jerk = c.JointJerk([0.0], scale=lambda s: 1.0)
    else:
        jerk = c.JointJerk(lambda s: [0.0], dof=1)
    r = vegam.plan(
        line(),
        [*limits(), jerk],
        options=vegam.fast_plan_options(intervals=10, enforcement=vegam.LimitEnforcementOptions(enabled=False)),
    )
    assert r.status == vegam.ReturnCode.ERR_FAIL_JERK_REFINEMENT


@pytest.mark.parametrize("algorithm", [vegam.algorithm.TOPPRA, vegam.algorithm.TOPPRA3])
def test_reuse_path_varying_limits(algorithm):
    speed = c.JointVelocity([1.0], scale=lambda s: 0.3 + 2 * (s - 0.5) ** 2)
    solver = algorithm(line(), [speed, c.JointAcceleration([2.0])], vegam.PlanOptions(intervals=40))
    first = solver.compute_trajectory()
    repeated = solver.compute_trajectory()
    assert repeated.duration == pytest.approx(first.duration)
    assert speed.max_limit_ratio(repeated) <= 1.0002


@pytest.mark.parametrize("algorithm", [vegam.algorithm.TOPPRA, vegam.algorithm.TOPPRA3])
def test_solver_constraint_membership_is_fixed(algorithm):
    original = limits()
    speed = original[0]
    solver = algorithm(line(), original, vegam.PlanOptions(intervals=4))
    original[0] = c.JointVelocity([0.02])
    assert isinstance(solver.constraints, tuple)
    assert solver.constraints[0] is speed
    with pytest.raises(TypeError):
        solver.constraints[0] = original[0]
    with pytest.raises(AttributeError):
        solver.constraints = ()
    t = solver.compute_trajectory()
    assert speed.max_limit_ratio(t) <= 1.0001
    assert original[0].max_limit_ratio(t) > 1


class CheckedSpeed(c.LinearConstraint):
    def __init__(self, ratios):
        super().__init__()
        self.ratios = ratios

    def compute_xbound(self, path, gridpoints):
        return [0.0, 1.0]

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        return self.ratios(s)


@pytest.mark.parametrize(
    "ratios",
    [
        pytest.param(lambda s: np.where(s < 0.125, -0.4, 9.0), id="negative-first"),
        pytest.param(lambda s: np.where(np.abs(s - 0.5) < 0.1, -1.0, 0.5), id="negative-middle"),
        pytest.param(lambda s: np.where(s > 0.875, -1.0, 0.5), id="negative-last"),
        pytest.param(lambda s: np.column_stack((s, -np.ones_like(s))), id="negative-component"),
        pytest.param(lambda s: -np.ones_like(s), id="native-sentinel"),
        pytest.param(lambda s: np.full_like(s, np.nan), id="nan"),
        pytest.param(lambda s: np.empty((len(s), 0)), id="no-quantities"),
        pytest.param(lambda s: np.empty(0), id="no-samples"),
        pytest.param(lambda s: np.ones(1), id="missing-rows"),
    ],
)
def test_invalid_physical_ratios_cannot_fall_back_to_model(ratios):
    speed = CheckedSpeed(ratios)
    constraints = [speed, c.JointAcceleration([2.0])]
    result = vegam.plan(line(), constraints, options=vegam.fast_plan_options(intervals=4))
    assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert not result.data.limits_satisfied
    assert result.trajectory is None
    assert "compute_limit_ratios" in result.data.message
    reference = vegam.plan(line(), limits(), options=vegam.fast_plan_options(intervals=4)).trajectory
    with pytest.raises(ValueError, match="compute_limit_ratios"):
        speed.max_limit_ratio(reference)


@pytest.mark.parametrize("first_physical", [False, True])
def test_ratio_availability_is_consistent_through_retiming(first_physical, expect_invalid_input):
    physical = not first_physical

    def changing(s):
        nonlocal physical
        physical = not physical
        return np.zeros_like(s) if physical else None

    speed = CheckedSpeed(changing)
    solver = vegam.algorithm.TOPPRA(
        line(), [speed, c.JointAcceleration([2.0])], vegam.PlanOptions(intervals=4, duration=3.0)
    )
    expect_invalid_input(solver, "consistently")
    assert not solver.problem_data.limits_satisfied
    for callback in (lambda s: None, lambda s: np.zeros((len(s), 4))[:, ::2]):
        constraints = [CheckedSpeed(callback), c.JointAcceleration([2.0])]
        assert vegam.plan(line(), constraints, options=vegam.fast_plan_options(intervals=4, duration=3.0)).ok
