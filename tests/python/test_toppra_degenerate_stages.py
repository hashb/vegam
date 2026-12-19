"""Degenerate stages from toppra's test_degenerate_stages.cpp (toppra #303, #305).

On these paths toppra's C++ TOPPRA failed although they are feasible: nearly
parallel constraint rows made its Seidel solver fail at a stage, and its
forward pass found no control at the upper bound of a controllable set (a
vertex of two constraints, or one rounding below it). The spans come with
recorded start and end velocities, and vegam computes only rest-to-rest
motions, so they are timed here from rest to rest, on the same gridpoints
(32 per span). The corner blend (case_00_franka) is rest-to-rest in toppra too.
"""

from typing import Any

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint

# Joint coefficients of each span (highest degree first); the last column is the
# path parameter itself, whose velocity limit is the feed rate.
SPANS: dict[str, dict[str, Any]] = {}
SPANS["ForwardPassAlongNearlyParallelConstraints"] = dict(
    C=[
        np.array(
            [
                [-0.035100294744607873, -0.035583317494249894, 0],
                [9.0185246504736075e-05, 9.1339342949361076e-05, 0],
                [-5.9182501316889105e-08, -5.9811175528834993e-08, 0],
                [0, 0, 0],
                [-3.778739903238066, -3.778739903238066, 1],
                [-0.032902774415385541, -0.032902774415385541, 0.43946669291217472],
            ]
        )
    ],
    knots=[0.4394666929121747, 0.4405346793459111],
    v=[1, 1, 0.14999999999999999],
    a=[77.100847199833169, 77.100847199833169, 1e12],
    vs=0,
    ve=0.02,
)
SPANS["ControllableSetsAlongNearlyParallelConstraints"] = dict(
    C=[
        np.array(
            [
                [2665713060502331, 15623518820471.861, -15623519407697.836, 0],
                [-94213934419.284897, 791593552940.99487, -791593552921.23389, 0],
                [-187283739.71060124, -22391348.273390654, 22391348.273213021, 0],
                [3990.3853320244684, -33403.165286311829, 33403.165286311836, 0],
                [3.9717599026261001, 0.47447157543051072, -0.47447157543051072, 1],
                [0.016779113593640864, -0.00078797569681881392, 0.00078797569681881392, 0.11183855169944042],
            ]
        )
    ],
    knots=[0.11183855169944042, 0.1118519922150172],
    v=[1, 1, 1, 0.060000000000000005],
    a=[40.200681829243933, 77.100847199833169, 77.100847199833169, 1e12],
    vs=0.0010668838839529022,
    ve=0.033,
)
SPANS["ForwardPassFromTheUpperBoundOfAControllableSet"] = dict(
    C=[
        np.array(
            [
                [-2370457952906959.5, 243320965084031.53, 1883815053995587.8, -1883815054702169.8, 0],
                [619968412117.37317, -620245633071.05017, 620522885794.68921, -620522885771.57886, 0],
                [142129377.26969227, 13922.379463409125, -142157222.3064588, 142157222.30625778, 0],
                [-24557.222204312384, 24557.222204312384, -24557.22220431238, 24557.22220431238, 0],
                [-2.8284271247461898, -1.8093822187881339e-16, 2.8284271247461898, -2.8284271247461907, 1],
                [
                    -0.10902681754516537,
                    0.035693247325073944,
                    0.037640322895017515,
                    -0.037640322895017515,
                    0.23625306276186719,
                ],
            ]
        )
    ],
    knots=[0.2362530627618672, 0.23626618074820144],
    v=[1, 1, 1, 1, 0.059999999999999998],
    a=[40.200681829243933, 58.650764514538537, 77.100847199833169, 77.100847199833169, 1e12],
    vs=0.0011941652851974265,
    ve=0.03336501157674108,
)
SPANS["ForwardPassStepEndingOneRoundingBelowTheBound"] = dict(
    C=[
        np.array(
            [
                [
                    -0.00731368052024886,
                    -0.0024734896923367692,
                    -0.022348961414256206,
                    0.022348961414256206,
                    -0.022325972114443888,
                    0,
                ],
                [
                    3.7776198808741251e-05,
                    9.5430908321258987e-06,
                    0.0001056421768004828,
                    -0.0001056421768004828,
                    0.0001055128311554497,
                    0,
                ],
                [
                    -5.493716764733474e-08,
                    -6.0767980873115041e-09,
                    -1.2999975105867079e-07,
                    1.2999975105867079e-07,
                    -1.2978605981313577e-07,
                    0,
                ],
                [0, 0, 0, 0, 0, 0],
                [-2.8284271247461898, 0, -2.8284271247461898, 2.8284271247461898, -2.8284271247461898, 1],
                [
                    -0.094488989463560435,
                    0.02878487687505963,
                    -0.036919235713441134,
                    0.036919235713441134,
                    -0.036919235713441134,
                    0.26940906365862388,
                ],
            ]
        ),
        np.array(
            [
                [
                    -262437176940018.84,
                    28814601672781.379,
                    -204807986276830.75,
                    204807986276830.75,
                    -204807986932763.19,
                    0,
                ],
                [
                    118469904176.65001,
                    -118536104238.72847,
                    -118602303522.55927,
                    118602303522.55927,
                    -118602303482.32393,
                    0,
                ],
                [47129687.181422733, 5769.9697412705636, 47141227.108169794, -47141227.108169794, 47141227.1075119, 0],
                [
                    -14141.294984656979,
                    14141.294984657154,
                    14141.294984657328,
                    -14141.294984657328,
                    14141.294984657328,
                    0,
                ],
                [
                    -2.8284271247462249,
                    3.4921076822610987e-14,
                    -2.8284271247461548,
                    2.8284271247461548,
                    -2.8284271247461552,
                    1,
                ],
                [
                    -0.099958454089538074,
                    0.028784876875059654,
                    -0.042388700339418772,
                    0.042388700339418772,
                    -0.042388700339418772,
                    0.27134281142186822,
                ],
            ]
        ),
        np.array(
            [
                [
                    -304336546491276.19,
                    84716701714344.047,
                    -134903112719494.56,
                    134903112719494.56,
                    -134903112390244.28,
                    0,
                ],
                [
                    86101500659.994598,
                    -114967639346.73045,
                    -143833779895.41638,
                    143833779895.41638,
                    -143833779915.61008,
                    0,
                ],
                [
                    57171653.361353323,
                    -11447384.825333232,
                    34276883.741155058,
                    -34276883.741155058,
                    34276883.741485186,
                    0,
                ],
                [
                    -10281.44369632266,
                    13717.498095760517,
                    17153.552495198368,
                    -17153.552495198368,
                    17153.552495198372,
                    0,
                ],
                [
                    -3.4309144400011986,
                    0.68725173161424813,
                    -2.0564109767727028,
                    2.0564109767727028,
                    -2.0564109767727028,
                    1,
                ],
                [
                    -0.10003566029363888,
                    0.028793353820583529,
                    -0.042448952652471846,
                    0.042448952652471846,
                    -0.042448952652471846,
                    0.2713673565734912,
                ],
            ]
        ),
    ],
    knots=[0.2694090636586239, 0.2713428114218682, 0.2713673565734912, 0.2713919017251142],
    v=[1, 1, 1, 1, 1, 0.059999999999999998],
    a=[40.200681829243933, 58.650764514538537, 77.100847199833169, 77.100847199833169, 77.100847199833169, 1e12],
    vs=0,
    ve=0.04438962564361016,
)


def span_gridpoints(knots, per_span=32):
    g = []
    for s0, s1 in zip(knots[:-1], knots[1:], strict=False):
        g += [s0 + (s1 - s0) * k / per_span for k in range(per_span)]
    return np.array(g + [knots[-1]])


def check(path, gridpoints, v, a, enforce, last_acc=True):
    v, a = np.asarray(v, float), np.asarray(a, float)
    options = ta.PlanOptions(gridpoints=gridpoints)
    if not enforce:
        options.enforcement = ta.LimitEnforcementOptions(max_iterations=0)
    instance = algo.TOPPRA(path, [constraint.JointVelocity(v), constraint.JointAcceleration(a)], options)
    data = instance.compute_parameterization()
    assert data.status == ta.ReturnCode.OK, instance.problem_data.message
    x = np.asarray(data.path_velocities_squared)
    K = np.asarray(data.controllable_sets)
    assert np.all(x >= K[:, 0] * (1 - 1e-12)) and np.all(x <= K[:, 1] * (1 + 1e-12))
    s = np.asarray(data.gridpoints)
    qs, qss = path.evald(s), path.evaldd(s)
    assert np.all(np.abs(qs) * np.sqrt(np.maximum(x, 0))[:, None] <= v * (1 + 1e-9))
    u = np.diff(x) / (2 * np.diff(s))
    acc = np.abs(qs[:-1] * u[:, None] + qss[:-1] * x[:-1, None])
    if not last_acc:
        acc, a = acc[:, :-1], a[:-1]
    assert np.all(acc <= a * (1 + 1e-9))


@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("name", list(SPANS))
def test_recorded_spans(name, enforce):
    c = SPANS[name]
    path = ta.PiecewisePolyPath([np.array(C, float) for C in c["C"]], c["knots"])
    check(path, span_gridpoints(c["knots"]), c["v"], c["a"], enforce, last_acc=False)


FRANKA = dict(
    a=np.array(
        [
            -1.4964286529696755,
            -0.92757880736655007,
            0.35597239013785331,
            -1.6613642304192493,
            2.0448851059425603,
            3.3599181331464085,
            -1.2694354413179221,
        ]
    ),
    b=np.array(
        [
            -1.349862036160935,
            -0.80024976155651761,
            0.36305347219510592,
            -1.4981976182525667,
            1.9981188101837097,
            3.4894267267580341,
            -1.3750672864107198,
        ]
    ),
    c=np.array(
        [
            -1.238434278003687,
            -0.67717180344092609,
            0.37218371195179278,
            -1.3074581491277963,
            2.0180510666453548,
            3.5976213885093054,
            -1.5356673978691857,
        ]
    ),
    deviation=0.00509585,
)


def corner_blend(a, b, c, deviation):
    """Two lines joined by a circular arc (roboplan's LinearBlendPath), by arc length.
    Returns (eval(s, order), knots)."""
    inn = b - 0.5 * (a + b)
    out = 0.5 * (b + c) - b
    u_in = inn / np.linalg.norm(inn)
    u_out = out / np.linalg.norm(out)
    half = 0.5 * np.arccos(np.clip(u_in @ u_out, -1, 1))
    dist = min(np.linalg.norm(inn), np.linalg.norm(out), deviation * np.sin(half) / (1 - np.cos(half)))
    r = dist / np.tan(half)
    w = u_out - u_in
    center = b + w / np.linalg.norm(w) * (r / np.cos(half))
    x = b - dist * u_in - center
    x /= np.linalg.norm(x)
    y = u_in
    l0 = (a, b - dist * u_in)
    l1 = (b + dist * u_out, c)
    k = np.zeros(4)
    k[1] = np.linalg.norm(l0[1] - a)
    k[2] = k[1] + 2 * half * r
    k[3] = k[2] + np.linalg.norm(c - l1[0])

    def ev(s, order=0):
        s = min(max(s, 0.0), k[3])
        if s < k[1] or s >= k[2]:
            line = l0 if s < k[1] else l1
            n = np.linalg.norm(line[1] - line[0])
            u = s - k[0 if s < k[1] else 2]
            d = (line[1] - line[0]) / n
            return [line[0] + u * d, d, np.zeros_like(d), np.zeros_like(d)][order]
        t = (s - k[1]) / r
        if order == 0:
            return center + r * (x * np.cos(t) + y * np.sin(t))
        if order == 1:
            return -x * np.sin(t) + y * np.cos(t)
        if order == 2:
            return (-1 / r) * (x * np.cos(t) + y * np.sin(t))
        return (-1 / r**2) * (-x * np.sin(t) + y * np.cos(t))

    return ev, k


class CornerBlend(ta.GeometricPath):
    def __init__(self, a, b, c, deviation):
        super().__init__(len(a))
        self._eval, self.knots = corner_blend(a, b, c, deviation)

    def __call__(self, path_positions, order=0):
        s = np.asarray(path_positions, dtype=float)
        if s.ndim == 0:
            return self._eval(float(s), order)
        return np.array([self._eval(x, order) for x in s])

    @property
    def path_interval(self):
        return np.array([0.0, self.knots[3]])


@pytest.mark.parametrize("enforce", [False, True])
def test_forward_pass_at_the_upper_bound_on_a_corner_blend(enforce):
    # toppra's forward pass failed at stage 120 of these gridpoints.
    path = CornerBlend(**FRANKA)
    gridpoints = path.propose_gridpoints(1e-5, 100, 0.02, 100, path.knots)
    assert len(gridpoints) > 121
    check(path, gridpoints, 3.14 * np.ones(7), 2.0 * np.ones(7), enforce)
