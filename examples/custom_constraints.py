"""Custom constraints in Python via vegam.constraint.LinearConstraint.

Run: python -m examples.custom_constraints

Demonstrates three custom constraints used alongside built-in constraints in
vegam.plan (and vegam.algorithm.TOPPRA / TOPPRA3):

- CoupledAcceleration: |w . qdd| <= limit (e.g., a differential wrist; 2nd-order linear inequalities).
- KineticEnergy: 1/2 qd^T M(q) qd <= limit (2nd-order bound on squared path velocity x = sd^2).
- CoupledJerk: |w . qddd| <= limit (3rd-order; handled by TOPPRA3).

With path derivatives (qs, qss, qsss) with respect to s:
  qd = qs sd,  qdd = qs u + qss x,  qddd = qs sddd + 3 qss sd sdd + qsss sd^3
where u = sdd and x = sd^2. Callbacks receive the entire gridpoints array at once
for vectorized NumPy evaluation.
"""

import numpy as np

import vegam
from vegam import constraint


class CoupledAcceleration(constraint.LinearConstraint):
    """|w . qdd| <= limit."""

    def __init__(self, weights, limit):
        super().__init__()
        self.weights = np.asarray(weights, dtype=float)
        self.limit = float(limit)

    @property
    def is_position_dependent(self) -> bool:
        return False

    def compute_inequalities(self, path, gridpoints):
        qs, qss = path(gridpoints, 1), path(gridpoints, 2)  # (N, dof)
        a = qs @ self.weights  # (N,): the last dimension (m = 1) may be left out
        b = qss @ self.weights
        c = np.zeros_like(a)
        F = np.array([[1.0], [-1.0]])  # (k, m): constant across gridpoints
        g = np.array([self.limit, self.limit])  # (k,)
        return a, b, c, F, g

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        # Samples of the trajectory (time derivatives, shape (n, dof)), for the limit enforcement.
        return np.abs(qdd @ self.weights) / self.limit


class KineticEnergy(constraint.LinearConstraint):
    """1/2 qd^T M(q) qd <= limit, with qd = qs sd: x <= 2 limit / (qs^T M(q) qs)."""

    def __init__(self, mass_matrix, limit):
        super().__init__()
        self.mass_matrix = mass_matrix
        self.limit = float(limit)

    @property
    def is_position_dependent(self) -> bool:
        return False

    def _inertia(self, q, direction):
        M = np.array([self.mass_matrix(qi) for qi in q])  # (N, dof, dof)
        return np.einsum("ni,nij,nj->n", direction, M, direction)

    def compute_xbound(self, path, gridpoints):
        m = self._inertia(path(gridpoints), path(gridpoints, 1))
        with np.errstate(divide="ignore"):
            xmax = np.where(m > 0, 2 * self.limit / m, np.inf)
        return np.column_stack([np.zeros_like(xmax), xmax])  # (N, 2)

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        return 0.5 * self._inertia(q, qd) / self.limit


class CoupledJerk(constraint.LinearConstraint):
    """|w . qddd| <= limit (third order: TOPPRA3)."""

    def __init__(self, weights, limit):
        super().__init__()
        self.weights = np.asarray(weights, dtype=float)
        self.limit = float(limit)

    @property
    def is_position_dependent(self) -> bool:
        return False

    def compute_third_order_params(self, s, q, qs, qss, qsss):
        # Rows Fa sddd + Fb sd sdd + Fc sd^3 + Fe sd + Fd <= G, of shape (n, rows).
        a, b, c = qs @ self.weights, 3 * qss @ self.weights, qsss @ self.weights
        return constraint.ThirdOrderParams(
            Fa=np.column_stack([a, -a]),
            Fb=np.column_stack([b, -b]),
            Fc=np.column_stack([c, -c]),
            G=np.array([self.limit, self.limit]),
        )

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        return np.abs(qddd @ self.weights) / self.limit


def mass_matrix(q):
    """A toy configuration-dependent mass matrix of a 6-joint arm [kg m^2]."""
    reach = 1.0 + 0.5 * np.cos(q[2])  # the elbow folds the arm
    M = np.diag([2.0 * reach**2, 2.5 * reach, 0.8, 0.1, 0.1, 0.05])
    M[1, 2] = M[2, 1] = 0.3 * np.cos(q[2])  # shoulder-elbow coupling
    return M


def main():
    waypoints = np.array(
        [
            [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
            [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
            [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
            [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
        ]
    )
    path = vegam.SplineInterpolator(waypoints, np.linspace(0, 1, len(waypoints)), bc_type="clamped")
    dof = waypoints.shape[1]
    wrist = np.array([0, 0, 0, 1.0, 1.0, 0])  # joints 4 and 5 share a drive

    builtin = [
        constraint.JointVelocity(np.full(dof, 2.0)),
        constraint.JointAcceleration(np.full(dof, 6.0)),
        constraint.JointJerk(np.full(dof, 60.0)),
    ]
    custom = [
        CoupledAcceleration(wrist, 4.0),
        KineticEnergy(mass_matrix, 2.0),
        CoupledJerk(wrist, 25.0),
    ]
    reference = vegam.plan(path, builtin)
    result = vegam.plan(path, builtin + custom)
    assert reference.ok and result.ok, reference.data.message + result.data.message
    print(f"built-in constraints only: {reference.trajectory.duration:.3f} s")
    print(f"with the Python constraints: {result.trajectory.duration:.3f} s")

    # Check the custom limits on a dense sampling of the trajectories.
    for c in custom:
        ts_res = np.linspace(0, result.trajectory.duration, 5001)
        ts_ref = np.linspace(0, reference.trajectory.duration, 5001)
        print(
            f"  {type(c).__name__:20s} limit ratio {c.limit_ratios(result.trajectory, ts_res).max():.4f} "
            f"(built-in constraints only: {c.limit_ratios(reference.trajectory, ts_ref).max():.2f})"
        )

    # The algorithm classes take them the same way.
    algorithm = vegam.algorithm.TOPPRA3(path, builtin + custom)
    trajectory = algorithm.compute_trajectory()
    assert trajectory is not None
    print(f"TOPPRA3: {trajectory.duration:.3f} s")


if __name__ == "__main__":
    main()
