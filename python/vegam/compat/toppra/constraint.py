"""toppra's joint constraints (``toppra.constraint``) as vegam constraints."""

import enum

import numpy as np
from numpy.typing import ArrayLike

from ... import constraint as _constraint

__all__ = [
    "DiscretizationType",
    "JointAccelerationConstraint",
    "JointTorqueConstraint",
    "JointVelocityConstraint",
]


class DiscretizationType(enum.Enum):
    """Accepted for compatibility: vegam always discretizes by interpolation."""

    Collocation = 0
    Interpolation = 1


DiscretizationScheme = DiscretizationType | int


def _check_scheme(scheme: DiscretizationScheme) -> None:
    if isinstance(scheme, DiscretizationType):
        return
    if scheme in (0, 1) and not isinstance(scheme, bool):
        return
    raise ValueError(f"Unknown discretization_scheme {scheme!r}")


class JointVelocityConstraint(_constraint.JointVelocity):
    """Joint velocity bounds, ``vlim`` of shape (dof, 2) or (dof,)."""

    def __init__(self, vlim: ArrayLike) -> None:
        super().__init__(vlim)


class JointAccelerationConstraint(_constraint.JointAcceleration):
    """Joint acceleration bounds, ``alim`` of shape (dof, 2) or (dof,)."""

    def __init__(
        self, alim: ArrayLike, discretization_scheme: DiscretizationScheme = DiscretizationType.Interpolation
    ) -> None:
        _check_scheme(discretization_scheme)
        super().__init__(alim)
        self.discretization_type = DiscretizationType(getattr(discretization_scheme, "value", discretization_scheme))


class JointTorqueConstraint(_constraint.JointTorque):
    """Joint torque bounds for ``tau = inv_dyn(q, qd, qdd)``.

    vegam does not model friction: ``fs_coef`` is accepted for compatibility but must be
    None or all zeros. Leave torque headroom for friction in ``tau_lim`` instead.
    """

    def __init__(
        self,
        inv_dyn: _constraint.InvDynFn,
        tau_lim: ArrayLike,
        fs_coef: ArrayLike | None,
        discretization_scheme: DiscretizationScheme = DiscretizationType.Collocation,
    ) -> None:
        _check_scheme(discretization_scheme)
        if fs_coef is not None and np.any(np.asarray(fs_coef, dtype=float) != 0):
            raise ValueError(
                "JointTorqueConstraint: vegam does not model friction; pass fs_coef=None or zeros "
                "and leave torque headroom for friction in tau_lim."
            )
        super().__init__(inv_dyn, tau_lim)
        self.discretization_type = DiscretizationType(getattr(discretization_scheme, "value", discretization_scheme))
