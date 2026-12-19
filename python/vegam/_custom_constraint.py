"""Python-side hook dispatch and array validation for LinearConstraint subclasses."""

import numpy as np

from ._vegam import LinearConstraint

_SECOND_ORDER_FIELDS = ("a", "b", "c", "F", "g", "ubound", "xbound")
_THIRD_ORDER_FIELDS = ("Fa", "Fb", "Fc", "Fe", "Fd", "G")


class _ConstraintInputError(ValueError):
    """Validation error translated to std::invalid_argument (ERR_INVALID_INPUT) in C++."""


def _subclass_method(self, attr: str):
    """Return an override defined below LinearConstraint in the MRO, or None."""
    found = False
    for cls in type(self).__mro__:
        if cls is LinearConstraint:
            break
        if attr in cls.__dict__:
            found = True
            break
    if not found:
        inst_dict = getattr(self, "__dict__", None)
        found = isinstance(inst_dict, dict) and attr in inst_dict
    if not found:
        return None
    fn = getattr(self, attr)
    return None if fn is None else fn


def _shape_of(value) -> str:
    if value is None:
        return "None"
    try:
        return str(np.shape(value))
    except Exception:
        return "no array shape"


def _as_float_array(value, what: str) -> np.ndarray:
    try:
        return np.asarray(value, dtype=np.float64)
    except Exception as exc:
        raise _ConstraintInputError(f"{what} is not an array of numbers.") from exc


def _returned_array(value, shape: tuple[int, ...], what: str) -> np.ndarray:
    if (
        isinstance(value, np.ndarray)
        and value.dtype == np.float64
        and value.shape == shape
        and value.flags.c_contiguous
    ):
        return value
    if value is None:
        raise _ConstraintInputError(f"{what} is None, expected shape {shape}.")
    arr = _as_float_array(value, what)
    try:
        if shape[-1] == 1 and arr.ndim + 1 == len(shape) and arr.ndim > 0:
            arr = np.expand_dims(arr, -1)
        return np.ascontiguousarray(np.broadcast_to(arr, shape), dtype=np.float64)
    except ValueError as exc:
        raise _ConstraintInputError(f"{what} has shape {_shape_of(value)}, expected {shape}.") from exc


def _unpack(result, fields: tuple[str, ...], method: str) -> tuple:
    if all(hasattr(result, f) for f in fields):
        return tuple(getattr(result, f) for f in fields)
    try:
        tup = tuple(result)
    except TypeError as exc:
        raise _ConstraintInputError(f"{method} must return ({', '.join(fields)}).") from exc
    if len(tup) != len(fields):
        raise _ConstraintInputError(f"{method} must return ({', '.join(fields)}).")
    return tup


def _eval_second_order(
    self,
    path,
    gridpoints: np.ndarray,
    nb_constraints: int,
    nb_variables: int,
    constant_f: bool,
    has_ubound: bool,
    has_xbound: bool,
    explicit_structure: bool,
):
    name = type(self).__name__
    fn_params = _subclass_method(self, "compute_constraint_params")
    fn_ineq = _subclass_method(self, "compute_inequalities")
    fn_ub = _subclass_method(self, "compute_ubound")
    fn_xb = _subclass_method(self, "compute_xbound")
    any_hook = any(fn is not None for fn in (fn_ineq, fn_ub, fn_xb))
    if fn_params is not None and any_hook:
        raise _ConstraintInputError(
            f"{name}: implement either compute_constraint_params or the individual "
            "compute_inequalities/compute_ubound/compute_xbound hooks, not both."
        )
    if fn_params is None and not any_hook:
        raise _ConstraintInputError(
            f"{name} must implement compute_constraint_params(path, gridpoints) or at least one of "
            "compute_inequalities / compute_ubound / compute_xbound."
        )

    if any_hook:
        ineq = (
            _unpack(fn_ineq(path, gridpoints), _SECOND_ORDER_FIELDS[:5], f"{name}.compute_inequalities")
            if fn_ineq is not None
            else (None,) * 5
        )
        ub = fn_ub(path, gridpoints) if fn_ub is not None else None
        xb = fn_xb(path, gridpoints) if fn_xb is not None else None
        items = (*ineq, ub, xb)
        method = f"{name} hooks"
    else:
        method = f"{name}.compute_constraint_params"
        items = _unpack(fn_params(path, gridpoints), _SECOND_ORDER_FIELDS, method)

    any_linear = any(item is not None for item in items[:5])
    all_linear = all(item is not None for item in items[:5])
    infer = not any_hook and not explicit_structure
    has_linear = nb_constraints > 0 or fn_ineq is not None or (infer and any_linear)
    has_ub = has_ubound or fn_ub is not None or (infer and items[5] is not None)
    has_xb = has_xbound or fn_xb is not None or (infer and items[6] is not None)

    if infer:
        if any_linear and not all_linear:
            raise _ConstraintInputError(
                f"{method}: linear inequality terms (a, b, c, F, g) must all be provided or all None."
            )
    else:
        for i, (allowed, flag) in enumerate(
            [
                *((has_linear, "nb_constraints") for _ in range(5)),
                (has_ub, "has_ubound"),
                (has_xb, "has_xbound"),
            ]
        ):
            if not allowed and items[i] is not None:
                raise _ConstraintInputError(f"{method}: {_SECOND_ORDER_FIELDS[i]} must be None without {flag}.")
    if not (has_linear or has_ub or has_xb):
        raise _ConstraintInputError(f"{method}: constraint returned no inequalities, ubound, or xbound.")

    n = len(gridpoints)
    out_abc = [None, None, None]
    out_f = out_g = None
    constant = constant_f
    if has_linear:
        k, m = nb_constraints, nb_variables
        if k == 0:
            f_arr = _as_float_array(items[3], f"{method}: F")
            if f_arr.ndim == 2:
                k, m = f_arr.shape
                constant = True
            elif f_arr.ndim == 3:
                _, k, m = f_arr.shape
                constant = False
            else:
                raise _ConstraintInputError(
                    f"{method}: F has shape {_shape_of(items[3])}, expected (k, m) or (N, k, m)."
                )
            if k == 0 or m == 0:
                raise _ConstraintInputError(f"{method}: F must have positive dimensions.")
        out_abc = [_returned_array(items[i], (n, m), f"{method}: {_SECOND_ORDER_FIELDS[i]}") for i in range(3)]
        out_f = _returned_array(items[3], (k, m) if constant else (n, k, m), f"{method}: F")
        out_g = _returned_array(items[4], (k,) if constant else (n, k), f"{method}: g")

    out_ub = _returned_array(items[5], (n, 2), f"{method}: ubound") if has_ub else None
    out_xb = _returned_array(items[6], (n, 2), f"{method}: xbound") if has_xb else None
    return (*out_abc, out_f, out_g, out_ub, out_xb, constant)


def _eval_third_order(self, s: np.ndarray, q: np.ndarray, qs: np.ndarray, qss: np.ndarray, qsss: np.ndarray):
    name = type(self).__name__
    method = f"{name}.compute_third_order_params"
    fn = _subclass_method(self, "compute_third_order_params")
    if fn is None:
        raise _ConstraintInputError(
            f"{name} must implement compute_third_order_params(s, q, qs, qss, qsss) (a third-order constraint)."
        )
    items = _unpack(fn(s, q, qs, qss, qsss), _THIRD_ORDER_FIELDS, method)
    g = _as_float_array(items[5], f"{method}: G")
    if g.ndim not in (1, 2):
        raise _ConstraintInputError(f"{method}: G has shape {_shape_of(g)}, expected (rows,) or (n, rows).")
    n, rows = len(s), g.shape[-1]
    out = [
        None
        if (i in (3, 4) and items[i] is None)
        else _returned_array(items[i], (n, rows), f"{method}: {_THIRD_ORDER_FIELDS[i]}")
        for i in range(6)
    ]
    return (*out, rows)


def _eval_limit_ratios(self, s: np.ndarray, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, qddd: np.ndarray):
    fn = _subclass_method(self, "compute_limit_ratios")
    if fn is None:
        return None
    result = fn(s, q, qd, qdd, qddd)
    if result is None:
        return None
    what = f"{type(self).__name__}.compute_limit_ratios"
    n = len(s)
    arr = np.ascontiguousarray(_as_float_array(result, what), dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.shape[0] != n or (arr.ndim == 2 and arr.shape[1] == 0):
        raise _ConstraintInputError(
            f"{what} returned shape {_shape_of(result)}, expected one or more ratios per sample with shape "
            f"({n},) or ({n}, k)."
        )
    if not np.all(arr >= 0):
        raise _ConstraintInputError(
            f"{what} must return nonnegative ratios without NaN. Return None to check the discretized model."
        )
    return arr
