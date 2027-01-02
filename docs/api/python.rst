Python API
==========

.. code-block:: python

   import vegam
   import vegam.algorithm as algo
   import vegam.constraint as constraint

The classes and functions below are grouped by role. Types shown under
``vegam._vegam`` live in the compiled C++ extension and are re-exported at the
top level of ``vegam``; their fields match the corresponding C++ structs in
:doc:`cpp`.

Planning in one call
--------------------

.. autofunction:: vegam.plan

.. autofunction:: vegam.plan_waypoints

.. autofunction:: vegam.fast_plan_options

.. autofunction:: vegam.strict_plan_options

.. autoclass:: vegam.JointState

.. autoclass:: vegam.PathState

.. autoclass:: vegam.PlanResult

.. autoclass:: vegam.PlanOptions

.. autoclass:: vegam.ZuegigOptions

.. autoclass:: vegam.OutputType
   :members:
   :undoc-members:

.. autoclass:: vegam.ReturnCode
   :members:
   :undoc-members:

Algorithms
----------

.. autoclass:: vegam.algorithm.TOPPRA
   :show-inheritance:
   :inherited-members:

.. autoclass:: vegam.algorithm.TOPPRA3
   :show-inheritance:

.. autoclass:: vegam.algorithm.PathParameterizationAlgorithm

Options and results
~~~~~~~~~~~~~~~~~~~

.. autoclass:: vegam.LimitEnforcementOptions

.. autoclass:: vegam.TOPPRA3Options

.. autoclass:: vegam.ParameterizationData

Paths
-----

.. autoclass:: vegam.SplineInterpolator
   :show-inheritance:

.. autoclass:: vegam.BlendedPath
   :show-inheritance:

.. autoclass:: vegam.BlendedWaypointsOptions

.. autoclass:: vegam.PiecewisePolyPath
   :show-inheritance:

.. autoclass:: vegam.GeometricPath

.. autoclass:: vegam.BoundaryCond

.. autofunction:: vegam.remove_duplicate_waypoints

Path smoothing
~~~~~~~~~~~~~~

.. autofunction:: vegam.smooth_path

.. autoclass:: vegam.PathSmoothingOptions

Constraints
-----------

.. automodule:: vegam.constraint
   :no-members:

.. autoclass:: vegam.constraint.JointVelocity
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.JointAcceleration
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.JointJerk
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.JointTorque
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.JointTorqueRate
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.ToolVelocity
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.ToolAcceleration
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.ToolJerk
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.ToolVelocityNorm
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.ToolAccelerationNorm
   :show-inheritance:
   :inherited-members: LinearConstraint

.. autoclass:: vegam.constraint.ToolJerkNorm
   :show-inheritance:
   :inherited-members: LinearConstraint

.. data:: vegam.constraint.TOOL_AXES

   Names of the tool axes accepted by ``axes=``: ``x``, ``y``, ``z`` (linear,
   0 to 2) and ``rx``, ``ry``, ``rz`` or ``wx``, ``wy``, ``wz`` (angular, 3 to 5).

Custom constraints
~~~~~~~~~~~~~~~~~~

Subclass :class:`~vegam.constraint.LinearConstraint` to implement your own
constraint in Python. See :doc:`../guide/constraints` for the coefficient
equations and expected array shapes.

.. autoclass:: vegam.constraint.LinearConstraint

.. autoclass:: vegam.constraint.SecondOrderParams

.. autoclass:: vegam.constraint.ThirdOrderParams

Trajectories
------------

Every solver returns a parameterizer—a callable trajectory parameterized by
time (in seconds) that can be sampled with ``eval``, ``evald``, ``evaldd``,
``evalddd``, ``eval_derivatives``, or ``sample_at_cycle``.

.. autoclass:: vegam.Parameterizer

.. autoclass:: vegam.parameterizer.QuinticSpline
   :show-inheritance:
   :inherited-members:

.. autoclass:: vegam.parameterizer.CubicSpline
   :show-inheritance:

.. autoclass:: vegam.parameterizer.ConstAccel
   :show-inheritance:

.. autoclass:: vegam.parameterizer.Stationary
   :show-inheritance:

Logging
-------

.. autofunction:: vegam.set_log_handler

.. autofunction:: vegam.get_log_handler

.. autofunction:: vegam.log_handler

.. autofunction:: vegam.python_log_handler

.. py:data:: vegam.LogHandler

   Type of a log handler: ``Callable[[LogLevel, str], None]``, called with the
   level and the message.

.. autoclass:: vegam.LogLevel
   :members:
   :undoc-members:

Porting from toppra
-------------------

.. automodule:: vegam.compat.toppra
   :no-members:

See :doc:`../porting` for the migration guide and name mapping.
