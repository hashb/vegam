C++ API
=======

.. code-block:: cpp

   #include <vegam/all.hpp>  // or the headers listed below

The C++17 library depends only on Eigen. Link against the CMake target
``vegam::vegam`` via ``add_subdirectory(vegam)`` or ``find_package(vegam)``.
Everything inside ``src/`` and ``vegam::detail`` is internal and subject to
change.

Planning in one call
--------------------

.. doxygenfunction:: vegam::plan(const GeometricPathPtr&, const LinearConstraintPtrs&, const PlanOptions&)

.. doxygenfunction:: vegam::plan(const GeometricPathPtr&, const LinearConstraintPtrs&, const PathState&, const PathState&, const PlanOptions&)

.. doxygenfunction:: vegam::planWaypoints(const Vectors&, const LinearConstraintPtrs&, const ZuegigOptions&)

.. doxygenfunction:: vegam::planWaypoints(const Vectors&, const LinearConstraintPtrs&, const JointState&, const JointState&, const ZuegigOptions&)

.. doxygenfunction:: vegam::fastPlanOptions

.. doxygenfunction:: vegam::strictPlanOptions

.. doxygenstruct:: vegam::PlanOptions
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::ZuegigOptions
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::JointState
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::PathState
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::PlanResult
   :members:
   :undoc-members:

.. doxygenenum:: vegam::ReturnCode

.. doxygenfunction:: vegam::toString(ReturnCode)

Algorithms
----------

.. doxygenclass:: vegam::algorithm::TOPPRA
   :members:
   :undoc-members:

.. doxygenclass:: vegam::algorithm::TOPPRA3
   :members:
   :undoc-members:

.. doxygenclass:: vegam::PathParameterizationAlgorithm
   :members:
   :undoc-members:

.. doxygenenum:: vegam::OutputType

Options and results
~~~~~~~~~~~~~~~~~~~

.. doxygenstruct:: vegam::LimitEnforcementOptions
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::algorithm::TOPPRA3Options
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::ParameterizationData
   :members:
   :undoc-members:

Paths
-----

.. doxygenclass:: vegam::GeometricPath
   :members:
   :undoc-members:

.. doxygenclass:: vegam::PiecewisePolyPath
   :members:
   :undoc-members:

.. doxygenstruct:: vegam::BoundaryCond
   :members:
   :undoc-members:

.. doxygentypedef:: vegam::BoundaryCondFull

.. doxygenstruct:: vegam::BlendedWaypointsOptions
   :members:
   :undoc-members:

.. doxygenfunction:: vegam::removeDuplicateWaypoints(const Vectors&, const Vector&, std::vector<std::size_t>*)

.. doxygenfunction:: vegam::removeDuplicateWaypoints(const Vectors&, value_type, std::vector<std::size_t>*)

.. doxygenfunction:: vegam::smoothPath(const GeometricPathPtr&, const Vector&, const Vector&, const PathSmoothingOptions&)

.. doxygenfunction:: vegam::smoothPath(const GeometricPathPtr&, value_type, const Vector&, const PathSmoothingOptions&)

.. doxygenfunction:: vegam::smoothPath(const PiecewisePolyPathPtr&, const Vector&, const Vector&, const PathSmoothingOptions&)

.. doxygenfunction:: vegam::smoothPath(const PiecewisePolyPathPtr&, value_type, const Vector&, const PathSmoothingOptions&)

.. doxygenstruct:: vegam::PathSmoothingOptions
   :members:
   :undoc-members:

Constraints
-----------

All constraints derive from :cpp:class:`vegam::LinearConstraint`.

.. doxygenclass:: vegam::LinearConstraint
   :members:
   :undoc-members:

.. doxygenfunction:: vegam::operator<<

Joint constraints
~~~~~~~~~~~~~~~~~

.. doxygenclass:: vegam::constraint::JointVelocity
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::JointAcceleration
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::JointJerk
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::JointTorque
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::JointTorqueRate
   :members:
   :undoc-members:

Tool constraints
~~~~~~~~~~~~~~~~

.. doxygenclass:: vegam::constraint::ToolVelocity
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::ToolAcceleration
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::ToolJerk
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::ToolVelocityNorm
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::ToolAccelerationNorm
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::ToolJerkNorm
   :members:
   :undoc-members:

Base classes and limit functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. doxygenclass:: vegam::constraint::ComponentwiseConstraint
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::ThirdOrderComponentwiseConstraint
   :members:
   :undoc-members:

.. doxygenclass:: vegam::constraint::Limits
   :members:
   :undoc-members:

.. doxygentypedef:: vegam::constraint::BoundsLimitFn

.. doxygentypedef:: vegam::constraint::VectorLimitFn

.. doxygentypedef:: vegam::constraint::ScalarLimitFn

.. doxygenfunction:: vegam::constraint::piecewiseLinearScale

.. doxygenfunction:: vegam::constraint::scaledLimit(value_type, ScalarLimitFn)

.. doxygenfunction:: vegam::constraint::scaledLimit(value_type, const Vector&, const Vector&)

.. doxygenfunction:: vegam::constraint::symmetricLimits

.. doxygenfunction:: vegam::constraint::scaledLimits

Trajectories
------------

.. doxygenclass:: vegam::Parameterizer
   :members:
   :undoc-members:

.. doxygenclass:: vegam::parameterizer::QuinticSpline
   :members:
   :undoc-members:

.. doxygenclass:: vegam::parameterizer::CubicSpline
   :members:
   :undoc-members:

.. doxygenclass:: vegam::parameterizer::ConstAccel
   :members:
   :undoc-members:

.. doxygenclass:: vegam::parameterizer::Stationary
   :members:
   :undoc-members:

Logging
-------

.. doxygenenum:: vegam::LogLevel

.. doxygentypedef:: vegam::LogHandler

.. doxygenfunction:: vegam::setLogHandler

Types
-----

Declared in ``<vegam/vegam.hpp>``.

.. doxygentypedef:: vegam::value_type

.. doxygentypedef:: vegam::Vector

.. doxygentypedef:: vegam::Matrix

.. doxygentypedef:: vegam::Vectors

.. doxygentypedef:: vegam::Matrices

.. doxygentypedef:: vegam::Bound

.. doxygentypedef:: vegam::Bounds

.. doxygentypedef:: vegam::LinearConstraintPtr

.. doxygentypedef:: vegam::LinearConstraintPtrs

.. doxygentypedef:: vegam::GeometricPathPtr

.. doxygentypedef:: vegam::PiecewisePolyPathPtr

.. doxygentypedef:: vegam::ParameterizerPtr

.. doxygentypedef:: vegam::PathParameterizationAlgorithmPtr

.. doxygenvariable:: vegam::infty
