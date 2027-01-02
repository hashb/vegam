use vegam::{
    plan, plan_between, plan_waypoints, plan_waypoints_between, plan_with, Algorithm, BoundaryCond,
    Constraint, JointState, LimitEnforcementOptions, OutputType, Path, PathState, Plan, PlanError,
    PlanOptions, ReturnCode, Trajectory, ZuegigOptions,
};

fn line() -> Path {
    Path::cubic_spline(&[[0.0], [1.0]]).unwrap()
}

fn limits() -> [Constraint; 2] {
    [
        Constraint::joint_velocity(&[2.0]).unwrap(),
        Constraint::joint_acceleration(&[4.0]).unwrap(),
    ]
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} != {b}");
}

fn all_close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        close(a, b);
    }
}

#[test]
fn paths_accept_arrays_and_dynamic_rows() {
    let points = [vec![1.0, 0.0], vec![1.0, 1.0], vec![2.0, 1.0]];
    let path = Path::cubic_spline_with(&points, &[2.0, 3.0, 5.0], BoundaryCond::Clamped).unwrap();
    assert_eq!(path.dof(), 2);
    assert_eq!(path.interval(), [2.0, 5.0]);
    assert_eq!(path.waypoint_positions(), [2.0, 3.0, 5.0]);
    all_close(&path.eval(3.0, 0).unwrap(), &points[1]);
    all_close(&path.eval(2.0, 1).unwrap(), &[0.0, 0.0]);

    let hermite = Path::cubic_hermite_spline(&points, &[[0.0, 1.0]; 3], &[0.0, 1.0, 2.0]).unwrap();
    all_close(&hermite.eval(1.0, 1).unwrap(), &[0.0, 1.0]);
    let blend = Path::blended_waypoints(&points, &[0.05]).unwrap();
    all_close(&blend.waypoint_positions(), &[0.0, 1.0, 2.0]);
    let corner = blend.eval(1.0, 0).unwrap();
    assert!((1.0..=1.05).contains(&corner[0]));
    assert!((0.95..=1.0).contains(&corner[1]));
}

#[test]
fn path_bounds_detects_spline_overshoot_and_matches_blends() {
    let waypoints = [[0.0, 0.0], [0.5, 1.0], [1.0, 1.0], [1.5, 0.0]];
    let spline = Path::cubic_spline(&waypoints).unwrap();
    let (lo, hi) = spline.bounds();
    assert_eq!(lo.len(), 2);
    assert_eq!(hi.len(), 2);
    assert!(hi[1] > 1.03, "expected overshoot on joint 1, got {}", hi[1]);
    let mut s_lo = [f64::INFINITY; 2];
    let mut s_hi = [f64::NEG_INFINITY; 2];
    for i in 0..=2000 {
        let q = spline.eval(i as f64 / 2000.0, 0).unwrap();
        for j in 0..2 {
            s_lo[j] = s_lo[j].min(q[j]);
            s_hi[j] = s_hi[j].max(q[j]);
        }
    }
    for j in 0..2 {
        assert!(
            (lo[j] - s_lo[j]).abs() < 1e-4,
            "joint {j}: {} vs {}",
            lo[j],
            s_lo[j]
        );
        assert!(
            (hi[j] - s_hi[j]).abs() < 1e-4,
            "joint {j}: {} vs {}",
            hi[j],
            s_hi[j]
        );
    }
    let blend = Path::blended_waypoints(&waypoints, &[0.05]).unwrap();
    let (b_lo, b_hi) = blend.bounds();
    assert!(b_lo[0] >= -1e-12 && b_lo[1] >= -1e-12);
    assert!(b_hi[0] <= 1.5 + 1e-12 && b_hi[1] <= 1.0 + 1e-12);
}

#[test]
fn second_order_solution_matches_a_triangular_velocity_profile() {
    let opts = PlanOptions {
        intervals: 100,
        ..Default::default()
    };
    let result = plan_with(&line(), &limits(), &opts).unwrap();
    let data = result.data;
    assert!(data.limits_satisfied);
    assert!(!data.stationary);
    assert!(data.path_accelerations.is_empty());
    assert_eq!(data.gridpoints.len(), 101);
    assert_eq!(data.path_velocities_squared.len(), 101);
    assert!(data.max_limit_ratio.unwrap() <= 1.0001);
    assert!(data.limiting_constraint.unwrap() < 2);
    assert!(data.failure_position.is_none());

    let traj = result.trajectory;
    assert_eq!(traj.dof(), 1);
    close(traj.duration(), 1.0);
    close(traj.eval(0.5, 1).unwrap()[0], 2.0);
    close(traj.time_at_path_position(0.5).unwrap(), 0.5);
    assert_eq!(traj.times().len(), 101);
    let samples = traj.sample_at_cycle(0.3).unwrap();
    assert_eq!(samples.len(), 5);
    close(samples[4].time, traj.duration());
    close(samples[4].q[0], 1.0);
    close(samples[4].qd[0], 0.0);
    let states = traj.eval_derivatives(&[1.0, 0.25, 0.0]).unwrap();
    close(states[1].s, 0.125);
    close(states[1].q[0], states[1].s);
    close(states[1].qd[0], 1.0);
    close(states[1].qdd[0], 4.0);
    close(states[1].qddd[0], 0.0);
    assert!(traj.eval_derivatives(&[]).unwrap().is_empty());
}

#[test]
fn jerk_selects_third_order_and_rounds_up_to_controller_ticks() {
    let path = Path::cubic_spline(&[[0.0, 0.0], [1.0, -0.5]]).unwrap();
    let limits = [
        Constraint::joint_velocity_bounds(&[-1.0; 2], &[2.0; 2]).unwrap(),
        Constraint::joint_acceleration_bounds(&[-4.0; 2], &[5.0; 2]).unwrap(),
        Constraint::joint_jerk_bounds(&[-30.0; 2], &[30.0; 2]).unwrap(),
    ];
    let opts = PlanOptions {
        cycle_time: 0.004,
        ..Default::default()
    };
    let result = plan_with(&path, &limits, &opts).unwrap();
    assert!(result.data.limits_satisfied);
    assert_eq!(
        result.data.path_accelerations.len(),
        result.data.gridpoints.len()
    );
    let minimum = result.data.minimum_duration.unwrap();
    let traj = result.trajectory;
    assert!((minimum..minimum + 0.004).contains(&traj.duration()));
    let samples = traj.sample_at_cycle(opts.cycle_time).unwrap();
    close(
        traj.duration(),
        (samples.len() - 1) as f64 * opts.cycle_time,
    );
    for state in samples {
        close(state.q[1], -0.5 * state.q[0]);
        assert!(state.qddd[0].abs() < 30.1);
    }
    let opts = PlanOptions {
        algorithm: Algorithm::Toppra,
        ..opts
    };
    assert_eq!(
        plan_with(&path, &limits, &opts).unwrap_err().status,
        ReturnCode::InvalidInput
    );
}

#[test]
fn explicit_grid_timing_and_disabled_checks() {
    let opts = PlanOptions {
        gridpoints: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        output: OutputType::ConstAccel,
        enforcement: LimitEnforcementOptions {
            enabled: false,
            ..Default::default()
        },
        duration: 2.5,
        ..Default::default()
    };
    let result = plan_with(&line(), &limits(), &opts).unwrap();
    assert_eq!(result.data.gridpoints, opts.gridpoints);
    assert_eq!(result.data.max_limit_ratio, None);
    assert!(!result.data.limits_satisfied);
    close(result.trajectory.duration(), 2.5);
    close(result.data.minimum_duration.unwrap(), 1.0);
}

#[test]
fn short_target_preserves_diagnostics_and_best_attempt() {
    let opts = PlanOptions {
        duration: 0.001,
        ..Default::default()
    };
    let err = plan_with(&line(), &limits(), &opts).unwrap_err();
    assert_eq!(err.status, ReturnCode::TargetDuration);
    assert!(!err.data.message.is_empty());
    let best = err.best_attempt.unwrap();
    assert!(best.duration() > opts.duration);
    close(best.duration(), err.data.minimum_duration.unwrap());
}

#[test]
fn stationary_trajectory_includes_one_sample() {
    let path = Path::cubic_spline(&[[3.0]; 3]).unwrap();
    let result = plan(&path, &limits()).unwrap();
    assert!(result.data.stationary);
    let samples = result.trajectory.sample_at_cycle(0.01).unwrap();
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].q, [3.0]);
    assert_eq!(samples[0].qd, [0.0]);
}

#[test]
fn invalid_inputs_return_errors() {
    assert!(Path::cubic_spline(&[vec![0.0], vec![1.0, 2.0]]).is_err());
    assert!(Path::blended_waypoints(&[[1.0], [2.0]], &[0.0]).is_err());
    assert!(line().eval(f64::NAN, 0).is_err());
    assert!(Constraint::joint_velocity(&[-1.0]).is_err());
    assert!(Constraint::joint_jerk_bounds(&[], &[1.0]).is_err());
    let bad = [Constraint::joint_velocity(&[1.0; 2]).unwrap()];
    let err = plan(&line(), &bad).unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);
    assert!(err.best_attempt.is_none());
    let opts = PlanOptions {
        intervals: 30,
        gridpoints: vec![0.0, 1.0],
        ..Default::default()
    };
    let err = plan_with(&line(), &limits(), &opts).unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);
    assert!(err.data.message.contains("gridpoints"));
    let traj = plan(&line(), &limits()).unwrap().trajectory;
    assert!(traj.sample_at_cycle(0.0).is_err());
    assert!(traj.sample_at_cycle(1e-10).is_err());
    assert!(traj.time_at_path_position(2.0).is_err());
    assert!(traj.eval(0.0, 4).is_err());
    assert!(traj.eval_derivatives(&[f64::NAN]).is_err());
}

#[test]
fn rust_models_constrain_motion() {
    let mass = 2.0;
    let constraints = [
        Constraint::tool_velocity_norm(0.5, |_, qd| Ok(vec![qd[0], 0.0])).unwrap(),
        Constraint::joint_torque(&[2.0], move |_, _, qdd| Ok(vec![mass * qdd[0]])).unwrap(),
    ];
    let traj = plan_with(&line(), &constraints, &PlanOptions::default())
        .unwrap()
        .trajectory;
    assert!((2.49..2.51).contains(&traj.duration()));
    let states = traj.sample_at_cycle(0.01).unwrap();
    for state in states {
        assert!(state.qd[0].abs() <= 0.5001);
        assert!(state.qdd[0].abs() <= 1.0001);
    }
}

#[test]
fn model_failures_do_not_unwind_across_the_bridge() {
    for fail in [false, true] {
        let model = Constraint::tool_velocity(&[1.0], move |_, _| {
            if fail {
                panic!("model failure")
            }
            Err("unavailable".into())
        })
        .unwrap();
        let err = plan(&line(), &[model]).unwrap_err();
        assert_eq!(err.status, ReturnCode::Unknown);
        assert!(err
            .data
            .message
            .contains(if fail { "panicked" } else { "unavailable" }));
        if fail {
            assert!(err.data.message.contains("model failure"));
        }
    }
}

#[test]
fn norm_models_reject_changing_component_counts() {
    // Probe changes both within a single gridpoint and across gridpoints.
    for varying_position in [false, true] {
        let components = move |q: &[f64], derivative: &[f64]| {
            let x = if varying_position {
                q[0]
            } else {
                derivative[0]
            };
            Ok(if x == 0.0 {
                vec![0.0]
            } else {
                vec![x, 0.0, 0.0]
            })
        };
        let acceleration =
            Constraint::tool_acceleration_norm(10.0, move |q, _, a| components(q, a)).unwrap();
        let jerk = Constraint::tool_jerk_norm(20.0, move |q, _, _, j| components(q, j)).unwrap();
        for model in [acceleration, jerk] {
            let mut constraints = limits().to_vec();
            constraints.push(model);
            let err = plan(&line(), &constraints).unwrap_err();
            assert_eq!(err.status, ReturnCode::InvalidInput);
            assert!(err.data.message.contains("output size changed"), "{err}");
        }
    }
}

#[test]
fn varying_limits_and_reusable_buffers() {
    let path = line();
    assert!(Constraint::joint_velocity_varying(0, |_| Ok(vec![])).is_err());
    assert!(Constraint::joint_velocity_varying(usize::MAX, |_| Ok(vec![])).is_err());
    let limits = [
        Constraint::joint_velocity_varying(path.dof(), |s| Ok(vec![0.5 + (s - 0.5).abs()]))
            .unwrap(),
        Constraint::joint_acceleration_varying(path.dof(), |_| Ok(vec![4.0])).unwrap(),
        Constraint::joint_jerk_varying(path.dof(), |_| Ok(vec![50.0])).unwrap(),
    ];
    assert!(format!("{:?}", limits[0]).contains("order: 2"));
    assert!(format!("{:?}", limits[2]).contains("order: 3"));
    let traj = plan_with(&path, &limits, &PlanOptions::default())
        .unwrap()
        .trajectory;
    assert_eq!(traj.dof(), path.dof());
    let t = traj.time_at_path_position(0.5).unwrap();
    let [mut q, mut qd, mut qdd, mut qddd] = [[0.0; 1]; 4];
    traj.eval_derivatives_into(t, &mut q, &mut qd, &mut qdd, &mut qddd)
        .unwrap();
    close(q[0], 0.5);
    assert!(qd[0] > 0.0 && qd[0] <= 0.5001);
    for (order, state) in [q, qd, qdd, qddd].iter().enumerate() {
        close(state[0], traj.eval(t, order as i32).unwrap()[0]);
        let mut single = [0.0; 1];
        traj.eval_into(t, order as i32, &mut single).unwrap();
        close(single[0], state[0]);
    }
    assert!(traj.eval_into(t, 0, &mut []).is_err());
    assert!(traj.eval_into(t, 4, &mut q).is_err());
    assert!(traj
        .eval_derivatives_into(t, &mut [], &mut qd, &mut qdd, &mut qddd)
        .is_err());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(traj
            .eval_derivatives_into(bad, &mut q, &mut qd, &mut qdd, &mut qddd)
            .is_err());
    }

    // Real-time non-throwing variants with interval hints and invalid-input guards.
    let mut hint = 0usize;
    let mut rt_q = [0.0; 1];
    let mut rt_qd = [0.0; 1];
    let mut rt_qdd = [0.0; 1];
    let mut rt_qddd = [0.0; 1];
    for step in 0..=10 {
        let ts = traj.duration() * (step as f64 / 10.0);
        assert!(traj.try_eval_derivatives_into(
            ts,
            &mut rt_q,
            &mut rt_qd,
            &mut rt_qdd,
            &mut rt_qddd,
            Some(&mut hint),
        ));
        close(rt_q[0], traj.eval(ts, 0).unwrap()[0]);
        close(rt_qd[0], traj.eval(ts, 1).unwrap()[0]);
        let mut rt_single = [0.0; 1];
        assert!(traj.try_eval_into(ts, 0, &mut rt_single, Some(&mut hint)));
        close(rt_single[0], rt_q[0]);
    }
    let sentinel = [42.0; 1];
    let mut bad_buf = sentinel;
    assert!(!traj.try_eval_into(f64::NAN, 0, &mut bad_buf, None));
    assert_eq!(bad_buf, sentinel);
    assert!(!traj.try_eval_into(t, 4, &mut bad_buf, None));
    assert_eq!(bad_buf, sentinel);
    assert!(!traj.try_eval_derivatives_into(
        f64::INFINITY,
        &mut bad_buf,
        &mut rt_qd,
        &mut rt_qdd,
        &mut rt_qddd,
        None,
    ));
    assert_eq!(bad_buf, sentinel);
    assert_eq!(vegam::Diagnostics::default().time_scaling, 1.0);
}

#[test]
fn types_are_send_and_sync_across_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Path>();
    assert_send_sync::<Constraint>();
    assert_send_sync::<Trajectory>();
    assert_send_sync::<Plan>();
    assert_send_sync::<PlanError>();

    let path = Path::cubic_spline(&[[0.0, 0.0], [1.0, 0.5], [0.5, 1.2]]).unwrap();
    let constraints = [
        Constraint::joint_velocity_varying(path.dof(), |s| Ok(vec![1.0 + s; 2])).unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[40.0; 2]).unwrap(),
        Constraint::joint_torque(&[10.0; 2], |_, _, a| Ok(a.to_vec())).unwrap(),
    ];
    let opts = PlanOptions {
        intervals: 40,
        ..Default::default()
    };
    let expected = plan_with(&path, &constraints, &opts).unwrap().trajectory;

    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let result = plan_with(&path, &constraints, &opts)?;
                    Ok::<Trajectory, PlanError>(result.trajectory)
                })
            })
            .collect();
        for handle in handles {
            let traj = handle.join().unwrap().unwrap();
            close(traj.duration(), expected.duration());
            assert_eq!(traj.dof(), path.dof());
        }
    });
}

#[test]
fn cartesian_and_torque_rate_models_use_the_right_derivatives() {
    let path = Path::cubic_spline(&[[0.0, 0.0], [1.0, 0.5]]).unwrap();
    let models = [
        Constraint::tool_velocity(&[2.0; 2], |_, v| Ok(v.to_vec())).unwrap(),
        Constraint::tool_acceleration(&[5.0; 2], |_, _, a| Ok(a.to_vec())).unwrap(),
        Constraint::tool_acceleration_norm(6.0, |_, _, a| Ok(a.to_vec())).unwrap(),
        Constraint::tool_jerk(&[30.0; 2], |_, _, _, j| Ok(j.to_vec())).unwrap(),
        Constraint::tool_jerk_norm(32.0, |_, _, _, j| Ok(j.to_vec())).unwrap(),
        Constraint::joint_torque_rate(&[20.0; 2], |_, _, _, j| Ok(j.to_vec())).unwrap(),
    ];
    let result = plan(&path, &models).unwrap();
    assert!(result.data.limits_satisfied);
    assert!(!result.data.path_accelerations.is_empty());
    let samples = result.trajectory.sample_at_cycle(0.004).unwrap();
    assert!(samples.iter().all(|s| s.qddd[0].abs() <= 20.1));
}

#[test]
fn enums_support_exhaustive_matching() {
    let bc_name = |bc| match bc {
        BoundaryCond::NotAKnot => "not-a-knot",
        BoundaryCond::Clamped => "clamped",
        BoundaryCond::Natural => "natural",
    };
    let alg_name = |alg| match alg {
        Algorithm::Auto => "auto",
        Algorithm::Toppra => "toppra",
        Algorithm::Toppra3 => "toppra3",
    };
    let out_name = |out| match out {
        OutputType::Default => "default",
        OutputType::ConstAccel => "const-accel",
        OutputType::QuinticSpline => "quintic-spline",
    };
    let code_ok = |code| match code {
        ReturnCode::Ok => true,
        ReturnCode::Unknown
        | ReturnCode::FailControllable
        | ReturnCode::FailForwardPass
        | ReturnCode::Uninitialized
        | ReturnCode::FailFeasible
        | ReturnCode::FailJerkRefinement
        | ReturnCode::LimitsNotSatisfied
        | ReturnCode::TargetDuration
        | ReturnCode::InvalidInput => false,
    };
    assert_eq!(bc_name(BoundaryCond::default()), "not-a-knot");
    assert_eq!(alg_name(Algorithm::default()), "auto");
    assert_eq!(out_name(OutputType::default()), "default");
    assert!(code_ok(ReturnCode::Ok));
    assert!(!code_ok(ReturnCode::InvalidInput));
}

#[test]
fn enforcement_remedies_refine_and_slow_down() {
    // Coarse grid on a curved 2-joint spline with jerk limits exercises both
    // uniform slowdown and adaptive grid refinement.
    let path = Path::cubic_spline(&[
        [0.0, 0.0],
        [1.0, -0.5],
        [-0.4, 1.2],
        [0.8, 0.4],
        [-0.2, -0.8],
        [1.1, 0.9],
    ])
    .unwrap();
    let constraints = [
        Constraint::joint_velocity(&[2.0; 2]).unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[30.0; 2]).unwrap(),
    ];

    let slowed = plan_with(
        &path,
        &constraints,
        &PlanOptions {
            intervals: 6,
            enforcement: LimitEnforcementOptions {
                max_iterations: 1,
                grid_refinements: 0,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(slowed.data.limits_satisfied);
    assert!(slowed.data.time_scaling > 1.0);
    assert!(slowed.data.message.contains("slowed down uniformly"));

    let refined = plan_with(
        &path,
        &constraints,
        &PlanOptions {
            intervals: 6,
            enforcement: LimitEnforcementOptions {
                max_iterations: 1,
                grid_refinements: 3,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(refined.data.limits_satisfied);
    assert!(refined.data.gridpoints.len() > 7);
    assert!(refined.data.message.contains("bisected"));
}

#[test]
fn plan_options_default_matches_fast() {
    let raw = PlanOptions::default();
    let preset = PlanOptions::fast();
    assert_eq!(raw, preset);
    assert!(raw.fast_mode);
    assert_eq!(raw.enforcement.max_iterations, 5);
    close(raw.enforcement.tolerance, 5e-4);
    assert_eq!(raw.enforcement.grid_refinements, 2);
    assert_eq!(raw.enforcement.samples_per_segment, 4);
    assert_eq!(raw.toppra3.max_iterations, 50);
    close(raw.toppra3.tolerance, 1e-3);

    let strict = PlanOptions::strict();
    assert!(!strict.fast_mode);
    assert_eq!(strict.enforcement.max_iterations, 15);
    close(strict.enforcement.tolerance, 1e-4);
    assert_eq!(strict.enforcement.grid_refinements, 5);
    assert_eq!(strict.enforcement.samples_per_segment, 32);
    assert!(strict.enforcement.uniform_slowdown);
    assert_eq!(strict.toppra3.max_iterations, 80);
    close(strict.toppra3.tolerance, 1e-4);
    assert!(strict.toppra3.zero_end_acceleration);

    let result = plan(&line(), &limits()).unwrap();
    assert!(result.data.limits_satisfied);
    close(result.trajectory.duration(), 1.0);

    let explicit = plan_with(&line(), &limits(), &preset).unwrap();
    assert!(explicit.data.limits_satisfied);
    close(explicit.trajectory.duration(), 1.0);

    let strict_result = plan_with(&line(), &limits(), &strict).unwrap();
    assert!(strict_result.data.limits_satisfied);
    close(strict_result.trajectory.duration(), 1.0);

    let chained = PlanOptions::fast()
        .with_cycle_time(0.004)
        .with_intervals(80)
        .with_duration(2.0)
        .with_algorithm(Algorithm::Toppra3)
        .with_output(OutputType::QuinticSpline)
        .with_fast_mode(false);
    close(chained.cycle_time, 0.004);
    assert_eq!(chained.intervals, 80);
    close(chained.duration, 2.0);
    assert_eq!(chained.algorithm, Algorithm::Toppra3);
    assert_eq!(chained.output, OutputType::QuinticSpline);
    assert!(!chained.fast_mode);
    assert_eq!(chained.enforcement.max_iterations, 5);
    assert_eq!(chained.toppra3.max_iterations, 50);

    let strict_chained = PlanOptions::strict()
        .with_cycle_time(0.004)
        .with_fast_mode(true);
    close(strict_chained.cycle_time, 0.004);
    assert!(strict_chained.fast_mode);
    assert_eq!(strict_chained.enforcement.samples_per_segment, 32);
    assert_eq!(strict_chained.toppra3.max_iterations, 80);

    let built = PlanOptions::fast()
        .with_gridpoints(vec![0.0, 0.5, 1.0])
        .with_enforcement(LimitEnforcementOptions::default())
        .with_toppra3(vegam::Toppra3Options::default());
    assert_eq!(built.gridpoints, vec![0.0, 0.5, 1.0]);
    assert_eq!(built.enforcement, LimitEnforcementOptions::default());
    assert_eq!(built.toppra3, vegam::Toppra3Options::default());
}

#[test]
fn plan_waypoints_supports_options_duration_and_invalid_inputs() {
    let poses = [[0.0, 0.0], [1.2, -0.5], [0.2, 0.8], [1.0, 0.0]];
    let v_min = [-1.0, -1.2];
    let v_max = [2.5, 1.5];
    let a_min = [-3.0, -6.0];
    let a_max = [6.0, 3.0];
    let j = [35.0, 40.0];
    let limits = [
        Constraint::joint_velocity_bounds(&v_min, &v_max).unwrap(),
        Constraint::joint_acceleration_bounds(&a_min, &a_max).unwrap(),
        Constraint::joint_jerk(&j).unwrap(),
    ];

    let res = vegam::plan_waypoints(&poses, &limits).unwrap();
    assert!(res.data.limits_satisfied);
    assert!(!res.data.stationary);
    let wp_times = res.trajectory.waypoint_times();
    assert_eq!(wp_times.len(), poses.len());
    close(wp_times[0], 0.0);
    close(wp_times[poses.len() - 1], res.trajectory.duration());
    for (p, &t) in poses.iter().zip(&wp_times) {
        all_close(&res.trajectory.eval(t, 0).unwrap(), p);
    }
    for s in res.trajectory.sample_at_cycle(0.002).unwrap() {
        for d in 0..2 {
            assert!(s.qd[d] >= v_min[d] * (1.0 + 1e-5) && s.qd[d] <= v_max[d] * (1.0 + 1e-5));
            assert!(s.qdd[d] >= a_min[d] * (1.0 + 1e-5) && s.qdd[d] <= a_max[d] * (1.0 + 1e-5));
            assert!(s.qddd[d].abs() <= j[d] * (1.0 + 1e-5));
        }
    }

    let corner = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
    let sym = [
        Constraint::joint_velocity(&[2.0; 2]).unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[40.0; 2]).unwrap(),
    ];
    let opts = vegam::ZuegigOptions::default()
        .with_max_path_deviation(0.05)
        .with_lower_bound(vec![-0.05, -0.05])
        .with_upper_bound(vec![1.05, 1.05]);
    let bounded = vegam::plan_waypoints_with(&corner, &sym, &opts).unwrap();
    let min_dur = bounded.trajectory.duration();
    for s in bounded.trajectory.sample_at_cycle(0.002).unwrap() {
        for &q in &s.q {
            assert!((-0.05 - 1e-5..=1.05 + 1e-5).contains(&q));
        }
        let dist = |a: [f64; 2], b: [f64; 2]| {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let u = (((s.q[0] - a[0]) * dx + (s.q[1] - a[1]) * dy) / (dx * dx + dy * dy))
                .clamp(0.0, 1.0);
            (s.q[0] - (a[0] + u * dx)).hypot(s.q[1] - (a[1] + u * dy))
        };
        assert!(dist(corner[0], corner[1]).min(dist(corner[1], corner[2])) <= 0.05 + 1e-5);
    }

    let target = min_dur * 1.5;
    let timed = vegam::plan_waypoints_with(
        &corner,
        &sym,
        &opts.clone().with_duration(target).with_cycle_time(0.004),
    )
    .unwrap();
    assert!((target - 1e-12..target + 0.004 + 1e-12).contains(&timed.trajectory.duration()));
    let ticks = timed.trajectory.duration() / 0.004;
    assert!((ticks - ticks.round()).abs() < 1e-9);

    let short =
        vegam::plan_waypoints_with(&corner, &sym, &opts.with_duration(min_dur * 0.25)).unwrap_err();
    assert_eq!(short.status, ReturnCode::TargetDuration);
    close(
        short.best_attempt.unwrap().duration(),
        short.data.minimum_duration.unwrap(),
    );

    let spline = Path::cubic_spline_with(&corner, &[], BoundaryCond::Clamped).unwrap();
    let planned = plan(&spline, &sym).unwrap();
    let spline_wp_times = planned.trajectory.waypoint_times();
    assert_eq!(spline_wp_times.len(), corner.len());
    for (p, &t) in corner.iter().zip(&spline_wp_times) {
        all_close(&planned.trajectory.eval(t, 0).unwrap(), p);
    }

    let err = vegam::plan_waypoints(&corner, &sym[..2]).unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);
    assert!(err.best_attempt.is_none());

    let varying = [
        Constraint::joint_velocity_varying(2, |s| Ok(vec![1.0 + s; 2])).unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[40.0; 2]).unwrap(),
    ];
    let res_varying = vegam::plan_waypoints(&corner, &varying).unwrap();
    assert!(res_varying.trajectory.duration() > 0.0);
    assert!(res_varying.data.limits_satisfied);
    assert!(res_varying.data.max_limit_ratio.unwrap() <= 1.0005);

    let dip = [
        Constraint::joint_velocity_varying(2, |s| {
            Ok(vec![if (0.45..=0.48).contains(&s) { 0.2 } else { 2.0 }; 2])
        })
        .unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[40.0; 2]).unwrap(),
    ];
    let res_dip = vegam::plan_waypoints(&[[0.0, 0.0], [2.0, 2.0]], &dip).unwrap();
    assert!(!res_dip.data.limits_satisfied);
    assert!(res_dip.data.max_limit_ratio.unwrap() > 1.5);
    assert!((0.45..=0.48).contains(&res_dip.data.limiting_position.unwrap()));
    assert!(!res_dip.data.warnings.is_empty());

    let zero_varying = [
        Constraint::joint_velocity_varying(2, |_| Ok(vec![0.0; 2])).unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[40.0; 2]).unwrap(),
    ];
    assert_eq!(
        vegam::plan_waypoints(&corner, &zero_varying)
            .unwrap_err()
            .status,
        ReturnCode::InvalidInput
    );

    let with_tool = [
        Constraint::joint_velocity(&[2.0; 2]).unwrap(),
        Constraint::joint_acceleration(&[5.0; 2]).unwrap(),
        Constraint::joint_jerk(&[40.0; 2]).unwrap(),
        Constraint::tool_velocity(&[2.0; 2], |_, qd| Ok(qd.to_vec())).unwrap(),
    ];
    assert_eq!(
        vegam::plan_waypoints(&corner, &with_tool)
            .unwrap_err()
            .status,
        ReturnCode::InvalidInput
    );
}

#[test]
fn crate_version_matches_core() {
    assert_eq!(
        env!("CARGO_PKG_VERSION"),
        include_str!("../../VERSION").trim()
    );
}

fn jerk_limits() -> [Constraint; 3] {
    [
        Constraint::joint_velocity(&[2.0, 2.0]).unwrap(),
        Constraint::joint_acceleration(&[5.0, 5.0]).unwrap(),
        Constraint::joint_jerk(&[50.0, 50.0]).unwrap(),
    ]
}

#[test]
fn path_states_continue_a_trajectory() {
    let path = Path::cubic_spline(&[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]]).unwrap();
    let limits = jerk_limits();
    let running = plan(&path, &limits).unwrap().trajectory;
    let now = 0.4 * running.duration();
    let start = running.path_state(now).unwrap();
    assert!(start.velocity > 0.1);
    let end = PathState {
        velocity: 0.2,
        ..PathState::default()
    };
    let options = PlanOptions::fast();
    let next = plan_between(&path, &limits, &start, &end, &options)
        .unwrap()
        .trajectory;
    for order in 0..3 {
        let (a, b) = (
            next.eval(0.0, order).unwrap(),
            running.eval(now, order).unwrap(),
        );
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6));
    }
    let last = next.path_state(next.duration()).unwrap();
    assert!((last.velocity - 0.2).abs() < 1e-9 && last.position == Some(1.0));
    assert!(running.path_state(running.duration() + 1.0).is_err());

    let too_fast = PathState {
        velocity: 100.0,
        ..PathState::default()
    };
    let err = plan_between(&path, &limits, &too_fast, &end, &options).unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);
    assert!(err.data.message.contains("start"));
    let timed = options.with_duration(10.0);
    let err = plan_between(&path, &limits, &start, &end, &timed).unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);
}

#[test]
fn joint_states_continue_a_trajectory() {
    let limits = jerk_limits();
    let running = plan_waypoints(&[[0.0, 0.0], [1.0, 0.5]], &limits)
        .unwrap()
        .trajectory;
    let start = running.joint_state(0.3).unwrap();
    assert_eq!(start.position, running.eval(0.3, 0).unwrap());
    let end = JointState {
        velocity: vec![-0.3, 0.1],
        ..JointState::default()
    };
    let options = ZuegigOptions::default();
    let next = plan_waypoints_between(&[[0.2, 0.9]], &limits, &start, &end, &options)
        .unwrap()
        .trajectory;
    all_close(&next.eval(0.0, 0).unwrap(), &start.position);
    all_close(&next.eval(0.0, 1).unwrap(), &start.velocity);
    all_close(&next.eval(0.0, 2).unwrap(), &start.acceleration);
    all_close(&next.eval(next.duration(), 0).unwrap(), &[0.2, 0.9]);
    all_close(&next.eval(next.duration(), 1).unwrap(), &end.velocity);
    all_close(&next.eval(next.duration(), 2).unwrap(), &[0.0, 0.0]);
    assert!(running.joint_state(-1.0).is_err());

    let wrong_size = JointState {
        velocity: vec![1.0],
        ..JointState::default()
    };
    let err =
        plan_waypoints_between(&[[0.2, 0.9]], &limits, &start, &wrong_size, &options).unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);

    let empty_waypoints: &[[f64; 2]] = &[];
    let err = plan_waypoints_between(
        empty_waypoints,
        &limits,
        &JointState::default(),
        &JointState {
            position: vec![0.2, 0.9],
            ..JointState::default()
        },
        &options,
    )
    .unwrap_err();
    assert_eq!(err.status, ReturnCode::InvalidInput);
}
