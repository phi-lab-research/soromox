"""Independent virtual work, filter and superposition checks."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from soromox import ModelRuntime
from soromox import model as sm
from tests.cases.mechanisms import compliant_arm, filtered_flexor, uniform_rod


def check_actuation(prepare: Callable, array: Callable, host: Callable) -> None:
    """Check both reference mechanisms at rest and under imposed rates.

    Args:
        prepare: Bind two double precision worlds.
        array: Make a device array.
        host: Copy a result for reference comparisons.
    """
    arm = compliant_arm()
    drive = sm.ActuatorSpec(
        "shoulder_motor",
        transmission=sm.CoordinateTransmission(arm.joints[0].coordinate(), gear=-2.0),
        model=sm.DirectEffort(),
    )
    run = prepare(arm.with_actuators(drive).build())
    p = run.parameters()
    x = run.state(p)
    u = run.control(shoulder_motor=array([[-0.5]]))
    external = array([[0.0, 0.0], [2.0, 0.0]])
    a = run.forward_dynamics(p, x, u, external_force=external)
    expected = np.array([1.0, 3.0]) / (0.04 + 1.0 * 0.25**2 + 0.03 + 0.8 * 0.7**2)
    np.testing.assert_allclose(host(a)[:, 0], expected)
    np.testing.assert_allclose(
        host(run.inverse_dynamics(p, x, a)), [[1.0, 0.0], [3.0, 0.0]], atol=1e-12
    )
    for slope in (0.0, -0.005):
        rod = filtered_flexor()
        link = rod.root
        span = sm.Span(
            link.frame(fraction=0, offset_yz=(0.003, 0)),
            link.frame(fraction=1, offset_yz=(0.003 + 0.2 * slope, 0)),
            routing=sm.routing.PrescribedPath.linear(
                intercept_yz=(0.003, 0), slope_yz=(slope, 0)
            ),
        )
        rod = rod.with_actuators(
            replace(rod.actuators[0], transmission=sm.Tendon(span))
        )
        run = prepare(
            rod.build(
                spatial_discretization=sm.GVS.legendre(
                    order=0, strain_components=("kappa_z",)
                )
            )
        )
        p = run.parameters()
        x = run.state(p, v=array([[2.0]]), actuator_state=array([[0.0], [1.0]]))
        u = run.control(flexor=array([[1.0]]))
        column = 0.2 * (0.003 + 0.1 * slope) / np.hypot(1, slope)
        np.testing.assert_allclose(
            host(run.transmission_coordinates(p, x)), -0.2 * np.hypot(1, slope)
        )
        np.testing.assert_allclose(host(run.actuation_matrix(p, x)), column)
        np.testing.assert_allclose(host(run.transmission_rates(p, x)), 2 * column)
        np.testing.assert_allclose(
            host(run.actuation_force(p, x, u)), [[0.0], [column]]
        )
        rates = run.state_derivative(p, x, u)
        np.testing.assert_allclose(host(rates.q_dot), 2.0)
        np.testing.assert_allclose(host(rates.actuator_state_dot), [[50.0], [0.0]])
        np.testing.assert_allclose(
            host(rates.v_dot), host(run.forward_dynamics(p, x, u))
        )
        np.testing.assert_array_equal(host(x.actuator_state), [[0.0], [1.0]])


def mixed_actuators() -> sm.Model:
    """Build interleaved joint and tendon channels on a hinged rod.

    Returns:
        Two distinct motors and two drives sharing a reversed, split route.
    """
    spec = filtered_flexor()
    link = spec.root
    hinge = sm.JointSpec.revolute("hinge", axis=(0, 0, 1))
    motor = sm.ActuatorSpec(
        "motor",
        transmission=sm.CoordinateTransmission(hinge.coordinate(), gear=-2.0),
        model=sm.DirectEffort(),
        command_ranges=((-1.0, 1.0),),
    )
    offset = (0.003, 0.0)
    end, middle, start = (
        link.frame(fraction=fraction, offset_yz=offset) for fraction in (1.0, 0.6, 0.25)
    )
    routing = sm.routing.PrescribedPath.linear(intercept_yz=offset)
    route = sm.Route(
        (sm.Span(end, middle, routing=routing), sm.Span(middle, start, routing=routing))
    )
    flexor = replace(
        spec.actuators[0],
        transmission=sm.Tendon(route),
        command_ranges=((0.0, 2.0),),
        effort_ranges=((0.0, 1.0),),
    )
    brake = replace(
        motor,
        name="brake",
        transmission=sm.CoordinateTransmission(hinge.coordinate(), gear=3.0),
        command_filter=sm.FirstOrderFilter(time_constant=0.5),
    )
    assist = replace(
        flexor, name="assist", transmission=sm.Tendon(route), command_filter=None
    )
    return sm.ModelSpec(
        link, root_joint=hinge, actuators=(motor, flexor, brake, assist)
    ).build(
        spatial_discretization=sm.GVS.legendre(
            order=1, cells=2, strain_components=("kappa_z",)
        )
    )


def check_mixed_actuation(
    runtime: ModelRuntime, array: Callable, host: Callable
) -> None:
    """Verify independent channels, overlapping nodes and shared world fields.

    Args:
        runtime: Two worlds of the mixed mechanism.
        array: Create native device arrays.
        host: Read results on the host.
    """
    model = runtime.models[0]
    motor, flexor, _, _ = model.spec.actuators
    params = runtime.parameters().at[motor].set(gear=array([-2.0, 4.0]))
    params = params.at[flexor].set(time_constant=array([0.1, 0.2]))
    params = params.at[model.spec.root].set(length=array([0.2, 0.4]))
    state = runtime.state(
        params,
        q=array([[0.2, 0, 0, 0, 0]]),
        v=array([[1.0, 1.0, 2.0, 3.0, 4.0]]),
        actuator_state=array([[0.5, -0.25], [1.5, 0.25]]),
    )
    control = runtime.control(
        motor=array([[-2.0]]),
        flexor=array([[3.0], [0.5]]),
        brake=array([[-0.75]]),
        assist=array([[0.25], [-1.0]]),
    )
    # Integrals of (1, P1) over fractions [.25,.5] and [.5,1].
    moment_arm = np.array([[0.2], [0.4]]) * 0.003 * np.array([0.25, 0.125, 0.5, 0.0])
    expected = np.zeros((2, 5, 4))
    expected[:, 0, 0] = [-2.0, 4.0]
    expected[:, 0, 2] = 3.0
    expected[:, 1:, 1] = expected[:, 1:, 3] = moment_arm
    np.testing.assert_allclose(
        host(runtime.actuation_matrix(params, state)), expected, atol=1e-14
    )
    np.testing.assert_allclose(
        host(runtime.transmission_coordinates(params, state)),
        [[-0.4, -0.15, 0.6, -0.15], [0.8, -0.3, 0.6, -0.3]],
    )
    np.testing.assert_allclose(
        host(runtime.transmission_rates(params, state)),
        np.einsum("wve,v->we", expected, [1.0, 1.0, 2.0, 3.0, 4.0]),
    )
    efforts = np.array([[-1.0, 0.5, -0.25, 0.25], [-1.0, 1.0, 0.25, 0.0]])
    np.testing.assert_allclose(
        host(runtime.actuation_force(params, state, control)),
        np.einsum("wve,we->wv", expected, efforts),
        atol=1e-14,
    )
    rates = runtime.state_derivative(params, state, control)
    np.testing.assert_allclose(
        host(rates.actuator_state_dot), [[15.0, -1.0], [-5.0, -2.0]]
    )
    invalid = params.at[flexor].set(time_constant=array([0.0, 0.2]))
    force, status = runtime.actuation_force(invalid, state, control, errors="return")
    np.testing.assert_array_equal(host(status.code), [1, 0])
    assert np.isnan(host(force)[0]).all()
    # Geometry requires neither a valid filter nor a control input.
    np.testing.assert_allclose(
        host(runtime.actuation_matrix(invalid, state)), expected, atol=1e-14
    )


def check_coordinate_transmissions(
    prepare: Callable, array: Callable, host: Callable
) -> None:
    """Check mixed coordinate rows and per-world gear edits against virtual work.

    Args:
        prepare: Bind two double precision worlds.
        array: Convert inputs to native arrays.
        host: Copy output for independent checks.
    """
    rod = uniform_rod("rod", 0.2)
    hinge = sm.JointSpec.revolute("hinge", axis=(0, 0, 1))
    first = rod.strain_coordinate(component="kappa_z")
    last = rod.strain_coordinate(component="kappa_z", cell=1, mode=1)
    bend = sm.ActuatorSpec(
        "bend",
        transmission=sm.CoordinateTransmission(last, gear=-2.0, coordinate_unit="rad"),
        model=sm.DirectEffort(),
    )
    coupled = sm.ActuatorSpec(
        "coupled",
        transmission=sm.CoordinateTransmission.affine(
            coordinates=(last, hinge.coordinate(), first),
            coefficients=(0.5, -2.0, 1.5),
            bias=0.1,
            coordinate_unit="m",
        ),
        model=sm.DirectEffort(),
    )
    model = sm.ModelSpec(rod, root_joint=hinge, actuators=(bend, coupled)).build(
        spatial_discretization=sm.GVS.legendre(
            order=1, cells=2, strain_components=("kappa_z",)
        )
    )
    run = prepare(model)
    params = run.parameters().at[bend].set(gear=array([-2.0, 3.0]))
    state = run.state(
        params,
        q=array([[0.1, 0.2, 0.3, 0.4, 0.5]]),
        v=array([[0.5, 0.4, 0.3, 0.2, 0.1]]),
    )
    control = run.control(bend=array([[2.0]]), coupled=array([[4.0]]))
    np.testing.assert_allclose(
        host(run.transmission_coordinates(params, state)), [[-1.0, 0.45], [1.5, 0.45]]
    )
    rates = host(run.transmission_rates(params, state))
    np.testing.assert_allclose(rates, [[-0.2, -0.35], [0.3, -0.35]])
    expected = np.array([[-8.0, 6.0, 0.0, 0.0, -2.0], [-8.0, 6.0, 0.0, 0.0, 8.0]])
    force = host(run.actuation_force(params, state, control))
    np.testing.assert_allclose(force, expected)
    np.testing.assert_allclose(
        host(run.actuation_matrix(params, state)) @ [2.0, 4.0], expected
    )
    np.testing.assert_allclose(
        np.sum(force * host(state.v), axis=1), rates @ [2.0, 4.0]
    )
    query = run.query("forward_dynamics", wrt=("control",))
    with query.linearize(params, state, control)[1] as linear:
        response = host(linear.jvp(control=control))
    inertia = host(run.inertia_matrix(params, state))
    np.testing.assert_allclose(
        (inertia @ response[..., None])[..., 0], expected, atol=1e-8
    )


def check_transmissions(prepare: Callable, array: Callable, host: Callable) -> None:
    """Check virtual work for an affine gear and offset spatial chords.

    Args:
        prepare: Bind the mechanism.
        array: Convert inputs to native arrays.
        host: Copy output for independent checks.
    """
    tree = compliant_arm()
    chord = sm.Span(
        sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.3))), tree.links[-1].tip
    )
    targets = (
        sm.CoordinateTransmission.affine(
            coordinates=tuple(j.coordinate() for j in tree.joints),
            coefficients=(2.0, -1.0),
            bias=0.1,
        ),
        sm.Tendon(chord),
        sm.Pushrod(chord),
        sm.Chamber(chord, area=2.0e-5),
    )
    drives = tuple(
        sm.ActuatorSpec(f"d{i}", transmission=target, model=sm.DirectEffort())
        for i, target in enumerate(targets)
    )
    model = tree.with_actuators(*drives).build()
    assert model[drives[-1]].effort == slice(3, 4)
    run = prepare(model)
    p = run.parameters()
    x = run.state(p, v=array([[0.4, 0.7]]))
    u = run.control(
        **{f"d{i}": array([[value]]) for i, value in enumerate((0.5, 1.0, 1.0, 1e5))}
    )
    points = host(run.route_geometry(p, x, chord))
    np.testing.assert_allclose(
        points[0], [[0.9, 0.0, 0.3], [0.9, 0.0, 0.0]], atol=1.0e-12
    )
    effort = host(run.actuator_efforts(p, x, u))
    np.testing.assert_allclose(effort, [[0.5, 1.0, 1.0, 1.0e5]] * 2)
    np.testing.assert_allclose(
        host(run.transmission_coordinates(p, x)), [[0.1, -0.3, 0.3, 6.0e-6]] * 2
    )
    rates = host(run.transmission_rates(p, x))
    force = host(run.actuation_force(p, x, u))
    np.testing.assert_allclose(force, [[1.0, -0.5 + 0.4 * 2.0]] * 2, atol=1.0e-12)
    np.testing.assert_allclose(
        np.sum(rates * effort, axis=1), np.sum(force * host(x.v), axis=1)
    )

    rod = filtered_flexor()
    link = rod.root

    def offset(
        fraction: float, fields: tuple
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return an offset and slope in normalized span coordinates."""
        return (0.003, 0.0), (0.0, 0.0)

    for profile, slope in (
        (
            sm.routing.PrescribedPath(
                profile=sm.routing.CustomProfile(
                    name="offset",
                    version="1",
                    start_yz=(0.003, 0.0),
                    end_yz=(0.003, 0.0),
                    breakpoints=(0.3,),
                    evaluate=offset,
                )
            ),
            0.0,
        ),
        (
            sm.routing.PrescribedPath.helical(radius=0.003, turns=2.0),
            0.003 * 2 * np.pi / 0.1,
        ),
        (
            sm.routing.PrescribedPath.piecewise_linear(
                knots=(0.0, 0.25, 1.0),
                offsets_yz=((0.003, 0), (0.003, 0.002), (0.003, 0)),
            ),
            None,
        ),
        (
            sm.routing.PrescribedPath.helical(radius=0.003, pitch=0.1),
            0.003 * 2 * np.pi / 0.1,
        ),
    ):
        span = sm.Span(
            link.frame(fraction=0.0, offset_yz=(0.003, 0)),
            link.frame(fraction=1.0, offset_yz=(0.003, 0)),
            routing=profile,
        )
        spec = rod.with_actuators(
            sm.ActuatorSpec(
                "extra", transmission=sm.Pushrod(span), model=sm.DirectEffort()
            )
        )
        run = prepare(
            spec.build(
                spatial_discretization=sm.GVS.legendre(
                    order=0, strain_components=("kappa_z",)
                )
            )
        )
        params = run.parameters()
        expected = (
            np.hypot(0.05, 0.002) + np.hypot(0.15, 0.002)
            if slope is None
            else 0.2 * np.hypot(1.0, slope)
        )
        np.testing.assert_allclose(
            host(run.transmission_coordinates(params, run.state(params)))[:, 0],
            expected,
        )

        points = host(run.route_geometry(params, run.state(params), span))
        np.testing.assert_allclose(
            points[0, [0, -1]], [[0.0, 0.003, 0.0], [0.2, 0.003, 0.0]], atol=1.0e-12
        )
        if isinstance(profile.profile, sm.routing.CustomProfile):

            def curved(
                fraction: float, fields: tuple
            ) -> tuple[tuple[float, float], tuple[float, float]]:
                """Bow the middle of the route while keeping its anchors fixed."""
                return (0.003, 0.04 * fraction * (1 - fraction)), (
                    0.0,
                    0.04 * (1 - 2 * fraction),
                )

            bow = sm.routing.CustomProfile(
                name="bow",
                version="1",
                start_yz=(0.003, 0),
                end_yz=(0.003, 0),
                breakpoints=(0.3,),
                evaluate=curved,
            )
            changed = run.update_route_profile(params, span, [profile.profile, bow])
            state = run.state(changed)
            points = host(run.route_geometry(changed, state, span))
            np.testing.assert_allclose(points[0, :, 2], 0.0, atol=1e-12)
            assert np.max(points[1, :, 2]) > 0.008
            lengths = host(run.transmission_coordinates(changed, state))[:, 0]
            assert lengths[1] > lengths[0]
            np.testing.assert_allclose(lengths[0], 0.2)
        edited = params.at[link].set(length=array([0.1, 0.4]))
        if slope is not None:
            length = np.array([0.1, 0.4])
            distance = 0.2 if getattr(profile.profile, "turns", None) else length
            np.testing.assert_allclose(
                host(run.transmission_coordinates(edited, run.state(edited)))[:, 0],
                np.hypot(length, slope * distance),
            )

    # A half turn would disconnect the prescribed exit from the chord.
    inlet = link.frame(fraction=0.0, offset_yz=(0.003, 0))
    outlet = link.frame(fraction=1.0, offset_yz=(0.003, 0))
    helix = sm.Span(
        inlet,
        outlet,
        routing=sm.routing.PrescribedPath.helical(radius=0.003, pitch=0.05),
    )
    chord = sm.Span(outlet, sm.world_frame.offset(sm.Transform(xyz=(0.3, 0.003, 0))))
    drive = sm.ActuatorSpec(
        "wound",
        transmission=sm.Tendon(sm.Route((helix, chord))),
        model=sm.DirectEffort(),
    )
    run = prepare(
        rod.with_actuators(drive).build(
            spatial_discretization=sm.GVS.legendre(
                order=0, strain_components=("kappa_z",)
            )
        )
    )
    params = run.parameters().at[link].set(length=array([0.25, 0.225]))
    state = run.state(params)
    for query, args in (
        (run.route_geometry, (helix,)),
        (run.transmission_coordinates, ()),
    ):
        _, status = query(params, state, *args, errors="return")
        np.testing.assert_array_equal(host(status.code), [0, 1])
