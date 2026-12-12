import numpy as np

from Complex_Potential_Ploting_functions import calculate_total_forces


DENSITY = 1.2
FREESTREAM_SPEED = 2.0
CIRCULATION = 3.0


class CircleFlow:
    angle = 0.0

    def complex_velocity(self, z):
        return (
            FREESTREAM_SPEED
            - FREESTREAM_SPEED / z**2
            - 1j * CIRCULATION / (2.0 * np.pi * z)
        )


def circle_polygon(number_of_sides=96):
    angles = np.linspace(0.0, 2.0 * np.pi, number_of_sides, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def complex_potential(z):
    return (
        FREESTREAM_SPEED * z
        + FREESTREAM_SPEED / z
        - 1j * CIRCULATION * np.log(z) / (2.0 * np.pi)
    )


def test_total_forces_match_kutta_joukowski_for_complex_velocity():
    drag, lift = calculate_total_forces(
        circle_polygon(),
        CircleFlow(),
        density=DENSITY,
        samples_per_edge=20,
        surface_offset=1e-4,
    )

    expected_lift = -DENSITY * FREESTREAM_SPEED * CIRCULATION
    assert abs(drag) < 1e-3
    assert abs(lift - expected_lift) < 1e-3


def test_total_forces_accept_callable_complex_potential():
    drag, lift = calculate_total_forces(
        circle_polygon(),
        complex_potential,
        density=DENSITY,
        samples_per_edge=8,
        surface_offset=5e-4,
    )

    expected_lift = -DENSITY * FREESTREAM_SPEED * CIRCULATION
    assert abs(drag) < 0.02
    assert abs(lift - expected_lift) < 0.02
