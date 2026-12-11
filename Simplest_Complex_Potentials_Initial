#!/usr/bin/env python3
"""Complex potential flow around an object described by boundary points.

The boundary points are mapped from the unit circle using a fitted Laurent
series.  The returned object is callable, so it can be used as a numerical
complex-potential function, and ``complex_velocity`` provides d(Omega)/dz.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from numpy.typing import ArrayLike, NDArray


ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class ConformalCircleMap:
    """Finite Laurent map z = center + a_1*zeta + sum(a_n/zeta**n)."""

    center: complex
    forward_coefficient: complex
    inverse_coefficients: ComplexArray

    @classmethod
    def fit(cls, points: ArrayLike, modes: int = 12) -> ConformalCircleMap:
        """Fit an exterior circle map to ordered object boundary points."""
        boundary = np.asarray(points, dtype=float)
        if boundary.ndim != 2 or boundary.shape[1] != 2:
            raise ValueError("points must have shape (number_of_points, 2)")
        if len(boundary) < 3:
            raise ValueError("at least three boundary points are required")
        if not np.all(np.isfinite(boundary)):
            raise ValueError("all boundary coordinates must be finite")
        if modes < 1:
            raise ValueError("modes must be at least 1")

        if np.allclose(boundary[0], boundary[-1]):
            boundary = boundary[:-1]
        if len(np.unique(boundary, axis=0)) != len(boundary):
            raise ValueError("boundary points must not contain duplicates")

        maximum_modes = (len(boundary) - 2) // 2
        if maximum_modes < 1:
            raise ValueError("at least four distinct boundary points are required")
        modes = min(modes, maximum_modes)

        z_points = boundary[:, 0] + 1j * boundary[:, 1]
        theta = np.linspace(0.0, 2.0 * np.pi, len(z_points), endpoint=False)
        zeta = np.exp(1j * theta)
        basis = np.column_stack(
            [np.ones_like(zeta), zeta]
            + [zeta ** (-power) for power in range(1, modes + 1)]
        )
        coefficients, _, _, _ = np.linalg.lstsq(basis, z_points, rcond=None)
        forward_coefficient = coefficients[1]
        if abs(forward_coefficient) <= np.finfo(float).eps:
            raise ValueError("boundary points do not define a non-degenerate map")

        return cls(
            center=coefficients[0],
            forward_coefficient=forward_coefficient,
            inverse_coefficients=np.asarray(coefficients[2:], dtype=np.complex128),
        )

    def map(self, zeta: ArrayLike) -> complex | ComplexArray:
        """Map a point zeta from the circle plane to the physical plane."""
        zeta_array = np.asarray(zeta, dtype=np.complex128)
        result = self.center + self.forward_coefficient * zeta_array
        for power, coefficient in enumerate(self.inverse_coefficients, start=1):
            result = result + coefficient * zeta_array ** (-power)
        return result.item() if result.ndim == 0 else result

    def derivative(self, zeta: ArrayLike) -> complex | ComplexArray:
        """Evaluate dz/dzeta."""
        zeta_array = np.asarray(zeta, dtype=np.complex128)
        result = np.full_like(zeta_array, self.forward_coefficient)
        for power, coefficient in enumerate(self.inverse_coefficients, start=1):
            result = result - power * coefficient * zeta_array ** (-power - 1)
        return result.item() if result.ndim == 0 else result

    def inverse(
        self,
        z: complex,
        *,
        initial_guesses: int = 12,
        max_iterations: int = 50,
    ) -> complex:
        """Invert the map for a point in the exterior of the object."""
        linear_guess = (z - self.center) / self.forward_coefficient
        angles = np.linspace(
            0.0, 2.0 * np.pi, initial_guesses, endpoint=False
        )
        seeds = [linear_guess, *np.exp(1j * angles)]
        best: tuple[float, complex] | None = None

        for seed in seeds:
            zeta = complex(seed)
            if abs(zeta) < 1.0:
                zeta /= max(abs(zeta), np.finfo(float).eps)

            for _ in range(max_iterations):
                mapped_value = np.asarray(self.map(zeta)).item()
                residual = complex(mapped_value) - z
                derivative = complex(np.asarray(self.derivative(zeta)).item())
                if abs(derivative) <= np.finfo(float).eps:
                    break
                step = residual / derivative
                zeta -= step
                if abs(step) <= 1e-12 * (1.0 + abs(zeta)):
                    break

            final_value = complex(np.asarray(self.map(zeta)).item())
            error = float(abs(final_value - z))
            if error <= 1e-9 * (1.0 + abs(z)) and abs(zeta) >= 1.0 - 1e-8:
                if best is None or error < best[0]:
                    best = (error, zeta)

        if best is None:
            raise ValueError(
                f"Could not find an exterior inverse-map solution for z={z!r}"
            )
        return best[1]


class MappedComplexFlow:
    """Callable complex potential for uniform flow around a mapped circle."""

    def __init__(
        self,
        circle_map: ConformalCircleMap,
        speed: float,
        angle: float,
        circulation: float,
    ) -> None:
        if speed < 0.0:
            raise ValueError("speed must be non-negative")
        self.circle_map = circle_map
        self.speed = float(speed)
        self.angle = float(angle)
        self.circulation = float(circulation)
        self._circle_flow_coefficient = (
            speed
            * circle_map.forward_coefficient
            * np.exp(-1j * angle)
        )

    def potential_on_circle_plane(self, zeta: ArrayLike) -> complex | ComplexArray:
        """Evaluate the complex potential at a circle-plane coordinate."""
        zeta_array = np.asarray(zeta, dtype=np.complex128)
        coefficient = self._circle_flow_coefficient
        result = (
            coefficient * zeta_array
            + np.conjugate(coefficient) / zeta_array
            - 1j * self.circulation * np.log(zeta_array) / (2.0 * np.pi)
        )
        return result.item() if result.ndim == 0 else result

    def __call__(self, z: ArrayLike) -> complex | ComplexArray:
        """Evaluate Omega(z), accepting a scalar or an array."""
        z_array = np.asarray(z, dtype=np.complex128)
        if z_array.ndim == 0:
            return self.potential_on_circle_plane(
                self.circle_map.inverse(complex(z_array))
            )
        return np.asarray(
            [self.__call__(point) for point in z_array.flat],
            dtype=np.complex128,
        ).reshape(z_array.shape)

    def complex_velocity(self, z: ArrayLike) -> complex | ComplexArray:
        """Evaluate d(Omega)/dz, whose real/imaginary parts are u and -v."""
        z_array = np.asarray(z, dtype=np.complex128)
        if z_array.ndim == 0:
            zeta = self.circle_map.inverse(complex(z_array))
            coefficient = self._circle_flow_coefficient
            potential_derivative = (
                coefficient
                - np.conjugate(coefficient) / zeta**2
                - 1j * self.circulation / (2.0 * np.pi * zeta)
            )
            map_derivative = self.circle_map.derivative(zeta)
            if abs(map_derivative) <= np.finfo(float).eps:
                raise ValueError(
                    f"The conformal map is singular near z={complex(z_array)!r}"
                )
            return potential_derivative / map_derivative
        return np.asarray(
            [self.complex_velocity(point) for point in z_array.flat],
            dtype=np.complex128,
        ).reshape(z_array.shape)


def create_complex_potential(
    points: ArrayLike,
    speed: float = 1.0,
    angle: float = 0.0,
    circulation: float = 0.0,
    modes: int = 12,
) -> MappedComplexFlow:
    """Create a complex potential function from ordered boundary points.

    Args:
        points: Ordered ``(x, y)`` samples around the object.  The first point
            is not required to be repeated at the end.
        speed: Uniform-flow speed at infinity.
        angle: Uniform-flow angle at infinity, in radians.
        circulation: Net circulation, positive according to a counter-clockwise
            contour in the complex-potential convention used by this module.
        modes: Number of inverse Laurent terms used to approximate the shape.

    Returns:
        A callable ``MappedComplexFlow``.  Call it with scalar or array ``z``.
        Its ``complex_velocity`` method returns d(Omega)/dz.
    """
    circle_map = ConformalCircleMap.fit(points, modes=modes)
    return MappedComplexFlow(circle_map, speed, angle, circulation)


def _load_points(path: str) -> NDArray[np.float64]:
    file_path = Path(path)
    if file_path.suffix.lower() == ".json":
        return np.asarray(
            json.loads(file_path.read_text(encoding="utf-8")), dtype=float
        )
    return np.loadtxt(file_path, delimiter=",", dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "points_file",
        help="CSV or JSON file containing ordered (x, y) boundary points",
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--angle-degrees",
        type=float,
        default=0.0,
        help="uniform-flow angle at infinity",
    )
    parser.add_argument("--circulation", type=float, default=0.0)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument(
        "--evaluate",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="optionally evaluate the potential and velocity at x + i*y",
    )
    arguments = parser.parse_args()

    potential = create_complex_potential(
        _load_points(arguments.points_file),
        speed=arguments.speed,
        angle=np.deg2rad(arguments.angle_degrees),
        circulation=arguments.circulation,
        modes=arguments.modes,
    )

    if arguments.evaluate is None:
        print("Created complex potential function.")
        print(
            "Import create_complex_potential(...) to call it as Omega(z); "
            "use Omega.complex_velocity(z) for d(Omega)/dz."
        )
        return

    z = complex(*arguments.evaluate)
    print(f"Omega({z}) = {potential(z)}")
    print(f"dOmega/dz({z}) = {potential.complex_velocity(z)}")


if __name__ == "__main__":
    main()