#!/usr/bin/env python3
"""Exterior Schwarz-Christoffel flow around a polygonal object.

Ordered ``(x, y)`` vertices are mapped to the unit circle by a numerical
exterior Schwarz-Christoffel map.  The returned object is callable and
``complex_velocity`` provides d(Omega)/dz.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import least_squares


ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class SchwarzChristoffelMap:
    """Exterior unit-circle Schwarz-Christoffel map onto a polygon."""

    vertices: ComplexArray
    prevertices: ComplexArray
    exterior_turns: NDArray[np.float64]
    derivative_scale: complex
    boundary_tolerance: float

    @classmethod
    def fit(
        cls,
        points: ArrayLike,
        *,
        max_iterations: int = 1000,
        tolerance: float = 1e-9,
    ) -> SchwarzChristoffelMap:
        """Solve the Schwarz-Christoffel parameter problem for a polygon."""
        boundary = np.asarray(points, dtype=float)
        if boundary.ndim != 2 or boundary.shape[1] != 2:
            raise ValueError("points must have shape (number_of_points, 2)")
        if len(boundary) < 3:
            raise ValueError("at least three boundary points are required")
        if not np.all(np.isfinite(boundary)):
            raise ValueError("all boundary coordinates must be finite")
        if np.allclose(boundary[0], boundary[-1]):
            boundary = boundary[:-1]
        if len(np.unique(boundary, axis=0)) != len(boundary):
            raise ValueError("boundary points must not contain duplicates")
        if len(boundary) < 3:
            raise ValueError("a closed polygon requires at least three vertices")

        signed_area = 0.5 * np.sum(
            boundary[:, 0] * np.roll(boundary[:, 1], -1)
            - np.roll(boundary[:, 0], -1) * boundary[:, 1]
        )
        if abs(signed_area) <= np.finfo(float).eps:
            raise ValueError("polygon area must be non-zero")
        if signed_area < 0.0:
            boundary = np.ascontiguousarray(boundary[::-1])

        vertices = boundary[:, 0] + 1j * boundary[:, 1]
        edges = np.roll(vertices, -1) - vertices
        edge_lengths = np.abs(edges)
        if np.any(edge_lengths <= np.finfo(float).eps):
            raise ValueError("polygon vertices must not be consecutive duplicates")

        incoming = vertices - np.roll(vertices, 1)
        outgoing = np.roll(vertices, -1) - vertices
        turns = np.arctan2(
            incoming.real * outgoing.imag - incoming.imag * outgoing.real,
            incoming.real * outgoing.real + incoming.imag * outgoing.imag,
        )
        exterior_turns = turns / np.pi
        if np.any(np.less_equal(exterior_turns, -1.0)) or np.any(
            np.greater_equal(exterior_turns, 1.0)
        ):
            raise ValueError("polygon contains a degenerate interior angle")
        if not np.isclose(np.sum(exterior_turns), 2.0, atol=1e-10):
            raise ValueError("polygon must be simple and counter-clockwise")

        scale = float(max(np.ptp(boundary[:, 0]), np.ptp(boundary[:, 1])))
        if scale <= np.finfo(float).eps:
            raise ValueError("polygon dimensions must be non-zero")
        target_edges = edges / scale
        count = len(vertices)

        def prevertex_angles(log_gaps: NDArray[np.float64]) -> NDArray[np.float64]:
            logits = np.append(log_gaps, 0.0)
            logits -= np.max(logits)
            gaps = 2.0 * np.pi * np.exp(logits) / np.sum(np.exp(logits))
            return np.concatenate(([0.0], np.cumsum(gaps[:-1])))

        def side_integrals(angles: NDArray[np.float64]) -> ComplexArray:
            prevertices = np.exp(1j * angles)
            integrals = np.empty(count, dtype=np.complex128)

            def derivative_on_arc(theta: float) -> complex:
                zeta = np.exp(1j * theta)
                return cls._normalized_derivative(
                    zeta, prevertices, exterior_turns
                ) * 1j * zeta

            for index in range(count):
                start = float(angles[index])
                stop = (
                    float(angles[index + 1])
                    if index + 1 < count
                    else 2.0 * np.pi
                )
                real_part = quad(
                    lambda value: float(derivative_on_arc(value).real),
                    start,
                    stop,
                    epsabs=tolerance,
                    epsrel=tolerance,
                    limit=200,
                )[0]
                imaginary_part = quad(
                    lambda value: float(derivative_on_arc(value).imag),
                    start,
                    stop,
                    epsabs=tolerance,
                    epsrel=tolerance,
                    limit=200,
                )[0]
                integrals[index] = real_part + 1j * imaginary_part
            return integrals

        def residuals(log_gaps: NDArray[np.float64]) -> NDArray[np.float64]:
            integrals = side_integrals(prevertex_angles(log_gaps))
            denominator = float(np.vdot(integrals, integrals).real)
            if denominator <= np.finfo(float).eps:
                return np.full(2 * count, 1e6)
            derivative_scale = np.vdot(integrals, target_edges) / denominator
            difference = derivative_scale * integrals - target_edges
            return np.concatenate((difference.real, difference.imag))

        initial_gaps = edge_lengths / np.sum(edge_lengths)
        log_gaps = np.log(np.maximum(initial_gaps[:-1] / initial_gaps[-1], 1e-12))
        result = least_squares(
            residuals,
            log_gaps,
            max_nfev=max_iterations,
            xtol=tolerance,
            ftol=tolerance,
            gtol=tolerance,
        )
        if not result.success:
            raise RuntimeError(
                f"Schwarz-Christoffel parameter solve failed: {result.message}"
            )

        angles = prevertex_angles(result.x)
        integrals = side_integrals(angles)
        derivative_scale = (
            np.vdot(integrals, target_edges)
            / np.vdot(integrals, integrals).real
            * scale
        )
        vertex_error = np.abs(derivative_scale * integrals - edges)
        if float(np.max(vertex_error)) > 100.0 * tolerance * max(1.0, scale):
            raise RuntimeError(
                "Schwarz-Christoffel parameters did not reproduce the polygon "
                f"to the requested tolerance; maximum edge error is "
                f"{float(np.max(vertex_error)):.3e}"
            )

        return cls(
            vertices=np.asarray(vertices, dtype=np.complex128),
            prevertices=np.exp(1j * angles),
            exterior_turns=np.asarray(exterior_turns, dtype=float),
            derivative_scale=complex(derivative_scale),
            boundary_tolerance=tolerance,
        )

    @staticmethod
    def _normalized_derivative(
        zeta: complex,
        prevertices: ComplexArray,
        exterior_turns: NDArray[np.float64],
    ) -> complex:
        return complex(
            np.prod(
                (1.0 - prevertices / zeta) ** exterior_turns,
                dtype=np.complex128,
            )
        )

    def map(self, zeta: ArrayLike) -> complex | ComplexArray:
        zeta_array = np.asarray(zeta, dtype=np.complex128)
        if zeta_array.ndim == 0:
            return self._map_scalar(complex(zeta_array))
        return np.asarray(
            [self._map_scalar(complex(value)) for value in zeta_array.flat],
            dtype=np.complex128,
        ).reshape(zeta_array.shape)

    def _integrate_segment(self, start: complex, stop: complex) -> complex:
        direction = stop - start

        def integrand(parameter: float) -> complex:
            zeta = start + parameter * direction
            derivative = complex(np.asarray(self.derivative(zeta)).item())
            return derivative * direction

        real_part = quad(
            lambda value: float(integrand(value).real),
            0.0,
            1.0,
            epsabs=self.boundary_tolerance,
            epsrel=self.boundary_tolerance,
            limit=200,
        )[0]
        imaginary_part = quad(
            lambda value: float(integrand(value).imag),
            0.0,
            1.0,
            epsabs=self.boundary_tolerance,
            epsrel=self.boundary_tolerance,
            limit=200,
        )[0]
        return real_part + 1j * imaginary_part

    def _integrate_arc(self, radius: float, stop_angle: float) -> complex:
        def integrand(theta: float) -> complex:
            zeta = radius * np.exp(1j * theta)
            derivative = complex(np.asarray(self.derivative(zeta)).item())
            return derivative * 1j * zeta

        real_part = quad(
            lambda value: float(integrand(value).real),
            0.0,
            stop_angle,
            epsabs=self.boundary_tolerance,
            epsrel=self.boundary_tolerance,
            limit=200,
        )[0]
        imaginary_part = quad(
            lambda value: float(integrand(value).imag),
            0.0,
            stop_angle,
            epsabs=self.boundary_tolerance,
            epsrel=self.boundary_tolerance,
            limit=200,
        )[0]
        return real_part + 1j * imaginary_part

    def _map_scalar(self, zeta: complex) -> complex:
        if abs(zeta) < 1.0 - 1e-12:
            raise ValueError("Schwarz-Christoffel exterior map requires |zeta| >= 1")
        if np.isclose(zeta, self.prevertices[0]):
            return complex(self.vertices[0])

        radius = abs(zeta)
        angle = np.mod(np.angle(zeta), 2.0 * np.pi)
        detour_radius = max(1.2, 1.2 * radius)
        displacement = self._integrate_segment(1.0 + 0j, detour_radius)
        displacement += self._integrate_arc(detour_radius, angle)
        displacement += self._integrate_segment(
            detour_radius * np.exp(1j * angle), zeta
        )
        return complex(self.vertices[0] + displacement)

    def derivative(self, zeta: ArrayLike) -> complex | ComplexArray:
        """Evaluate dz/dzeta."""
        zeta_array = np.asarray(zeta, dtype=np.complex128)
        if np.any(np.abs(zeta_array) <= np.finfo(float).eps):
            raise ValueError("the Schwarz-Christoffel derivative is singular at zero")
        result = np.asarray(
            [
                self.derivative_scale
                * self._normalized_derivative(
                    complex(value), self.prevertices, self.exterior_turns
                )
                for value in zeta_array.flat
            ],
            dtype=np.complex128,
        ).reshape(zeta_array.shape)
        return result.item() if result.ndim == 0 else result

    def inverse(
        self,
        z: complex,
        *,
        initial_guesses: int = 12,
        max_iterations: int = 50,
    ) -> complex:
        """Invert the map for a point in the exterior of the object."""
        if self.contains(z):
            raise ValueError(f"z={z!r} lies inside or on the polygon")
        linear_guess = (z - self.vertices.mean()) / self.derivative_scale
        angles = np.linspace(
            0.0, 2.0 * np.pi, initial_guesses, endpoint=False
        )
        seeds = [linear_guess, *np.exp(1j * angles)]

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
                candidate = zeta - step
                if abs(candidate) < 1.0:
                    candidate = (
                        (1.0 + 1e-10) * candidate / max(
                            abs(candidate), np.finfo(float).eps
                        )
                    )
                zeta = candidate
                if abs(step) <= 1e-12 * (1.0 + abs(zeta)):
                    break

            final_value = complex(np.asarray(self.map(zeta)).item())
            error = float(abs(final_value - z))
            if error <= 1e-9 * (1.0 + abs(z)) and abs(zeta) >= 1.0 - 1e-8:
                return zeta

        raise ValueError(
            f"Could not find an exterior inverse-map solution for z={z!r}"
        )

    def contains(self, z: complex) -> bool:
        """Return whether z lies inside or on the physical polygon."""
        x = z.real
        y = z.imag
        inside = False
        for start, stop in zip(
            self.vertices, np.roll(self.vertices, -1)
        ):
            x1, y1 = start.real, start.imag
            x2, y2 = stop.real, stop.imag
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            dot = (x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)
            length_squared = (x2 - x1) ** 2 + (y2 - y1) ** 2
            if (
                abs(cross) <= 1e-12 * max(1.0, length_squared)
                and 0.0 <= dot <= length_squared
            ):
                return True
            if (y1 > y) != (y2 > y):
                intersection = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x < intersection:
                    inside = not inside
        return inside


class MappedComplexFlow:
    """Callable complex potential for uniform flow around a mapped circle."""

    def __init__(
        self,
        circle_map: SchwarzChristoffelMap,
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
            * circle_map.derivative_scale
            * np.exp(-1j * angle)
        )
        self._inverse_cache: dict[complex, complex] = {}

    def _circle_coordinate(self, z: complex) -> complex:
        coordinate = complex(z)
        cached = self._inverse_cache.get(coordinate)
        if cached is not None:
            return cached
        cached = self.circle_map.inverse(coordinate)
        if len(self._inverse_cache) >= 10000:
            self._inverse_cache.clear()
        self._inverse_cache[coordinate] = cached
        return cached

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
                self._circle_coordinate(complex(z_array))
            )
        return np.asarray(
            [self.__call__(point) for point in z_array.flat],
            dtype=np.complex128,
        ).reshape(z_array.shape)

    def complex_velocity(self, z: ArrayLike) -> complex | ComplexArray:
        """Evaluate d(Omega)/dz, whose real/imaginary parts are u and -v."""
        z_array = np.asarray(z, dtype=np.complex128)
        if z_array.ndim == 0:
            zeta = self._circle_coordinate(complex(z_array))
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
    max_iterations: int = 1000,
    tolerance: float = 1e-9,
) -> MappedComplexFlow:
    """Create a polygonal Schwarz-Christoffel complex potential.

    Args:
        points: Ordered polygon vertices as ``(x, y)`` pairs.  The first
        vertex is not required to be repeated at the end.
        speed: Uniform-flow speed at infinity.
        angle: Uniform-flow angle at infinity, in radians.
        circulation: Net circulation, positive according to a counter-clockwise
            contour in the complex-potential convention used by this module.
        max_iterations: Maximum SC parameter-problem optimizer evaluations.
        tolerance: Integration and optimizer tolerance.

    Returns:
        A callable ``MappedComplexFlow``.  Call it with scalar or array ``z``.
        Its ``complex_velocity`` method returns d(Omega)/dz.
    """
    circle_map = SchwarzChristoffelMap.fit(
        points,
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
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
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--tolerance", type=float, default=1e-9)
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
        max_iterations=arguments.max_iterations,
        tolerance=arguments.tolerance,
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