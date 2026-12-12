
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, cast


def calculate_total_forces(
    points,
    potential_field,
    density=1.0,
    samples_per_edge=16,
    surface_offset=1e-5,
    freestream_angle=None,
):
    """Integrate pressure on a polygon and return total drag and lift.

    The force is per unit span.  The supplied potential field may be a
    ``MappedComplexFlow`` (with ``complex_velocity``) or any callable complex
    potential; the latter is differentiated numerically.

    Args:
        points: Ordered ``(x, y)`` polygon vertices.
        potential_field: Complex potential callable or flow object.
        density: Fluid density.
        samples_per_edge: Gauss-Legendre pressure samples on each edge.
        surface_offset: Outward distance as a fraction of polygon scale.
        freestream_angle: Drag/lift reference angle in radians. If omitted,
            ``potential_field.angle`` is used when available, otherwise zero.

    Returns:
        A ``(drag, lift)`` tuple. Positive lift is to the left of the
        freestream direction.
    """
    boundary = np.asarray(points, dtype=float)
    if boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 3:
        raise ValueError("points must contain at least three (x, y) vertices")
    if not np.all(np.isfinite(boundary)):
        raise ValueError("all polygon coordinates must be finite")
    if density <= 0.0:
        raise ValueError("density must be positive")
    if samples_per_edge < 1:
        raise ValueError("samples_per_edge must be at least 1")
    if surface_offset < 0.0:
        raise ValueError("surface_offset cannot be negative")
    if np.allclose(boundary[0], boundary[-1]):
        boundary = boundary[:-1]

    polygon_scale = max(np.ptp(boundary[:, 0]), np.ptp(boundary[:, 1]))
    if polygon_scale <= np.finfo(float).eps:
        raise ValueError("polygon dimensions must be non-zero")
    offset_distance = surface_offset * polygon_scale

    signed_area = 0.5 * np.sum(
        boundary[:, 0] * np.roll(boundary[:, 1], -1)
        - np.roll(boundary[:, 0], -1) * boundary[:, 1]
    )
    if np.isclose(signed_area, 0.0):
        raise ValueError("polygon area must be non-zero")
    if signed_area < 0.0:
        boundary = boundary[::-1]

    velocity_method = getattr(potential_field, "complex_velocity", None)
    velocity_function: Callable[[complex], complex]
    if callable(velocity_method):
        velocity_function = cast(Callable[[complex], complex], velocity_method)
    else:
        if not callable(potential_field):
            raise TypeError(
                "potential_field must be callable or expose complex_velocity(z)"
            )
        potential_callable = cast(Callable[[complex], complex], potential_field)
        derivative_step = 1e-5 * polygon_scale + 1e-8

        def numerical_velocity(z):
            return (
                potential_callable(z + derivative_step)
                - potential_callable(z - derivative_step)
            ) / (2.0 * derivative_step)

        velocity_function = cast(Callable[[complex], complex], numerical_velocity)

    nodes, weights = np.polynomial.legendre.leggauss(samples_per_edge)
    total_force = np.zeros(2, dtype=float)

    for start, stop in zip(boundary, np.roll(boundary, -1, axis=0)):
        edge = stop - start
        edge_length = np.linalg.norm(edge)
        if edge_length <= np.finfo(float).eps:
            raise ValueError("polygon cannot contain a zero-length edge")

        unit_outward_normal = np.array([edge[1], -edge[0]]) / edge_length
        parameters = 0.5 * (nodes + 1.0)
        sample_xy = start + parameters[:, None] * edge
        sample_xy += offset_distance * unit_outward_normal
        sample_z = sample_xy[:, 0] + 1j * sample_xy[:, 1]
        complex_velocities = np.asarray(
            [velocity_function(z) for z in sample_z],
            dtype=np.complex128,
        )
        if not np.all(np.isfinite(complex_velocities)):
            raise ValueError("complex velocity is not finite on a polygon edge")

        speed_squared = (
            complex_velocities.real**2 + complex_velocities.imag**2
        )
        pressure_gauge = -0.5 * density * speed_squared
        edge_quadrature = (
            0.5
            * edge_length
            * np.sum(weights * pressure_gauge)
        )
        total_force -= edge_quadrature * unit_outward_normal

    if freestream_angle is None:
        freestream_angle = float(getattr(potential_field, "angle", 0.0))
    drag_direction = np.array(
        [np.cos(freestream_angle), np.sin(freestream_angle)]
    )
    lift_direction = np.array(
        [-np.sin(freestream_angle), np.cos(freestream_angle)]
    )
    drag = float(np.dot(total_force, drag_direction))
    lift = float(np.dot(total_force, lift_direction))
    return drag, lift


# Conventions
#def phi(z):
#    return complex_potential(z).real
#def psi(z):
#    return complex_potential(z).imag
#
#def u(z):
#    return d_complex_potential(z).real
#def v(z):
#    return -d_complex_potential(z).imag
#def stream_function(z):
#    return psi(z)
#
#def velocity_magnitude(z):
#    return abs(d_complex_potential(z))  
#



def plot_complex_potential(complex_potential, xmin=-2, xmax=2, ymin=-2, ymax=2, n=200, levels=30, plot_x_y=True):
    x = np.linspace(xmin, xmax, n)
    y = np.linspace(ymin, ymax, n)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    W = np.vectorize(complex_potential, otypes=[complex])(Z)
    Phi = W.real
    Psi = W.imag

    fig, ax = plt.subplots(figsize=(7, 6))
    Line_width = 0.9
    ax.contour(X, Y, Phi, levels=levels, colors='tab:blue', linewidths=Line_width)
    ax.contour(X, Y, Psi, levels=levels, colors='tab:orange', linestyles='dashed', linewidths=Line_width)

    if plot_x_y:
        Z_x_line = x + 1j * 0
        W_x_line = np.vectorize(complex_potential, otypes=[complex])(Z_x_line)
        Z_y_line = 0 + 1j * y
        W_y_line = np.vectorize(complex_potential, otypes=[complex])(Z_y_line)
        ax.plot(W_x_line.real, W_x_line.imag, color='tab:red', linewidth=Line_width, label="Image of z = x + 1j*0")
        ax.plot(W_y_line.real, W_y_line.imag, color='tab:green', linewidth=Line_width, label="Image of z = 0 + 1j*x")


    ax.set_title('Complex Potential')
    ax.set_xlabel('Re(z)')
    ax.set_ylabel('Im(z)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.2)
    return fig, ax


def plot_image_of_real_axis(complex_potential, xmin=-2, xmax=2, n=400):

    x = np.linspace(xmin, xmax, n)
    Z_line = x + 1j * 0
    W_line = np.vectorize(complex_potential)(Z_line)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(W_line.real, W_line.imag, color='tab:red', linewidth=2.2, label="Image of z = x + 1j*0")
    ax.axhline(0, color='black', linewidth=1.3)
    ax.axvline(0, color='black', linewidth=1.3)
    ax.set_title('Image of the Real Axis Under Ω(z)')
    ax.set_xlabel('Re(Ω)')
    ax.set_ylabel('Im(Ω)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.25)
    ax.legend()
    return fig, ax

def plot_phi_zero(complex_potential, xmin=-3, xmax=3, ymin=-3, ymax=3, n=500):
    import numpy as np
    import matplotlib.pyplot as plt

    x = np.linspace(xmin, xmax, n)
    y = np.linspace(ymin, ymax, n)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    W = np.vectorize(complex_potential)(Z)
    Phi = np.real(W)
    Phi = np.where(np.isfinite(Phi), Phi, np.nan)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contour(X, Y, Phi, levels=[0], colors='tab:red', linewidths=2.5)
    ax.axhline(0, color='black', linewidth=1.2)
    ax.axvline(0, color='black', linewidth=1.2)
    ax.set_title('Body Curve: $\\phi = 0$')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.2)
    return fig, ax


def plot_psi_levels(complex_potential, standard_box_size = None, xmin=-3, xmax=3, ymin=-3, ymax=3, n=500, levels=30):
    import numpy as np
    import matplotlib.pyplot as plt

    if standard_box_size is not None:
        xmin, xmax = -standard_box_size, standard_box_size
        ymin, ymax = -standard_box_size, standard_box_size

    x = np.linspace(xmin, xmax, n)
    y = np.linspace(ymin, ymax, n)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    W = np.vectorize(complex_potential)(Z)
    Psi = np.imag(W)
    Psi = np.where(np.isfinite(Psi), Psi, np.nan)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contour(X, Y, Psi, levels=levels, linestyles='solid', colors='tab:blue', linewidths=2.5)
    ax.axhline(0, color='black', linewidth=1.2)
    ax.axvline(0, color='black', linewidth=1.2)
    ax.set_title(f'Streamlines: $\\psi$, num levels = {levels}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    #ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.2)
    return fig, ax

def plot_velocity_field(d_complex_potential, standard_box_size= None, xmin=-3, xmax=3, ymin=-3, ymax=3, n=120, stride=6):

    if standard_box_size is not None:
        xmin, xmax = -standard_box_size, standard_box_size
        ymin, ymax = -standard_box_size, standard_box_size  

    x = np.linspace(xmin, xmax, n)
    y = np.linspace(ymin, ymax, n)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    Vc = np.vectorize(d_complex_potential)(Z)
    Ux = np.real(Vc)
    Vy = -np.imag(Vc)
    speed = np.hypot(Ux, Vy)

    finite = np.isfinite(Ux) & np.isfinite(Vy)
    speed = np.where(finite, speed, np.nan)
    finite_speed = speed[np.isfinite(speed)]

    fig, ax = plt.subplots(figsize=(7, 6))

    if finite_speed.size > 0:
        smin = float(np.nanmin(speed))
        smax = float(np.nanmax(speed))

        if np.isclose(smin, smax):
            eps = max(1e-6, 0.05 * abs(smax))
            levels = np.linspace(max(0.0, smin - eps), smax + eps, 25)
        else:
            levels = np.linspace(smin, smax, 25)

        cf = ax.contourf(X, Y, speed, levels=levels, cmap='viridis', alpha=0.85)
        fig.colorbar(cf, ax=ax, label='|V|')

    Xs = X[::stride, ::stride]
    Ys = Y[::stride, ::stride]
    Us = Ux[::stride, ::stride]
    Vs = Vy[::stride, ::stride]
    mask = np.isfinite(Us) & np.isfinite(Vs)
    ax.quiver(Xs[mask], Ys[mask], Us[mask], Vs[mask], color='white', pivot='mid', scale=35, width=0.003)

    ax.axhline(0, color='black', linewidth=1.2)
    ax.axvline(0, color='black', linewidth=1.2)
    ax.set_title('Fluid Velocity Field')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.2)
    return fig, ax

def plot_streamlines_with_velocity(complex_potential, d_complex_potential,
                                   standard_box_size=None, 
                                   xmin=-3, xmax=3, ymin=-3, ymax=3, 
                                   figsize=(14, 12),
                                   n=300, levels=30, stride=15):

    if standard_box_size is not None:
        xmin, xmax = -standard_box_size, standard_box_size
        ymin, ymax = -standard_box_size, standard_box_size

    x = np.linspace(xmin, xmax, n)
    y = np.linspace(ymin, ymax, n)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    W = np.vectorize(complex_potential)(Z)
    Psi = np.imag(W)

    Vc = np.vectorize(d_complex_potential)(Z)
    Ux = np.real(Vc)
    Vy = -np.imag(Vc)

    finite = np.isfinite(Psi) & np.isfinite(Ux) & np.isfinite(Vy)
    Psi_plot = np.where(finite, Psi, np.nan)
    Ux_plot = np.where(finite, Ux, np.nan)
    Vy_plot = np.where(finite, Vy, np.nan)

    fig, ax = plt.subplots(figsize=figsize)
    ax.contour(X, Y, Psi_plot, levels=levels, linestyles='solid', colors='tab:blue', linewidths=1.3)

    Xs = X[::stride, ::stride]
    Ys = Y[::stride, ::stride]
    Us = Ux_plot[::stride, ::stride]
    Vs = Vy_plot[::stride, ::stride]
    mask = np.isfinite(Us) & np.isfinite(Vs)
    ax.quiver(Xs[mask], Ys[mask], Us[mask], Vs[mask], color='tab:orange', pivot='mid', scale=40, width=0.003)

    ax.axhline(0, color='black', linewidth=1.0)
    ax.axvline(0, color='black', linewidth=1.0)
    ax.set_title('Streamlines and Velocity Vectors')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.2)
    return fig, ax


