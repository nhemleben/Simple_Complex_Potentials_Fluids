
import numpy as np
import matplotlib.pyplot as plt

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

    Phi = np.vectorize(lambda z: complex_potential(z).real)(Z)
    Psi = np.vectorize(lambda z: complex_potential(z).imag)(Z)

    fig, ax = plt.subplots(figsize=(7, 6))
    Line_width = 0.9
    ax.contour(X, Y, Phi, levels=levels, colors='tab:blue', linewidths=Line_width)
    ax.contour(X, Y, Psi, levels=levels, colors='tab:orange', linestyles='dashed', linewidths=Line_width)

    x = np.linspace(xmin, xmax, n)
    Z_x_line = x + 1j * 0
    W_x_line = np.vectorize(complex_potential)(Z_x_line)

    y = np.linspace(ymin, ymax, n)
    Z_y_line = 0 + 1j * y
    W_y_line = np.vectorize(complex_potential)(Z_y_line)

    if plot_x_y:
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


