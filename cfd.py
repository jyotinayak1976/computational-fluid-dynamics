import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Grid parameters
# ----------------------------

nx, ny = 100, 100              # Grid resolution
Lx, Ly = 4.0, 4.0              # Domain size
dx = Lx / nx                   # Grid spacing x
dy = Ly / ny                   # Grid spacing y
dt = 0.001                     # Time step
rho = 1.0                      # Density
nu = 0.01                      # Molecular viscosity

# ----------------------------
# Initialize fields
# ----------------------------

u_field = np.zeros((ny, nx))   # x velocity
v_field = np.zeros((ny, nx))   # y velocity
p_field = np.zeros((ny, nx))   # Pressure

def pressure_poisson(p, u, v):

    b = np.zeros_like(p)

    # Build RHS
    b[1:-1,1:-1] = rho * (
        (1/dt) *
        ((u[1:-1,2:] - u[1:-1,:-2])/(2*dx) +
         (v[2:,1:-1] - v[:-2,1:-1])/(2*dy))
    )

    # Jacobi iterations
    for _ in range(50):
        p[1:-1,1:-1] = (
            ((p[1:-1,2:] + p[1:-1,:-2]) * dy**2 +
             (p[2:,1:-1] + p[:-2,1:-1]) * dx**2 -
             b[1:-1,1:-1] * dx**2 * dy**2)
            /
            (2 * (dx**2 + dy**2))
        )

    return p

def step(u, v, p):

    un = u.copy()
    vn = v.copy()

    # Convective terms
    u[1:-1,1:-1] = (
        un[1:-1,1:-1]
        - dt * un[1:-1,1:-1] *
        (un[1:-1,1:-1] - un[1:-1,:-2]) / dx
        - dt * vn[1:-1,1:-1] *
        (un[1:-1,1:-1] - un[:-2,1:-1]) / dy
        + nu * dt *
        ((un[1:-1,2:] - 2*un[1:-1,1:-1] + un[1:-1,:-2])/dx**2)
    )

    v[1:-1,1:-1] = (
        vn[1:-1,1:-1]
        - dt * un[1:-1,1:-1] *
        (vn[1:-1,1:-1] - vn[1:-1,:-2]) / dx
        - dt * vn[1:-1,1:-1] *
        (vn[1:-1,1:-1] - vn[:-2,1:-1]) / dy
        + nu * dt *
        ((vn[2:,1:-1] - 2*vn[1:-1,1:-1] + vn[:-2,1:-1])/dy**2)
    )

    p = pressure_poisson(p, u, v)

    # Pressure correction
    u[1:-1,1:-1] -= dt/rho * (p[1:-1,2:] - p[1:-1,:-2])/(2*dx)
    v[1:-1,1:-1] -= dt/rho * (p[2:,1:-1] - p[:-2,1:-1])/(2*dy)

    return u, v, p

def simulate_particles(u, v, num_particles=200):

    particles = np.random.rand(num_particles,2)
    particles[:,0] *= Lx
    particles[:,1] *= Ly

    nu_t = 0.05

    trajectories = []

    for _ in range(1000):

        new_positions = []

        for x,y in particles:

            # periodic boundaries
            x = x % Lx
            y = y % Ly

            i = int(y/dy)
            j = int(x/dx)

            i = min(max(i,0), ny-1)
            j = min(max(j,0), nx-1)

            u_local = u[i,j]
            v_local = v[i,j]

            noise = np.sqrt(2*nu_t*dt) * np.random.randn(2)

            x_new = (x + u_local*dt + noise[0]) % Lx
            y_new = (y + v_local*dt + noise[1]) % Ly

            new_positions.append([x_new, y_new])

        particles = np.array(new_positions)
        trajectories.append(particles.copy())

    return trajectories

def main():

    global u_field, v_field, p_field

    steps = 200

    print("Starting CFD simulation...")

    for n in range(steps):
        u_field, v_field, p_field = step(u_field, v_field, p_field)

        if n % 50 == 0:
            print(f"Step {n} completed")

    print("Velocity field generated")

    print("Running Monte Carlo particle simulation...")

    trajectories = simulate_particles(u_field, v_field)

    print("Particle simulation completed")

    # Plot velocity magnitude
    speed = np.sqrt(u_field**2 + v_field**2)

    plt.figure(figsize=(6,6))
    plt.imshow(speed, origin='lower', extent=[0,Lx,0,Ly])
    plt.colorbar(label="Velocity magnitude")
    plt.title("Velocity Field")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

    # Plot particle trajectories
    plt.figure(figsize=(6,6))

    for traj in trajectories[::20]:
        plt.scatter(traj[:,0], traj[:,1], s=1)

    plt.xlim(0,Lx)
    plt.ylim(0,Ly)
    plt.title("Particle Diffusion with Turbulence")
    plt.xlabel("X")
    plt.ylabel("Y")

    plt.show()


if __name__ == "__main__":
    main()
