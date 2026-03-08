# Mini CFD Experiment – Navier-Stokes + Monte Carlo Particle Simulation

This repository contains a small experimental implementation of a **2D incompressible fluid simulation** combined with **stochastic particle transport**.

The objective of this project is educational: to explore how the fundamental building blocks of Computational Fluid Dynamics (CFD) work internally when implemented from scratch.

The code demonstrates how a velocity field can be generated from the **Navier–Stokes equations**, and how **particles evolve through that flow using stochastic diffusion**, approximating simple turbulence effects.

---

## Overview

The simulation consists of three main components:

### 1. Navier–Stokes Solver
A finite-difference discretization of the **2D incompressible Navier–Stokes equations** is used to update the velocity field.

### 2. Pressure Poisson Solver
A pressure correction step is implemented using a **Jacobi iterative solver** to enforce the incompressibility constraint.

### 3. Monte Carlo Particle Transport
Particles are advected through the velocity field while also experiencing stochastic diffusion using a simple turbulence approximation:

x(t + dt) = x(t) + u(x,t) dt + √(2 νₜ dt) ξ
Where:

- `u(x,t)` is the local velocity
- `νₜ` is the eddy viscosity
- `ξ` is Gaussian noise

This produces a simple **Lagrangian particle simulation over an Eulerian flow field**.

---

## Features

- 2D incompressible flow solver
- Finite difference discretization
- Pressure Poisson solver (Jacobi iteration)
- Stochastic particle simulation
- Velocity field visualization
- Particle diffusion visualization

---

## Installation

Install required dependencies:

```bash
pip install numpy matplotlib

Run ity through python cfd.py
