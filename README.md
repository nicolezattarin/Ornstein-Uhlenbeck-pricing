## Background: Langevin and Fokker–Planck equations

### What is a Langevin equation?
A **Langevin equation** describes the dynamics of a system subject to both deterministic forces and random fluctuations.  
It is written as a **stochastic differential equation (SDE)** of the form

$$
\frac{dX_t}{dt} = F(X_t) + G(X_t)\,\xi(t),
$$

where:
- $F(X_t)$ is the deterministic drift (e.g. forces from a potential),
- $G(X_t)$ sets the noise amplitude,
- $\xi(t)$ is Gaussian white noise with

  $$
  \langle \xi(t)\rangle = 0,
  \quad
  \langle \xi(t)\xi(s)\rangle = \delta(t-s).
  $$

Physically, a Langevin equation models a **particle experiencing friction, deterministic forces, and random thermal kicks** from its environment.  
It describes **individual trajectories** in phase space.

---

### What is a Fokker–Planck equation?
A **Fokker–Planck equation (FPE)** describes how the **probability density** of a stochastic process evolves over time.  
For an SDE of the form

$$
dX_t = a(X_t)\,dt + b(X_t)\,dW_t,
$$

the probability density $p(x,t)$ satisfies

$$
\frac{\partial p(x,t)}{\partial t}
= -\frac{\partial}{\partial x}\!\big[a(x)p(x,t)\big]
+ \frac12\,\frac{\partial^2}{\partial x^2}\!\big[b(x)^2 p(x,t)\big].
$$

- The **first term** represents **drift** (deterministic flow).  
- The **second term** represents **diffusion** (spreading due to noise).  

Physically, the Fokker–Planck equation tells you **how an ensemble of particles spreads out in state space over time**, rather than describing one single trajectory.  
For systems in equilibrium, its stationary solution is often the **Boltzmann distribution**:

$$
p_\mathrm{eq}(x) \propto e^{-U(x)/k_B T},
$$

where $U(x)$ is the potential energy.

---

**Comparison:**  
- The **Langevin equation** is trajectory-based (microscopic viewpoint)$\rightarrow$  describes how a single particle moves, including random fluctuations.
- The **Fokker–Planck equation** is density-based (statistical viewpoint) $\rightarrow$ describes how a cloud of many such particles spreads over time.

Every solution of the Langevin equation contributes to the probability density in the Fokker–Planck description.

Conversely, if you know the probability density from the Fokker–Planck equation, you can sample trajectories consistent with that density via the Langevin equation.


---

## Ornstein–Uhlenbeck (OU) as a Langevin equation in a harmonic potential

### Physical description
The Ornstein–Uhlenbeck (OU) process describes **stochastic motion under a linear restoring force**.  
It can be visualized as a **microscopic particle buffeted by thermal collisions** (random kicks)  
while simultaneously being **pulled back toward an equilibrium position** by a spring-like potential.  
Examples include a **colloidal bead in an optical trap**, or the **thermal vibration of atoms in a crystal lattice**.

#### Key physical ingredients
- **Thermal noise** from the surrounding fluid drives irregular motion (diffusion).  
- **Viscous damping** from the fluid resists rapid motion, converting kinetic energy into heat.  
- **A harmonic restoring force** steadily pulls the particle toward the origin.  

Unlike free Brownian motion, which wanders indefinitely, the OU process fluctuates **around a stable mean position**.  
Its dynamics exhibit **exponentially decaying correlations** — the particle “forgets” its initial state on a characteristic relaxation time  

$$
\tau = \frac{\gamma}{k},
$$  

where $\gamma$ is the friction coefficient and $k$ is the spring stiffness.  

At long times, the motion reaches **thermal equilibrium**, described by a stationary Gaussian distribution.  
The width of these equilibrium fluctuations is set by the **thermal energy** $k_B T$:  
$$
\mathrm{Var}(x) = \frac{k_B T}{k}.
$$

In short: the OU process is **diffusion restrained by a spring** — a balance of randomness, dissipation, and restoring forces.


---

## 1. Setup and notation

Let $x(t)\in\mathbb{R}$ be the coordinate of a particle in a harmonic potential $U(x)=\tfrac12 k x^2$.  
- $m$ = mass, $\gamma>0$ = friction coefficient, $T$ = temperature.  
- $W_t$ = standard Wiener process.  

---

### 2. Underdamped Langevin equation (second order)

$$
m\,\ddot x(t) = -\gamma \dot x(t) - k x(t) + \sqrt{2\gamma k_B T}\,\xi(t),
$$

with $\xi(t)=dW_t/dt$ (formal white noise).

As a first-order system:

$$
\begin{cases}
dq(t) = v(t)\,dt, \\
m\,dv(t) = -\gamma v(t)\,dt - k q(t)\,dt + \sqrt{2\gamma k_B T}\,dW_t .
\end{cases}
$$

The invariant distribution is Maxwell–Boltzmann:

$$
\pi(q,v) \propto \exp\!\Big(-\tfrac{1}{k_B T}\big(\tfrac12 m v^2 + \tfrac12 k q^2\big)\Big).
$$

---

### 3. Overdamped limit — the Ornstein–Uhlenbeck process

When inertia is negligible ($m\to0$):

$$
dx_t = -\lambda x_t\,dt + \sigma\,dW_t,
$$

where $\lambda=\tfrac{k}{\gamma},\quad \sigma=\sqrt{\tfrac{2k_B T}{\gamma}}.$

This is the **OU process**, linear with additive noise.

---

### 4. Solution and properties

$$
x_t = e^{-\lambda t} x_0 + \sigma\int_0^t e^{-\lambda (t-s)}\,dW_s .
$$

- Mean: $\mathbb{E}[x_t] = e^{-\lambda t} x_0$.  
- Variance: $\operatorname{Var}(x_t) = \frac{k_B T}{k}(1-e^{-2\lambda t})$.  
- Stationary law: $x_t\sim\mathcal{N}(0,k_B T/k)$.  
- Autocovariance: $\operatorname{Cov}(x_s,x_t)=\frac{k_B T}{k}e^{-\lambda|t-s|}$.

---

### 5. Fokker–Planck equation

The density $p(x,t)$ satisfies

$$
\partial_t p = \lambda\,\partial_x(x p) + \tfrac12\sigma^2 \partial_{xx}^2 p.
$$

Stationary solution:

$$
\pi(x)=\sqrt{\frac{k}{2\pi k_B T}}\exp\!\Big(-\frac{k x^2}{2k_B T}\Big).
$$

---

### 6. Physical meaning of parameters

- $\gamma$: strength of viscous damping (how strongly the environment resists motion).  
- $k$: stiffness of the harmonic potential (how strongly it pulls back).  
- $T$: temperature of the bath (sets fluctuation strength via $k_B T$).  
- $\lambda=\gamma/k$: relaxation time scale (inverse of correlation decay).  

**Fluctuation–dissipation relation:**  
Noise amplitude and damping are linked by equilibrium thermodynamics:  
$\sigma^2 = 2 k_B T / \gamma.$

---

The OU process is the overdamped Langevin equation in a harmonic potential.  
It describes **thermal fluctuations about equilibrium**, with an **exponential memory** and a **Gaussian stationary state** determined by the thermal energy and trap stiffness.
