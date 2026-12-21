---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 2. Kinematics: Motion in 1D and 2D

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USER/YOUR-REPO/blob/main/notebooks/ch02_kinematics.ipynb)

**Textbook map:** Giancoli Ch. 2–3 · Young & Freedman Ch. 2–3 · Halliday–Resnick–Walker Ch. 2 and 4

:::{admonition} Learning goals
:class: tip
Define velocity and acceleration as derivatives, derive the constant-acceleration equations by integration,
derive projectile motion by treating $x$ and $y$ independently, see numerically why simple integration schemes have errors,
and extract $g$ from tracked video data.
:::

```{code-cell} ipython3
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
plt.rcParams.update({"font.size": 13, "figure.figsize": (6.5, 4)})
g = 9.80
```

## 2.1 Intuition

Kinematics *describes* motion without asking what causes it. Three ideas:

* **Velocity is the slope of the position–time graph. Acceleration is the slope of the velocity–time graph.**
* Going backwards, **displacement is the area under the $v$–$t$ graph**, and the change in velocity is the area under the $a$–$t$ graph.
* In two dimensions, perpendicular components of motion do not affect each other. A ball dropped and a ball shot horizontally from the same height land at the same time.

## 2.2 Derivation: constant acceleration

Definitions (in one dimension):

$$v=\frac{dx}{dt},\qquad a=\frac{dv}{dt}.$$

For constant $a$, integrate $dv = a\,dt$ from $t=0$ (velocity $v_0$) to $t$:

$$\int_{v_0}^{v}dv'=a\int_0^t dt' \;\Rightarrow\; \boxed{v=v_0+at}.$$

Integrate $dx = v\,dt$ with this $v(t)$:

$$\int_{x_0}^{x}dx'=\int_0^t (v_0+at')\,dt' \;\Rightarrow\; \boxed{x=x_0+v_0t+\tfrac12 at^2}.$$

To get a relation with no time, solve the first equation for $t=(v-v_0)/a$ and substitute into the second:

$$x-x_0=v_0\frac{v-v_0}{a}+\frac{a}{2}\frac{(v-v_0)^2}{a^2}
=\frac{(v-v_0)\,(2v_0+v-v_0)}{2a}
\;\Rightarrow\; \boxed{v^2=v_0^2+2a\,(x-x_0)}.$$

**Free fall** is the special case $a=-g$ (taking up as positive), with $g\approx 9.8\ \mathrm{m/s^2}$. Why Galileo found it independent of mass is explained in Chapter 3.

## 2.3 Derivation: projectile motion

Launch from the origin with speed $v_0$ at angle $\theta$ above the horizontal. With no air resistance
$a_x=0$ and $a_y=-g$, and the components never mix:

$$x=v_0\cos\theta\;t,\qquad y=v_0\sin\theta\;t-\tfrac12 gt^2 .$$

**Trajectory.** Eliminate $t=x/(v_0\cos\theta)$:

$$y=x\tan\theta-\frac{g}{2v_0^2\cos^2\theta}\,x^2 \quad(\text{a parabola}).$$

**Time of flight.** Set $y=0$ with $t\neq 0$: $\;t_f=\dfrac{2v_0\sin\theta}{g}$.

**Range.**

$$R=v_0\cos\theta\;t_f=\frac{2v_0^2\sin\theta\cos\theta}{g}=\boxed{\frac{v_0^2\sin 2\theta}{g}}.$$

Since $\sin2\theta$ is largest when $2\theta=90^\circ$, **the range is maximal at $\theta=45^\circ$**, and complementary angles ($\theta$ and $90^\circ-\theta$) give equal ranges.

**Maximum height.** At the top $v_y=0$, so $v_y^2=v_0^2\sin^2\theta-2gy=0$ gives $H=\dfrac{v_0^2\sin^2\theta}{2g}$.

## 2.4 Worked example

:::{admonition} Example 2.1 (in the spirit of Giancoli Ch. 2, Y&F Ch. 2, HRW Ch. 2)
A ball is thrown straight up at $15.0$ m/s from $2.0$ m above the ground. Find (a) the maximum height above the ground, (b) the time to hit the ground.
:::

**Solution.** (a) At the top $v=0$, so $0=v_0^2-2g\,\Delta y$ gives $\Delta y=v_0^2/2g$. (b) Solve $0=y_0+v_0t-\tfrac12gt^2$ and take the positive root.

```{code-cell} ipython3
v0, y0 = 15.0, 2.0
H = y0 + v0**2/(2*g)
t_hit = (v0 + np.sqrt(v0**2 + 2*g*y0))/g
print(f"(a) max height above ground = {H:.2f} m")
print(f"(b) time to hit the ground  = {t_hit:.2f} s")
```

*Sanity check:* the time to reach the top is $v_0/g\approx1.53$ s. Falling back through $2$ m and the
$11.5$ m rise should take a bit longer than twice that, and $3.19$ s fits.

## 2.5 Simulation

### Numerical integration and its error

Most real motion has no closed-form solution, so we step forward in small time steps $\Delta t$.
The simplest scheme is **Euler's method**: $x_{n+1}=x_n+v_n\Delta t$, $v_{n+1}=v_n+a\Delta t$.
We compare it to the exact answer for a vertical throw.

```{code-cell} ipython3
def euler_height(v0, T, dt):
    """Height after time T using explicit Euler for a = -g."""
    n = int(round(T/dt))
    y, v = 0.0, v0
    for _ in range(n):
        y += v*dt
        v += -g*dt
    return y

v0 = 20.0
T = 3.0
exact = v0*T - 0.5*g*T**2
dts = np.array([0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
errs = [abs(euler_height(v0, T, dt) - exact) for dt in dts]

slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
plt.loglog(dts, errs, "o-")
plt.xlabel("time step Δt (s)"); plt.ylabel("error in y(T) (m)")
plt.title(f"Euler error ∝ Δt^{slope:.2f}")
plt.show()
```

The slope is $\approx 1$: halving $\Delta t$ halves the error (a *first-order* method).
Better methods (Runge–Kutta, used below) give errors $\propto\Delta t^4$ or better.

### Projectile with air drag

With quadratic drag, $\vec a=-g\hat y-k\,|\vec v|\,\vec v$, where $k=\dfrac{\rho C_d A}{2m}$.
For a baseball ($\rho=1.2$, $C_d\approx0.4$, $A=0.0043\ \mathrm{m^2}$, $m=0.145$ kg) $k\approx 0.007\ \mathrm{m^{-1}}$.
Drag is already outside the closed-form derivation in §2.3, but a few lines of code handle it.

```{code-cell} ipython3
def flight(theta_deg, v0=40.0, k=0.0):
    th = np.radians(theta_deg)
    def rhs(t, s):
        x, y, vx, vy = s
        speed = np.hypot(vx, vy)
        return [vx, vy, -k*speed*vx, -g - k*speed*vy]
    hit = lambda t, s: s[1]
    hit.terminal, hit.direction = True, -1
    sol = solve_ivp(rhs, [0, 30], [0, 0, v0*np.cos(th), v0*np.sin(th)],
                    events=hit, max_step=0.01, rtol=1e-8, atol=1e-10, dense_output=True)
    return sol

k_ball = 0.5*1.2*0.4*0.0043/0.145
for kk, label in [(0.0, "no drag"), (k_ball, "with drag")]:
    sol = flight(40, k=kk)
    t = np.linspace(0, sol.t[-1], 200)
    x, y = sol.sol(t)[:2]
    plt.plot(x, y, label=f"{label}: R = {x[-1]:.1f} m")
plt.xlabel("x (m)"); plt.ylabel("y (m)"); plt.legend(); plt.ylim(bottom=0)
plt.title("θ = 40°, v₀ = 40 m/s"); plt.show()
```

Is $45^\circ$ still optimal when drag acts?

```{code-cell} ipython3
angles = np.arange(10, 81, 1)
def landing_range(a, k):
    s = flight(a, k=k)
    return s.sol(s.t[-1])[0]

R_vac  = [landing_range(a, 0.0) for a in angles]
R_drag = [landing_range(a, k_ball) for a in angles]

plt.plot(angles, R_vac, label="vacuum")
plt.plot(angles, R_drag, label="quadratic drag")
plt.xlabel("launch angle (deg)"); plt.ylabel("range (m)"); plt.legend(); plt.show()
print("best angle, vacuum:", angles[np.argmax(R_vac)], "°")
print("best angle, drag  :", angles[np.argmax(R_drag)], "°")
```

Drag steals more energy from long, high flights, so the best angle drops below $45^\circ$. This is a result the closed-form derivation cannot give you.

## 2.6 Experimental data analysis: measuring $g$ from video

`data/freefall.csv` holds the position of a ball dropped from rest, tracked frame by frame in a $30$ fps video
(for example with the free *Tracker* software). Here $y$ is measured **downward** from the release point, in metres.
Model: $y = y_0 + v_0t+\tfrac12 a t^2$. We fit all three parameters so that mistakes in the release time or the starting position don't contaminate $a$.

```{code-cell} ipython3
try:
    d = pd.read_csv("data/freefall.csv")
except FileNotFoundError:
    d = pd.read_csv("https://raw.githubusercontent.com/YOUR-USER/YOUR-REPO/main/book/data/freefall.csv")

sigma_y = 0.01   # tracking uncertainty (m): about one pixel in this setup

def model(t, y0, v0, a):
    return y0 + v0*t + 0.5*a*t**2

popt, pcov = curve_fit(model, d["t_s"], d["y_m"], sigma=np.full(len(d), sigma_y), absolute_sigma=True)
perr = np.sqrt(np.diag(pcov))
for name, val, err in zip(["y0 (m)", "v0 (m/s)", "a (m/s²)"], popt, perr):
    print(f"{name:9s} = {val:8.3f} ± {err:.3f}")

res = d["y_m"] - model(d["t_s"], *popt)
chi2 = np.sum((res/sigma_y)**2)/(len(d)-3)
print(f"reduced chi² = {chi2:.2f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax1.errorbar(d["t_s"], d["y_m"], yerr=sigma_y, fmt="o", ms=4, label="tracked")
tt = np.linspace(0, d["t_s"].max(), 200)
ax1.plot(tt, model(tt, *popt), label="fit"); ax1.set_ylabel("y (m)"); ax1.legend()
ax2.errorbar(d["t_s"], res, yerr=sigma_y, fmt="o", ms=4); ax2.axhline(0, color="k", lw=1)
ax2.set_xlabel("t (s)"); ax2.set_ylabel("residual (m)")
plt.tight_layout(); plt.show()
```

The fitted $v_0$ should be consistent with $0$ and $y_0$ with $0$, since the ball was dropped from rest at the origin. If they are not, suspect a timing offset between the video start and the release.

## 2.7 Exercises

:::{admonition} Exercise 2.1 (derivation)
:class: dropdown
Show that for constant acceleration $x-x_0=\tfrac12(v_0+v)\,t$. Interpret it as the area of a trapezoid on the $v$–$t$ graph.
:::

:::{admonition} Exercise 2.2 (projectile)
:class: dropdown
A projectile is launched from a cliff of height $h$. Derive the range as a function of $\theta$ and show that the optimal angle is *below* $45^\circ$.
Check numerically with `flight`-style code and $k=0$.
:::

:::{admonition} Exercise 2.3 (numerics)
:class: dropdown
Implement the *Euler–Cromer* update (update $v$ first, then use the new $v$ to update $x$) in §2.5.
What order of convergence do you measure?
:::

:::{admonition} Exercise 2.4 (data)
:class: dropdown
Film a falling object yourself and track it. Compare $g$ from a ball and from a crumpled sheet of paper.
When does the fit stop being a good model, and why?
:::

## References

* Giancoli, *Physics: Principles with Applications*: 1D kinematics (Ch. 2) and 2D kinematics and projectiles (Ch. 3).
* Young & Freedman, *University Physics*: motion along a straight line (Ch. 2), motion in two or three dimensions (Ch. 3).
* Halliday, Resnick & Walker, *Fundamentals of Physics*: straight-line motion (Ch. 2), motion in two and three dimensions (Ch. 4).
