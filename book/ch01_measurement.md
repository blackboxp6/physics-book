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

# 1. Measurement, Units and Uncertainty

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USER/YOUR-REPO/blob/main/notebooks/ch01_measurement.ipynb)

**Textbook map:** Giancoli Ch. 1 · Young & Freedman Ch. 1 · Halliday–Resnick–Walker Ch. 1

:::{admonition} Learning goals
:class: tip
By the end you can: (i) use dimensional analysis to *discover* the form of a law,
(ii) report a measurement as value ± uncertainty, (iii) propagate uncertainty through a formula,
and (iv) fit a straight line to data and judge whether the fit is believable.
:::

Our running experiment is the simple pendulum. It is cheap, it needs a ruler and a phone stopwatch,
and it measures a fundamental constant, the acceleration of gravity $g$.

```{code-cell} ipython3
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
plt.rcParams.update({"font.size": 13, "figure.figsize": (6.5, 4)})
```

## 1.1 Intuition: what can the period depend on?

A pendulum swings back and forth. Which of these could change the time $T$ of one swing:
the mass $m$ of the bob, the string length $L$, the gravitational acceleration $g$, the starting angle?
Galileo's famous claim is that the period does not depend on mass. Dimensional analysis lets us
see why without solving any differential equation.

## 1.2 Derivation: dimensional analysis

Only quantities with the same dimensions can be added or equated. Write $[\,\cdot\,]$ for "dimensions of":

$$[T]=\mathrm{s},\qquad [L]=\mathrm{m},\qquad [m]=\mathrm{kg},\qquad [g]=\mathrm{m\,s^{-2}}.$$

Assume (small angles) the period is a power law $T = C\,L^{a}\,m^{b}\,g^{c}$ with $C$ a pure number. Matching dimensions:

$$\mathrm{s} = \mathrm{m}^{a}\,\mathrm{kg}^{b}\,\left(\mathrm{m\,s^{-2}}\right)^{c}
= \mathrm{m}^{a+c}\,\mathrm{kg}^{b}\,\mathrm{s}^{-2c}.$$

Equate exponents of each unit:

$$\mathrm{kg}:\; b=0,\qquad \mathrm{s}:\; -2c=1\Rightarrow c=-\tfrac12,\qquad \mathrm{m}:\; a+c=0\Rightarrow a=\tfrac12 .$$

$$\boxed{T = C\sqrt{\frac{L}{g}}}$$

So the mass **cannot** appear, since no combination of $m$ with the other quantities can cancel kilograms.
Dimensional analysis cannot give $C$. In the chapter on oscillations we will derive $C=2\pi$ from Newton's second law.
For now, treat it as a prediction to be tested:

$$T^{2} = \frac{4\pi^{2}}{g}\,L .$$

A plot of $T^2$ against $L$ should therefore be a straight line through the origin with slope $4\pi^2/g$.

## 1.3 Derivation: uncertainty

Every measurement has an uncertainty. We report $x = \bar x \pm \delta x$.

**Repeated measurements.** Take $N$ independent readings $x_i$ with the same spread $\sigma$.
The best estimate is the mean $\bar x = \frac1N\sum x_i$. Because variances of independent quantities add,

$$\operatorname{Var}(\bar x)=\frac{1}{N^2}\sum_{i=1}^{N}\sigma^2=\frac{\sigma^2}{N}
\;\;\Rightarrow\;\; \delta \bar x = \frac{\sigma}{\sqrt N}
\quad\text{(the standard error of the mean).}$$

We do not know $\sigma$, so we estimate it with the sample standard deviation
$s=\sqrt{\frac{1}{N-1}\sum (x_i-\bar x)^2}$. The $N-1$ appears because $\bar x$ was computed from the same data
and has already "used up" one degree of freedom.

**Propagation.** Let $f(x,y)$ depend on two independent measurements. For small errors, a first-order Taylor expansion gives

$$\delta f \approx \frac{\partial f}{\partial x}\,\delta x+\frac{\partial f}{\partial y}\,\delta y .$$

The errors are independent, so they sometimes cancel and sometimes add. Squaring and averaging, the cross term averages to zero:

$$\boxed{(\delta f)^2=\left(\frac{\partial f}{\partial x}\right)^{2}(\delta x)^2+\left(\frac{\partial f}{\partial y}\right)^{2}(\delta y)^2 }$$

For a power-law $f=x^{p}y^{q}$ this simplifies to a rule worth memorising:

$$\left(\frac{\delta f}{f}\right)^2 = p^2\left(\frac{\delta x}{x}\right)^2 + q^2\left(\frac{\delta y}{y}\right)^2 .$$

**Apply it to the pendulum.** Since $g = 4\pi^2 L\,T^{-2}$ we have $p=1$ and $q=-2$:

$$\frac{\delta g}{g}=\sqrt{\left(\frac{\delta L}{L}\right)^2+4\left(\frac{\delta T}{T}\right)^2}.$$

Note the factor of 4. A 1 % error in $T$ hurts twice as much as a 1 % error in $L$, so spend your effort on timing.

## 1.4 Worked example

:::{admonition} Example 1.1 (in the spirit of Giancoli Ch. 1 and Y&F Ch. 1)
A pendulum has length $L = 0.800 \pm 0.002$ m and period $T = 1.795 \pm 0.004$ s. Find $g$ with its uncertainty.
:::

```{code-cell} ipython3
L, dL = 0.800, 0.002
T, dT = 1.795, 0.004
g = 4*np.pi**2*L/T**2
dg = g*np.sqrt((dL/L)**2 + 4*(dT/T)**2)
print(f"g = {g:.3f} ± {dg:.3f} m/s²")
print(f"relative uncertainty: {100*dg/g:.2f} %")
```

Report $g = 9.80 \pm 0.05\ \mathrm{m/s^2}$: one or two significant figures in the uncertainty, and the value rounded to match it.

## 1.5 Simulation: Monte Carlo propagation

Calculus-based propagation is a first-order approximation. A brute-force check draws many fake experiments,
each with $L$ and $T$ randomly shifted within their uncertainties, and looks at the spread of the results.
(This is the same idea as estimating $\pi$ by throwing random darts: the precision improves like $1/\sqrt N$.)

```{code-cell} ipython3
rng = np.random.default_rng(1)

def mc_g(n):
    Ls = rng.normal(L, dL, n)
    Ts = rng.normal(T, dT, n)
    return 4*np.pi**2*Ls/Ts**2

samples = mc_g(100_000)
print(f"Monte Carlo: g = {samples.mean():.3f} ± {samples.std():.3f}")
print(f"Analytic   : g = {g:.3f} ± {dg:.3f}")

plt.hist(samples, bins=80, density=True)
plt.axvline(g, color="k", ls="--")
plt.xlabel("g (m/s²)"); plt.ylabel("probability density")
plt.title("Distribution of g from 100 000 virtual experiments")
plt.show()
```

How does the *estimate of the mean* improve with the number of samples?

```{code-cell} ipython3
Ns = np.logspace(1, 5, 9).astype(int)
err = [abs(mc_g(n).mean() - g) for n in Ns]
plt.loglog(Ns, err, "o-", label="|mean − g|")
plt.loglog(Ns, 0.05/np.sqrt(Ns), "--", label=r"$\sigma/\sqrt{N}$")
plt.xlabel("N"); plt.ylabel("error"); plt.legend(); plt.show()
```

## 1.6 Experimental data analysis

The file `data/pendulum.csv` contains stopwatch times for **10 oscillations** at eleven string lengths, five trials each
(sample data generated by `tools/make_data.py`; replace it with your own lab data). Timing 10 swings and dividing by 10
reduces the effect of reaction time by a factor of 10.

```{code-cell} ipython3
try:
    raw = pd.read_csv("data/pendulum.csv")
except FileNotFoundError:   # running in Colab
    raw = pd.read_csv("https://raw.githubusercontent.com/YOUR-USER/YOUR-REPO/main/book/data/pendulum.csv")
raw.head()
```

**Step 1: one period and one uncertainty per length.** For each $L$, the mean of five trials gives $T$ and the standard error gives $\delta T$.

```{code-cell} ipython3
grp = raw.groupby("L_m")["t10_s"]
tab = pd.DataFrame({
    "T":  grp.mean()/10,
    "dT": grp.std(ddof=1)/np.sqrt(grp.count())/10,
}).reset_index().rename(columns={"L_m": "L"})
dL_ruler = 0.002                                  # ruler reading uncertainty (m)

# Linearise: y = T^2. Propagation with f = T^2 gives δ(T²) = 2 T δT.
tab["y"]  = tab["T"]**2
tab["dy"] = 2*tab["T"]*tab["dT"]
tab.round(4)
```

**Step 2: weighted straight-line fit** $y = aL + b$. Theory says $b=0$, so a non-zero intercept signals a systematic error
(for example, measuring $L$ to the top of the bob instead of its centre).

```{code-cell} ipython3
def line(L, a, b):
    return a*L + b

popt, pcov = curve_fit(line, tab["L"], tab["y"], sigma=tab["dy"], absolute_sigma=True)
a, b = popt
da, db = np.sqrt(np.diag(pcov))

resid = tab["y"] - line(tab["L"], *popt)
chi2 = np.sum((resid/tab["dy"])**2)
dof = len(tab) - 2
print(f"slope a     = {a:.4f} ± {da:.4f} s²/m")
print(f"intercept b = {b:.4f} ± {db:.4f} s²   (theory: 0)")
print(f"reduced chi² = {chi2/dof:.2f}  (≈1 means a good fit)")

g_fit = 4*np.pi**2/a
dg_fit = g_fit*da/a
print(f"g = {g_fit:.3f} ± {dg_fit:.3f} m/s²")
```

**Step 3: always plot the residuals.**

```{code-cell} ipython3
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
Lfine = np.linspace(0, 1.25, 100)
ax1.errorbar(tab["L"], tab["y"], yerr=tab["dy"], fmt="o", capsize=3, label="data")
ax1.plot(Lfine, line(Lfine, *popt), label="weighted fit")
ax1.set_ylabel(r"$T^2$ (s$^2$)"); ax1.legend()
ax2.errorbar(tab["L"], resid, yerr=tab["dy"], fmt="o", capsize=3)
ax2.axhline(0, color="k", lw=1)
ax2.set_xlabel("L (m)"); ax2.set_ylabel("residual")
plt.tight_layout(); plt.show()
```

:::{admonition} How to read the result
:class: note
* **Reduced $\chi^2\approx 1$** means the scatter matches the error bars. Much larger than 1 means underestimated errors or the wrong model. Much smaller than 1 means overestimated errors.
* **Residuals** should scatter randomly around zero. A curve or trend means a systematic effect.
* **Intercept** consistent with zero supports $T\propto\sqrt{L}$, the dimensional-analysis prediction.
* Compare $g$ with the accepted local value in standard errors: $|g_\text{fit}-g_\text{accepted}|/\delta g$. Within about 2 is consistent.
:::

## 1.7 Exercises

:::{admonition} Exercise 1.1 (dimensional analysis)
:class: dropdown
A drop of liquid oscillates under surface tension $\gamma$ (units N/m). Using density $\rho$, radius $r$ and $\gamma$,
find how the oscillation frequency scales. *(Hint: repeat §1.2 with three unknown exponents.)*
:::

:::{admonition} Exercise 1.2 (propagation)
:class: dropdown
The volume of a cylinder is $V=\pi r^2 h$. If $r=2.50\pm0.02$ cm and $h=10.00\pm0.05$ cm, find $V\pm\delta V$.
Which measurement should you improve first?
:::

:::{admonition} Exercise 1.3 (data analysis)
:class: dropdown
Repeat §1.6 forcing the intercept $b=0$. Does $g$ change? Then deliberately add 1.5 cm to every $L$ in the data,
as if you had measured to the top of the bob, and see what happens to $b$ and to $\chi^2$.
:::

:::{admonition} Exercise 1.4 (simulation)
:class: dropdown
In §1.5, make the uncertainty in $T$ ten times smaller. Which input now dominates $\delta g$? Verify with both methods.
:::

## References

* Giancoli, *Physics: Principles with Applications*, ch. 1 (measurement, significant figures, dimensional analysis).
* Young & Freedman, *University Physics*, ch. 1 (units, uncertainty and significant figures).
* Halliday, Resnick & Walker, *Fundamentals of Physics*, ch. 1 (measurement).
* J. R. Taylor, *An Introduction to Error Analysis* (the standard reference on §1.3 and §1.6).
