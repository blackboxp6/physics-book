"""Generate the sample datasets used in the chapters (seeded, reproducible).
Replace these CSVs with your own lab data any time; the chapters read the same columns."""
import numpy as np, pandas as pd
rng = np.random.default_rng(246)
G_TRUE = 9.78  # m/s^2, hidden "truth" used only to simulate the data

# Chapter 1: pendulum. Time 10 oscillations, 5 trials per length.
rows = []
for L in np.arange(0.20, 1.21, 0.10):
    T = 2*np.pi*np.sqrt(L/G_TRUE)
    for trial in range(1, 6):
        rows.append((round(L, 3), trial, round(10*T + rng.normal(0, 0.12), 2)))
pd.DataFrame(rows, columns=["L_m", "trial", "t10_s"]).to_csv("book/data/pendulum.csv", index=False)

# Chapter 2: ball dropped from rest, tracked frame-by-frame in video at 30 fps.
t = np.arange(0, 21)/30
y = 0.5*G_TRUE*t**2 + rng.normal(0, 0.01, t.size)   # metres below release point
pd.DataFrame({"frame": np.arange(t.size), "t_s": t.round(4), "y_m": y.round(4)}).to_csv(
    "book/data/freefall.csv", index=False)
