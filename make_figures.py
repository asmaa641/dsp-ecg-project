"""
Saves into figures/:
  fig1_data1_after_step3.png   Figure 1 (first 2000 samples of Data1 after step 3)
  fig_pipeline_4panel.png      raw / derivative / squared / smoothed (report)
  fig_window_comparison.png    effect of N = 5, 31, 150 (discussion prep)
"""
import os, sys
import numpy as np
import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from processing import load_ecg, process_ecg, process_ecg_stages, FS, WIN

os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
out = lambda f: os.path.join(HERE, "figures", f)

x = load_ecg(os.path.join(HERE, "data", "Data1.txt"), 4170)
x_, y, s, z = process_ecg_stages(x, WIN)

# ---------- Figure 1 ----------
n = np.arange(2000)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(n, z[:2000], color="tab:blue", lw=1.3)
ax.set_xlabel("Sample index n")
ax.set_ylabel("Moving-average output z(n)")
ax.set_title(f"Data1: first 2000 samples after step 3 (moving average, N = {WIN})")
ax.set_xlim(0, 1999); ax.grid(alpha=0.3)
sec = ax.secondary_xaxis("top", functions=(lambda v: v / FS, lambda t: t * FS))
sec.set_xlabel("Time (s)")
fig.tight_layout(); fig.savefig(out("fig1_data1_after_step3.png"), dpi=200)

# ---------- 4-panel ----------
t = np.arange(x.size)
fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
for ax, sig, lab, c in zip(axs, (x_, y, s, z),
        ("Raw ECG x(n)", "Derivative y(n)", "Squared s(n) = y(n)$^2$",
         f"Moving average z(n), N = {WIN}"),
        ("k", "tab:green", "tab:orange", "tab:blue")):
    ax.plot(t, sig, color=c, lw=0.9); ax.set_ylabel(lab, fontsize=9); ax.grid(alpha=0.3)
axs[0].set_title("Data1: processing pipeline (steps 1 to 3)")
axs[-1].set_xlabel("Sample index n (fs = 512 Hz)")
axs[-1].set_xlim(0, x.size - 1)
fig.tight_layout(); fig.savefig(out("fig_pipeline_4panel.png"), dpi=200)

# ---------- window comparison ----------
fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, N in zip(axs, (5, 31, 150)):
    ax.plot(t[:2000], process_ecg(x, N)[:2000]); ax.grid(alpha=0.3)
    ax.set_ylabel(f"N = {N}")
axs[0].set_title("Effect of the moving-average length (Data1, first 2000 samples)")
axs[-1].set_xlabel("Sample index n")
fig.tight_layout(); fig.savefig(out("fig_window_comparison.png"), dpi=200)

# ---------- numbers for the report ----------
above = z > 0.3 * z.max()
starts = np.flatnonzero(above[1:] & ~above[:-1]) + 1
print("Data1 samples:", x.size, f"({x.size/FS:.2f} s)")
print("humps above 30% of max:", len(starts), "at samples", starts.tolist())
print("hump spacing (samples):", np.diff(starts).tolist())
print("z min/max:", z.min(), z.max())

if "--no-show" not in sys.argv:
    plt.show()
