import os
import sys
import numpy as np
import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")          # no windows needed
import matplotlib.pyplot as plt

FS = 512                           # sampling frequency (Hz), same for both files
WIN = 31                           # moving-average window (samples)
AFIB_THRESHOLD = 0.45              # chosen from our two recordings only (an indication, not a diagnosis)
FILES = ["Data1.txt", "Data2.txt"]
LENGTHS = {"Data1.txt": 4170, "Data2.txt": 5000}

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from processing import load_ecg, process_ecg    # Person A
from autocorr import autocorr, heart_rate       # Person B
from afib import afib_measure                   # Person C


def plot_A(ax, A, m_star, title):
    """Plot the normalized autocorrelation and mark the heart-rate peak."""
    An = A / A[0]
    ax.plot(np.arange(len(An)), An, linewidth=1)
    ax.plot(m_star, An[m_star], "ro", label=f"peak at m* = {m_star} ({m_star / FS:.2f} s)")
    ax.set_xlabel("lag m (samples)")
    ax.set_ylabel("A(m) / A(0)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)


def main():
    os.chdir(HERE)
    os.makedirs("figures", exist_ok=True)
    results = []
    data = {}

    #  run the pipeline on each file 
    for path in FILES:
        x = load_ecg(os.path.join(HERE, "data", path), LENGTHS[path])  # raw ECG
        z = process_ecg(x, win=WIN)            # one smooth bump per beat
        A = np.asarray(autocorr(z), dtype=float)  # autocorrelation
        result = heart_rate(A, FS)             # (heart rate in bpm, lag of the peak)
        if result is None:
            raise RuntimeError(f"{path}: no autocorrelation peak between 0.3 s and 2 s")
        hr, m_star = result
        score = afib_measure(A, FS)            # irregularity score
        label = "AFib indicated" if score > AFIB_THRESHOLD else "Normal rhythm"
        data[path] = (z, A, m_star)
        results.append((path, hr, m_star, score, label))

    #  Figure 1: first 2000 samples of Data1 after step 3 
    z1 = data["Data1.txt"][0]
    fig1, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(np.arange(2000), z1[:2000], linewidth=1)
    ax.set_xlabel("sample n")
    ax.set_ylabel("z(n)")
    ax.set_title("Figure 1: Data1 after derivative, squaring and moving average (first 2000 samples)")
    ax.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("figures/fig1_data1_processed.png", dpi=200)

    #  Figures 2 and 3: autocorrelation of each file 
    for i, path in enumerate(FILES, start=2):
        z, A, m_star = data[path]
        fig, ax = plt.subplots(figsize=(10, 3.5))
        plot_A(ax, A, m_star, f"Figure {i}: autocorrelation of {path}")
        fig.tight_layout()
        fig.savefig(f"figures/fig{i}_{path.replace('.txt', '').lower()}_autocorr.png", dpi=200)

    #  Side-by-side comparison 
    fig4, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, r in zip(axes, results):
        path, hr, m_star, score, label = r
        plot_A(ax, data[path][1], m_star, f"{path}: score {score:.2f} ({label})")
    fig4.suptitle("Normal (Data1) vs AFib (Data2) autocorrelation")
    fig4.tight_layout()
    fig4.savefig("figures/fig4_comparison.png", dpi=200)

    #  Results table 
    print()
    print(f"{'File':<10} {'HR (bpm)':>9} {'m*':>6} {'AFib score':>11}   Result")
    print("-" * 55)
    for path, hr, m_star, score, label in results:
        print(f"{path:<10} {hr:9.1f} {m_star:6d} {score:11.3f}   {label}")
    print(f"\n(threshold {AFIB_THRESHOLD}: an indication from two recordings, not a diagnosis)")
    print("Figures saved in figures/")

    if "--no-show" not in sys.argv:
        plt.show()                             # open all figures for the demo


if __name__ == "__main__":
    main()
