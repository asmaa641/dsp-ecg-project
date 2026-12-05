"""Tests for src/processing.py  (run:  python -m pytest tests   or   python tests/test_processing.py)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from processing import (load_ecg, derivative, square, moving_average,
                        process_ecg, FS, WIN)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


# ---------- derivative ----------
def test_ramp_has_slope_one():
    n = np.arange(100.0)
    y = derivative(n)
    assert np.allclose(y[2:-2], 1.0)          # exact away from the edges


def test_constant_gives_zero_and_offset_is_removed():
    assert np.allclose(derivative(np.full(50, 5.0)), 0.0)
    n = np.arange(100.0)
    assert np.allclose(derivative(n + 5)[2:-2], 1.0)   # drift/offset removal


def test_slow_drift_is_suppressed_but_spike_survives():
    n = np.arange(2000)
    drift = 3 * np.sin(2 * np.pi * n / 2000)           # very slow wander
    spike = np.zeros(2000); spike[1000:1004] = [0, 1, 2, 0]
    y = derivative(drift + spike)
    assert np.abs(y[:900]).max() < 0.01                # drift only -> ~0
    assert np.abs(y[995:1010]).max() > 0.5             # spike -> large slope


def test_step_up_gives_positive_derivative():
    x = np.r_[np.zeros(20), np.ones(20)]
    y = derivative(x)
    assert y[18:22].min() >= 0 and y.max() > 0 and y.min() >= 0


def test_matches_slide10_formula_directly():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    y = derivative(x)
    for n in range(2, 58):
        ref = (-x[n-2] - 2*x[n-1] + 2*x[n+1] + x[n+2]) / 8
        assert abs(y[n] - ref) < 1e-12


def test_fs_factor_scales_output():
    x = np.random.default_rng(2).normal(size=40)
    assert np.allclose(derivative(x, fs=FS), FS * derivative(x))


def test_derivative_length_preserved():
    for n in (5, 31, 4170):
        assert derivative(np.zeros(n)).size == n


# ---------- moving average ----------
def test_constant_stays_constant_after_warmup():
    out = moving_average(np.full(100, 7.0), 31)
    assert np.allclose(out[30:], 7.0)
    assert out[0] < 7.0                                # warm-up ramp


def test_impulse_gives_31_equal_samples():
    s = np.zeros(200); s[50] = 1.0
    out = moving_average(s, 31)
    assert np.allclose(out[50:81], 1 / 31)
    assert np.allclose(out[:50], 0) and np.allclose(out[81:], 0)
    assert np.isclose(out.sum(), s.sum())              # area preserved


def test_moving_average_is_causal():
    s = np.zeros(100); s[60] = 1.0
    assert np.allclose(moving_average(s, 31)[:60], 0)  # nothing before the impulse


# ---------- full pipeline ----------
def test_shape_and_nonnegative():
    x = np.random.default_rng(3).normal(size=500)
    z = process_ecg(x)
    assert z.shape == x.shape and np.all(z >= 0)


def _spike_train(n=4000, period=400, half=6):
    x = np.zeros(n)
    for c in range(200, n - 50, period):
        x[c-half:c+half+1] = np.r_[np.linspace(0, 1, half+1), np.linspace(1, 0, half+1)[1:]]
    return x, len(range(200, n - 50, period))


def test_one_hump_per_spike():
    x, n_spikes = _spike_train()
    z = process_ecg(x)
    above = z > 0.5 * z.max()
    humps = np.sum(above[1:] & ~above[:-1]) + int(above[0])
    assert humps == n_spikes


def test_hump_survives_baseline_drift():
    x, n_spikes = _spike_train()
    x = x + 0.5 * np.sin(2 * np.pi * np.arange(x.size) / 3000)
    z = process_ecg(x)
    above = z > 0.5 * z.max()
    assert np.sum(above[1:] & ~above[:-1]) == n_spikes


# ---------- real data ----------
def test_real_data_lengths_and_humps():
    x1 = load_ecg(os.path.join(DATA, "Data1.txt"), 4170)
    x2 = load_ecg(os.path.join(DATA, "Data2.txt"), 5000)
    assert x1.ndim == 1 and x2.ndim == 1
    z = process_ecg(x1)
    assert z.size == 4170 and np.all(z >= 0)
    above = z > 0.3 * z.max()
    humps = np.sum(above[1:] & ~above[:-1])
    assert 7 <= humps <= 11, humps                    # about 9 beats in 8.1 s


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print("PASS", f.__name__)
    print(f"\n{len(fns)} tests passed")
