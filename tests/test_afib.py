"""Tests for afib_measure (Person C).

Synthetic ECG-like signals: a train of 31-sample Hann pulses (one pulse looks
like one beat after step 3), fs = 512 Hz, n = 5000 samples, mean spacing
400 samples. Irregularity is added by randomly jittering the spacing.

Run from the repository root:  python -m pytest tests -v
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from afib import afib_measure  # noqa: E402

FS = 512
N = 5000
GAP = 400
PULSE = np.hanning(31)
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.40]   # jitter as a fraction of the mean spacing
SEEDS = range(20)


def pulse_train(jitter, seed):
    """Pulse train whose spacing is GAP * (1 + jitter * uniform(-1, 1))."""
    rng = np.random.default_rng(seed)
    z = np.zeros(N)
    pos = 50.0
    while pos + len(PULSE) < N:
        i = int(pos)
        z[i:i + len(PULSE)] += PULSE
        pos += GAP * (1 + jitter * rng.uniform(-1, 1))
    return z


def autocorr(z):
    """A(m) for m = 0..n-1 (same values as autocorr.py, computed faster)."""
    return np.correlate(z, z, mode="full")[len(z) - 1:]


def mean_score(jitter):
    return np.mean([afib_measure(autocorr(pulse_train(jitter, s)), FS) for s in SEEDS])


def test_regular_rhythm_gives_small_score():
    # Perfectly regular: only the edge effect remains, S about m*/n = 400/5000 = 0.08
    s = afib_measure(autocorr(pulse_train(0.0, 0)), FS)
    assert 0.0 <= s < 0.1


def test_regular_rhythm_finds_true_period():
    A = autocorr(pulse_train(0.0, 0))
    An = A / A[0]
    low, high = int(0.3 * FS), int(2.0 * FS)
    assert low + int(np.argmax(An[low:high])) == GAP


def test_score_increases_with_jitter():
    scores = [mean_score(j) for j in LEVELS]
    print("mean score per jitter level:", dict(zip(LEVELS, np.round(scores, 3))))
    assert all(a < b for a, b in zip(scores, scores[1:]))


def test_score_does_not_depend_on_amplitude():
    A = autocorr(pulse_train(0.2, 3))
    assert np.isclose(afib_measure(A, FS), afib_measure(100 * A, FS))   # signal x10 -> A x100


def test_score_is_a_float_between_0_and_1():
    s = afib_measure(autocorr(pulse_train(0.4, 1)), FS)
    assert isinstance(float(s), float) and 0.0 <= s <= 1.0


def test_real_data_afib_scores_higher():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from processing import load_ecg, process_ecg
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    s1 = afib_measure(autocorr(process_ecg(load_ecg(os.path.join(data, "Data1.txt")))), FS)
    s2 = afib_measure(autocorr(process_ecg(load_ecg(os.path.join(data, "Data2.txt")))), FS)
    assert s2 > s1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
