
import matplotlib
matplotlib.use("Agg")  # Allows plotting without opening a window

import matplotlib.pyplot as plt
from src.autocorr import autocorr, heart_rate, plot_autocorr


# TEST 1: Test autocorrelation using a small example
def test_autocorr_basic():
    z = [1, 2, 3]

    A = autocorr(z)

    expected = [14, 8, 3]

    assert A == expected, f"Expected {expected}, but got {A}"

    print("Test 1 passed: autocorr calculates the correct values")


# TEST 2: Check that lag zero is the largest value
def test_autocorr_zero_lag():
    z = [1, 2, 3, 4]

    A = autocorr(z)

    assert A[0] == 30
    assert all(A[0] >= value for value in A)

    print("Test 2 passed: lag zero has the largest autocorrelation")


# TEST 3: Test heart rate with a known peak
def test_heart_rate():
    fs = 512
    A = [0] * 1200

    # Create a local maximum at lag 512
    A[511] = 5
    A[512] = 10
    A[513] = 5

    result = heart_rate(A, fs)

    expected = (60.0, 512)

    assert result == expected, f"Expected {expected}, but got {result}"

    print("Test 3 passed: heart rate is calculated correctly")


# TEST 4: Check behavior when no local maximum exists
def test_no_peak():
    fs = 512
    A = [0] * 1200

    result = heart_rate(A, fs)

    assert result is None, f"Expected None, but got {result}"

    print("Test 4 passed: no-peak case handled correctly")


# TEST 5: Test plotting function
def test_plot_autocorr():
    fs = 512
    A = [0] * 1200

    A[511] = 5
    A[512] = 10
    A[513] = 5

    fig, ax = plt.subplots()

    plot_autocorr(A, fs, "Test Autocorrelation", ax)

    # Check that the autocorrelation line was plotted
    assert len(ax.lines) == 2

    # Check that the red marker is at the selected peak
    marker = ax.lines[1]
    x, y = marker.get_data()

    assert x[0] == 1.0
    assert y[0] == 10

    plt.close(fig)

    print("Test 5 passed: autocorrelation plot and peak marker are correct")


if __name__ == "__main__":
    test_autocorr_basic()
    test_autocorr_zero_lag()
    test_heart_rate()
    test_no_peak()
    test_plot_autocorr()

    print("\nAll tests passed!")
