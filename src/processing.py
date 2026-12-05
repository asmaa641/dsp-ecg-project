import numpy as np

FS = 512          # sampling rate of both data files (Hz)
WIN = 31          # moving-average length (samples, about 60 ms at 512 Hz)


def load_ecg(path, expected_len=None):
    """Read an ECG text file (one number per line) into a 1-D float array.

    Parameters
    ----------
    path : str
        Path to Data1.txt / Data2.txt.
    expected_len : int or None
        If given, raise ValueError when the file does not have this many
        samples (4170 for Data1, 5000 for Data2).

    Returns
    -------
    x : 1-D float numpy array
    """
    x = np.loadtxt(path, dtype=float).ravel()
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{path}: empty file or contains NaN/inf values")
    if expected_len is not None and x.size != expected_len:
        raise ValueError(f"{path}: expected {expected_len} samples, got {x.size}")
    return x


def derivative(x, fs=None):
    """5-point derivative from slide 10 (centered, non-causal).

        y(n) = (1/8T) [ -x(n-2) - 2x(n-1) + 2x(n+1) + x(n+2) ]

    Parameters
    ----------
    x : 1-D array
    fs : float or None
        None  -> T = 1, i.e. the 1/T factor is dropped (output in units per
                 sample).  It only scales the signal, so the heart rate and
                 any normalised measure are unchanged.
        float -> the 1/T = fs factor is kept (output in units per second).

    Edge handling
    -------------
    The formula needs 2 samples on each side, so the first 2 and last 2
    outputs are undefined.  We pad each end with 2 copies of the edge sample
    (edge / replicate padding) so the output has the same length as x.  This
    avoids the artificial step that zero padding would create when the signal
    does not start at 0.  Both ends are far from the beats we analyse.

    Returns
    -------
    y : 1-D array, same length as x.
    """
    x = np.asarray(x, dtype=float)
    xp = np.pad(x, 2, mode="edge")
    # np.convolve flips the kernel, so [1, 2, 0, -2, -1] implements
    # -x(n-2) - 2x(n-1) + 2x(n+1) + x(n+2).
    y = np.convolve(xp, [1, 2, 0, -2, -1], mode="same")[2:-2] / 8.0
    if fs is not None:
        y = y * fs
    return y


def square(y):
    """Slide 11: s(n) = y(n)^2 (all values >= 0, large slopes amplified)."""
    y = np.asarray(y, dtype=float)
    return y * y


def moving_average(s, N=WIN):
    """Causal N-sample moving average from slide 12.

        z(n) = (1/N) [ s(n-N+1) + ... + s(n-1) + s(n) ]

    Samples before the start of the signal are taken as 0, so the first
    N-1 outputs are ramping up (same as MATLAB filter(ones(1,N)/N,1,s)).
    Output has the same length as the input.
    """
    s = np.asarray(s, dtype=float)
    if N < 1:
        raise ValueError("N must be >= 1")
    return np.convolve(s, np.ones(N) / N, mode="full")[: s.size]


def process_ecg(x, win=WIN):
    """Steps 1 to 3: derivative -> square -> moving average.

    Parameters
    ----------
    x : 1-D array, raw ECG
    win : int, moving-average length (31 for the project)

    Returns
    -------
    z : 1-D array, same length as x, all values >= 0
    """
    return moving_average(square(derivative(x)), win)


def process_ecg_stages(x, win=WIN):
    """Same as process_ecg but returns every intermediate stage
    (used for the 4-panel report figure): (x, y, s, z)."""
    x = np.asarray(x, dtype=float)
    y = derivative(x)
    s = square(y)
    z = moving_average(s, win)
    return x, y, s, z
