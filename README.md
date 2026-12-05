# DSP project: ECG autocorrelation and AFib (Person A part)

    pip install numpy matplotlib
    python tests/test_processing.py        # or: python -m pytest tests
    python make_figures_A.py               # add --no-show to skip the windows

Person A files: `src/processing.py`, `tests/test_processing.py`, `make_figures_A.py`.
Contract: `process_ecg(x, win=31)` returns z (same length as x, all values >= 0).
