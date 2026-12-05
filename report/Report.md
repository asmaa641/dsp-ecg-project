# Report sections: Signal processing 

## 1. Background: what the ECG shows
Each heartbeat appears as a P wave (atrial depolarization), the QRS complex (ventricular depolarization, the tallest and steepest part) and a T wave (ventricular repolarization) (slides 3-4). The QRS complex is the best marker of a beat, so the processing is designed to turn every QRS complex into a single clean bump. Counting beats with a single amplitude threshold is fragile because of baseline drift (slide 9), so we process the slope of the signal instead.

## 2. Pipeline (steps 1-3)
The same function `process_ecg(x, win=31)` is used for Data1 and Data2 (fs = 512 Hz).

**Step 1: derivative (slide 10).**
y(n) = (1/8T) [ -x(n-2) - 2x(n-1) + 2x(n+1) + x(n+2) ]
This is a 5-point FIR filter with coefficients [-1, -2, 0, 2, 1]/8T. It is centered and therefore non-causal (it uses x(n+1) and x(n+2)). It is a high-pass-like differentiator: a constant offset or slow drift gives about zero output, while the steep QRS slopes give large values. We drop the factor 1/T (T = 1/512 s) because it only scales the signal and affects neither the heart rate nor any normalized measure. The first and last two samples are computed by replicating the edge sample (edge padding), so the output keeps the length of the input.

**Step 2: squaring (slide 11).** s(n) = y(n)^2. All values become positive (the up-slope and the down-slope of the QRS no longer cancel) and large slopes are amplified much more than small ones, so QRS energy stands out over P and T waves and noise. We square (rather than take |y|) because squaring is the step in the slides, is smooth, and suppresses small values more strongly.

**Step 3: moving average (slide 12), N = 31.**
z(n) = (1/N) [ s(n) + s(n-1) + ... + s(n-N+1) ]
This is a causal FIR low-pass filter. Each QRS complex produces two squared lobes (up-slope and down-slope); averaging over 31 samples (31/512 = 60.5 ms, about the widest QRS) merges them into one smooth hump per beat. N too small (e.g. 5) leaves the two lobes separate, which would create double peaks and false autocorrelation structure; N too large (e.g. 150, 290 ms) smears the humps and merges neighbouring waves, losing timing accuracy (see `figures/fig_window_comparison.png`).

The output z(n) is delayed by about (N-1)/2 = 15 samples relative to the QRS because the average is causal. A constant delay does not change the autocorrelation or the heart rate.

## 3. Results for Data1 (Figure 1)
Data1 has 4170 samples (8.14 s). After step 3 (Figure 1, `figures/fig1_data1_after_step3.png`) every beat is a single hump of height about 0.0015-0.0018, with small bumps from the T wave at about 5% of the height. The first hump (samples 0-30) is a partial beat because the recording starts in the middle of a QRS complex; there are 9 complete beats afterwards, so 10 humps in total. The spacing between hump starts is 428-475 samples (about 0.84-0.93 s), consistent with a normal heart rate. Figure `fig_pipeline_4panel.png` shows the signal after each step: the raw signal has visible baseline wander (about -0.2 to +0.1), which is gone after the derivative.

## 4. Verification
`tests/test_processing.py` (14 tests, all passing) checks: derivative of a ramp is exactly 1; constants give 0 and a constant offset is removed; slow drift is suppressed while a spike survives; the equation matches slide 10 sample by sample; moving average of a constant stays constant, an impulse gives 31 samples of 1/31, and the average is causal; the output has the same length and is non-negative; a synthetic spike train gives exactly one hump per spike, with and without baseline drift; and Data1 gives about 9-10 humps.
