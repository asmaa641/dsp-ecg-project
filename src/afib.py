import numpy as np
def afib_measure(A, fs):

    A = np.asarray(A, dtype=float)
    An = A / A[0]
    low, high = int(0.3 * fs), int(2.0 * fs)
    seg = An[low:high]
    peaks = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
    k = peaks[np.argmax(seg[peaks])] if len(peaks) > 0 else np.argmax(seg)
    m_star = low + k
    score = 1.0 - An[m_star]
    return score
