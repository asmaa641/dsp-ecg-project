import matplotlib.pyplot as plt

def autocorr(z):
    array_length = len(z)
    A = [0] * array_length
    for m in range(array_length): # m is the lag, how many samples we shift the signal when comparing it with itself
        for i in range(m, array_length): # sample position 
            A[m] = A[m] + z[i] * z[i-m]
        


    return A
            
def heart_rate(A, fs): 
    m_min = int(0.3 * fs)
    m_max = min(int(2 * fs), len(A) -1)
    max_peak = 0 # height of the strongest peak
    m_star = 0 # position of that peak
    for i in range(m_min, m_max):
        if A[i] > A[i+1] and A[i] > A[i-1]:
            if max_peak < A[i]:
                max_peak = A[i]
                m_star = i

    if m_star == 0:
        return None
    
    hr_bpm = (60* fs) / m_star 
    # Calculate heart rate in beats per minute
    # fs is the sampling frequency and m_star is the heartbeat period in samples

    return hr_bpm,m_star
            
def plot_autocorr(A,fs,title,ax):
    lags = [ i /fs for i in range(len(A))] # Convert lag indices from samples into seconds
    ax.plot(lags,A)
    ax.set_xlabel("Lag (seconds)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title(title)
    result = heart_rate(A, fs)
    if result is not None:
        hr_bpm, m_star = result
        ax.plot(m_star/fs, A[m_star], 'ro') # marks the peak
