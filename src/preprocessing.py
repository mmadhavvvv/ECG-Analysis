import numpy as np
from scipy.signal import butter, filtfilt

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def preprocess_signals(X, fs=100.0):
    """
    Applies bandpass filter and normalization to the signals.
    """
    X_processed = []
    for signal in X:
        # 1. Bandpass Filter (0.5Hz - 40Hz is typical for ECG)
        # Assuming fs=100Hz for synthetic data
        try:
             # Basic check to avoid filter errors on short/flat signals
            filtered = butter_bandpass_filter(signal, 0.5, 40.0, fs, order=2)
        except Exception:
            filtered = signal # Fallback if filter fails
            
        # 2. Normalize (-1 to 1)
        # Avoid division by zero
        max_val = np.max(np.abs(filtered))
        if max_val > 0:
            normalized = filtered / max_val
        else:
            normalized = filtered
            
        X_processed.append(normalized)
        
    X_final = np.array(X_processed)
    # Reshape for CNN input: (Samples, TimeSteps, Channels)
    # Channels = 1 (just one lead)
    return X_final[..., np.newaxis]
