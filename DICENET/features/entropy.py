import numpy as np
import antropy as ant
from scipy.signal import butter, filtfilt


def bandpass(signal, fs, low, high, order=4):
    nyq = fs / 2
    b, a = butter(order,
                  [low/nyq, high/nyq],
                  btype="band")
    return filtfilt(b, a, signal)

def spectral_entropy_features(
        epochs,
        bands
):
    """
    Spectral Entropy.

    Returns
    -------
    (epochs,bands,channels)
    """

    data = epochs.get_data()
    sfreq = epochs.info["sfreq"]
    n_epochs = data.shape[0]
    n_channels = data.shape[1]
    n_bands = len(bands)
    features = np.zeros(
        (n_epochs,
         n_bands,
         n_channels)
    )

    for e in range(n_epochs):
        for c in range(n_channels):
            signal = data[e, c]

            for b, (_, (low, high)) in enumerate(bands.items()):
                filtered = bandpass(
                    signal,
                    sfreq,
                    low,
                    high
                )
                features[e, b, c] = ant.spectral_entropy(
                    filtered,
                    sfreq,
                    method="welch",
                    normalize=True
                )

    return features