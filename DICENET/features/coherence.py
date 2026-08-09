import numpy as np
from mne_connectivity import spectral_connectivity_time

def spectral_coherence_features(
        epochs,
        freqs=[2, 6, 10, 18, 35],
        n_cycles=[2, 4, 7, 7, 7],
        output="channels"
):
    """
    Spectral Coherence Correlation.
    Parameters
    ----------
    epochs : mne.Epochs
    output:
        "channels" -> (epochs, bands, channels)
        "matrix"   -> (epochs, bands, channels, channels)

    Returns
    -------
    ndarray
    """

    sfreq = epochs.info["sfreq"]
    conn = spectral_connectivity_time(
        epochs,
        method="coh",
        mode="cwt_morlet",
        sfreq=sfreq,
        freqs=freqs,
        n_cycles=n_cycles
    )

    data = conn.get_data()

    # promedio temporal
    data = np.mean(data, axis=-1)

    # (epochs,bands,channels,channels)
    data = np.transpose(data, (0, 3, 1, 2))

    if output == "matrix":
        return data

    features = []
    for epoch in data:
        epoch_features = []
        for band in epoch:
            mean_channel = (np.sum(band, axis=0)-1)/(band.shape[0]-1)
            epoch_features.append(mean_channel)
        features.append(epoch_features)
    return np.array(features)