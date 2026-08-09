import numpy as np
from mne.time_frequency import psd_array_welch


def relative_power_features(
    epochs,
    bands,
    fmin=0.5,
    fmax=45,
):

    data = epochs.get_data()
    sfreq = epochs.info["sfreq"]

    n_times = data.shape[-1]

    psd, freqs = psd_array_welch(
        data,
        sfreq=sfreq,
        fmin=fmin,
        fmax=fmax,
        n_fft=n_times,
        n_per_seg=n_times,
        verbose=False,
    )

    # psd:
    # (epochs, channels, freqs)
    total_power = np.sum(psd, axis=-1)
    features = []

    for band_name, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs < high)
        band_power = np.sum(psd[:, :, idx], axis=-1)
        relative = band_power / (total_power + 1e-12)
        features.append(relative)
    features = np.stack(features, axis=1)
    return features