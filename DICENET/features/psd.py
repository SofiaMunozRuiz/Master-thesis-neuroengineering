import numpy as np
from mne.time_frequency import psd_array_welch


def psd_features(
        epochs,
        bands=None,
        fmin=0.5,
        fmax=45,
        return_band_power=False,
        n_fft=512
):
    """
    Compute Power Spectral Density (PSD).

    Parameters
    ----------
    epochs : mne.Epochs

    bands : dict, optional
        {
            "delta": (0.5,4),
            "theta": (4,8),
            "alpha": (8,13),
            "beta": (13,25),
            "gamma": (25,45)
        }

    return_band_power : bool
        False -> devuelve la PSD completa.
        True  -> devuelve la PSD promedio por bandas.

    Returns
    -------
    if return_band_power=False

        psd : ndarray
            (n_epochs, n_channels, n_freqs)

        freqs : ndarray
            (n_freqs,)

    if return_band_power=True

        ndarray
            (n_epochs, n_bands, n_channels)
    """

    data = epochs.get_data()

    sfreq = epochs.info["sfreq"]

    psd, freqs = psd_array_welch(
        data,
        sfreq=sfreq,
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,
        verbose=False
    )

    # psd
    # (epochs, channels, freqs)

    if not return_band_power:
        return psd, freqs

    features = []

    for _, (low, high) in bands.items():

        idx = np.logical_and(freqs >= low, freqs < high)

        band_psd = np.mean(psd[:, :, idx], axis=-1)
        features.append(band_psd)
    features = np.stack(features, axis=1)
    return features