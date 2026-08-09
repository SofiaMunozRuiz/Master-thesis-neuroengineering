from .power import relative_power_features
from .coherence import spectral_coherence_features
from .entropy import spectral_entropy_features
from .psd import psd_features


def extract_features(
    epochs,
    methods,
    **kwargs
):
    """
    Parameters
    ----------
    epochs : mne.Epochs

    methods : list

        Ejemplo:
        ["power", "coherence"]

    Returns
    -------
    dict
    """

    features = {}

    if "power" in methods:
        features["power"] = relative_power_features(
            epochs,
            bands=kwargs["bands"]
        )

    if "coherence" in methods:
        features["coherence"] = spectral_coherence_features(
            epochs
        )

    if "entropy" in methods:
        features["entropy"] = spectral_entropy_features(
            epochs,
            bands=kwargs["bands"]
        )

    if "psd" in methods:
        features["psd"] = psd_features(
            epochs,
            bands=kwargs["bands"],
            return_band_power=True
        )

    return features