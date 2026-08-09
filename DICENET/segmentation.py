import numpy as np
import os
import mne
import pandas as pd
from features.feature_extraction import extract_features

# ----------------- FUNCIONES PARA EEGMeNet -----------------

def segment_signal(eeg, window_size, step):
    """
    eeg: (C, T)
    """
    segments = []

    for i in range(0, eeg.shape[1] - window_size, step):
        seg = eeg[:, i:i+window_size]
        segments.append(seg)

    return np.array(segments)  # (N_segments, C, window_size)

#Funcion para el modelo de EEGMeNet
def segment_signal_with_labels(base_path, tarea, window_size, step):

    '''
    Parameters
    ----------
    base_path : str
        Path to the base directory containing the EEG data.
        base_path = r"D:/SofiaMunozRuiz/Maestria_neuroingenieria/APPLEE_tutorial/Datos portables/derivatives/APPLEE"
    tarea : str
        Task name to filter the files.
    window_size : int
        Size of the window for segmentation.
    step : int
        Step size for segmentation.
    '''
    
    all_data = []
    all_labels = []
    all_subjects = []

    subjects = sorted(os.listdir(base_path))

    for subject_id, subject in enumerate(subjects):

        subject_path = os.path.join(base_path, subject)

        if not os.path.isdir(subject_path):
            continue

        # Etiqueta
        if "GU" in subject:
            label = 1
        elif "GG" in subject:
            label = 0
        else:
            print(f"Sujeto desconocido: {subject}")
            continue

        print(f"Sujeto: {subject}, Label: {label}")

        for root, _, files in os.walk(subject_path):

            for file in files:

                if (
                    file.endswith(".fif")
                    and tarea in file
                    and "desc-Muscle" in file
                ):

                    file_path = os.path.join(root, file)

                    print(f"  Leyendo: {file}")

                    raw = mne.io.read_raw_fif(file_path, preload=True)

                    raw.pick("eeg")

                    eeg = raw.get_data().astype(np.float32)

                    # Normalización por canal
                    eeg = (eeg - np.mean(eeg, axis=1, keepdims=True)) / (np.std(eeg, axis=1, keepdims=True) + 1e-8)

                    segments = segment_signal(eeg, window_size, step)

                    all_data.extend(segments)
                    all_labels.extend([label] * len(segments))
                    all_subjects.extend([subject] * len(segments))

    return (np.array(all_data),np.array(all_labels), np.array(all_subjects))


# ----------------- FUNCIONES PARA DICENet -----------------
def load_epochs_with_labels(base_path, tarea, epoch_length=4, overlap=2):
    """
    Carga todos los sujetos y crea épocas.

    Returns
    -------
    epochs_list : list[mne.Epochs]
    labels : list
    subjects : list
    """

    epochs_list = []
    labels = []
    subjects = []

    for subject in sorted(os.listdir(base_path)):

        subject_path = os.path.join(base_path, subject)

        if not os.path.isdir(subject_path):
            continue

        if "GU" in subject:
            label = 1
        elif "GG" in subject:
            label = 0
        else:
            continue

        print(f"{subject}")

        for root, _, files in os.walk(subject_path):

            for file in files:

                if (file.endswith(".fif") and tarea in file and "desc-Muscle" in file):

                    raw = mne.io.read_raw_fif(os.path.join(root, file), preload=True) 
                    raw.pick("eeg")
                      # --------- Agrega esto ----------
                    print("=" * 60)
                    print("Archivo:", file)
                    print("Duración (s):", raw.times[-1])
                    print("Frecuencia (Hz):", raw.info["sfreq"])
                    print("Número de muestras:", raw.n_times)
                    print("Anotaciones:", raw.annotations)
                    # --------------------------------
                    epochs = mne.make_fixed_length_epochs(
                        raw,
                        duration=epoch_length,
                        overlap=overlap,
                        preload=True
                    )
                    print(subject)
                    print(len(epochs))
                    epochs_list.append(epochs)
                    labels.append(label)
                    subjects.append(subject)

    return epochs_list, labels, subjects


def split_tensor(tensor, sequence_length=20):
    """
    Parameters
    ----------
    tensor : ndarray
        (n_epochs, n_bands, n_channels)

    sequence_length : int
        Número de épocas por muestra.

    Returns
    -------
    ndarray
        (n_samples, sequence_length, n_bands, n_channels)
    """

    samples = []

    n_epochs = tensor.shape[0]

    for start in range(0, n_epochs - sequence_length + 1, sequence_length):
        samples.append(
            tensor[start:start + sequence_length]
        )

    return np.array(samples)


'''def create_dicenet_dataset(
    epochs_list,
    labels,
    subjects,
    bands,
    methods=["power", "coherence"],
    sequence_length=20,
):

    dataset = []

    for epochs, label, subject in zip(epochs_list, labels, subjects):

        print(f"Procesando sujeto {subject}")

        # Extraer características
        features = extract_features(
            epochs,
            methods=methods,
            bands=bands,
        )

        # Número de ventanas que se pueden formar
        if "power" in methods:
            n_samples = len(
                split_tensor(features["power"], sequence_length)
            )
        elif "coherence" in methods:
            n_samples = len(
                split_tensor(features["coherence"], sequence_length)
            )
        elif "entropy" in methods:
            n_samples = len(
                split_tensor(features["entropy"], sequence_length)
            )
        elif "psd" in methods:
            n_samples = len(
                split_tensor(features["psd"], sequence_length)
            )
        else:
            raise ValueError("No se seleccionó ninguna característica.")

        # Dividir todas las características en ventanas
        split_features = {}

        for method in methods:
            split_features[method] = split_tensor(
                features[method],
                sequence_length=sequence_length,
            )

        # Crear una fila por cada muestra
        for i in range(n_samples):

            sample = {
                "subj": subject,
                "label": label,
            }

            for method in methods:
                sample[method] = split_features[method][i]

            dataset.append(sample)

    return pd.DataFrame(dataset)'''

def create_dicenet_dataset(
    epochs_list,
    labels,
    subjects,
    bands,
    methods=["power", "coherence"],
    sequence_length=20,
):

    dataset = []

    print("Número de sujetos:", len(epochs_list))

    for epochs, label, subject in zip(epochs_list, labels, subjects):

        print("="*60)
        print("Sujeto:", subject)

        features = extract_features(
            epochs,
            methods=methods,
            bands=bands,
        )

        for k, v in features.items():
            print(k, v.shape)

        split_features = {}

        for method in methods:
            split_features[method] = split_tensor(
                features[method],
                sequence_length=sequence_length,
            )

            print(
                method,
                "->",
                split_features[method].shape
            )

        n_samples = split_features[methods[0]].shape[0]

        print("n_samples =", n_samples)

        for i in range(n_samples):

            sample = {
                "subj": subject,
                "label": label,
            }

            for method in methods:
                sample[method] = split_features[method][i]

            dataset.append(sample)

    print("TOTAL:", len(dataset))

    return pd.DataFrame(dataset)


# Para DCL y CTR

def load_epochs_with_labels_2(base_path, tarea, epoch_length=4, overlap=2):
    """
    Carga todos los sujetos y crea épocas.

    Returns
    -------
    epochs_list : list[mne.Epochs]
    labels : list
    subjects : list
    """

    epochs_list = []
    labels = []
    subjects = []

    for subject in sorted(os.listdir(base_path)):

        subject_path = os.path.join(base_path, subject)

        if not os.path.isdir(subject_path):
            continue

        if "CTR" in subject:
            label = 1
        elif "DCL" in subject:
            label = 0
        else:
            continue

        print(f"{subject}")

        for root, _, files in os.walk(subject_path):

            for file in files:

                if (file.endswith(".fif") and tarea in file and "desc-Muscle" in file):

                    raw = mne.io.read_raw_fif(os.path.join(root, file), preload=True) 
                    raw.pick("eeg")
                      # --------- Agrega esto ----------
                    print("=" * 60)
                    print("Archivo:", file)
                    print("Duración (s):", raw.times[-1])
                    print("Frecuencia (Hz):", raw.info["sfreq"])
                    print("Número de muestras:", raw.n_times)
                    print("Anotaciones:", raw.annotations)
                    # --------------------------------
                    epochs = mne.make_fixed_length_epochs(
                        raw,
                        duration=epoch_length,
                        overlap=overlap,
                        preload=True
                    )
                    print(subject)
                    print(len(epochs))
                    epochs_list.append(epochs)
                    labels.append(label)
                    subjects.append(subject)

    return epochs_list, labels, subjects


#---------------------Nuevas funciones para dos tareas---------------------------
def load_epochs_with_labels_3(base_path, tareas, epoch_length=4, overlap=2):
    """
    Carga únicamente los sujetos que tengan TODAS las tareas solicitadas.

    Returns
    -------
    epochs_subjects : list
        Cada elemento es un diccionario:
        {
            "Task2": Epochs,
            "Task3": Epochs,
            ...
        }

    labels : list
        Etiqueta por sujeto.

    subjects : list
        Nombre del sujeto.
    """

    epochs_subjects = []
    labels = []
    subjects = []

    for subject in sorted(os.listdir(base_path)):

        subject_path = os.path.join(base_path, subject)

        if not os.path.isdir(subject_path):
            continue

        # Etiqueta
        if "GU" in subject:
            label = 1
        elif "GG" in subject:
            label = 0
        else:
            continue

        # Buscar archivos de las tareas
        task_files = {}

        for root, _, files in os.walk(subject_path):

            for file in files:

                if file.endswith(".fif") and "desc-Muscle" in file:

                    for tarea in tareas:

                        if tarea in file:
                            task_files[tarea] = os.path.join(root, file)

        # Verificar que el sujeto tenga TODAS las tareas
        if not all(t in task_files for t in tareas):

            faltantes = [t for t in tareas if t not in task_files]

            print(f"{subject} -> OMITIDO. Faltan: {faltantes}")

            continue

        print("="*60)
        print(subject)

        subject_epochs = {}

        for tarea in tareas:

            raw = mne.io.read_raw_fif(task_files[tarea], preload=True)

            raw.pick("eeg")

            epochs = mne.make_fixed_length_epochs(
                raw,
                duration=epoch_length,
                overlap=overlap,
                preload=True,
            )

            print(f"{tarea}: {len(epochs)} épocas")

            subject_epochs[tarea] = epochs

        epochs_subjects.append(subject_epochs)
        labels.append(label)
        subjects.append(subject)

    return epochs_subjects, labels, subjects


def create_dicenet_dataset_3(
    epochs_subjects,
    labels,
    subjects,
    tareas,
    bands,
    feature_method="power",
    sequence_length=20,
):

    dataset = []

    print("Número de sujetos:", len(subjects))

    for subject_epochs, label, subject in zip(
        epochs_subjects,
        labels,
        subjects,
    ):

        print("=" * 60)
        print(subject)

        sample = {
            "subj": subject,
            "label": label,
        }

        for tarea in tareas:

            print(f"Extrayendo {feature_method} - {tarea}")

            features = extract_features(
                subject_epochs[tarea],
                methods=[feature_method],
                bands=bands,
            )

            tensor = split_tensor(
                features[feature_method],
                sequence_length=sequence_length,
            )

            print(tarea, tensor.shape)

            sample[f"{feature_method}_{tarea}"] = tensor

        dataset.append(sample)

    print("TOTAL:", len(dataset))

    return pd.DataFrame(dataset)