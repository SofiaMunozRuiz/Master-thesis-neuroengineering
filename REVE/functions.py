import matplotlib.pyplot as plt
import numpy as np
import mne
from braindecode.models import REVE
import torch
import os
import inspect
from torch.utils.data import Dataset

# ----------------- FUNCIONES PARA segmentar señal -----------------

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
def segment_signal_with_labels(base_path, tarea, etiq1, etiq2, window_size, step):

    '''
    Parameters
    ----------
    base_path : str
        Path to the base directory containing the EEG data.
        base_path = r"D:/SofiaMunozRuiz/Maestria_neuroingenieria/APPLEE_tutorial/Datos portables/derivatives/APPLEE"
    tarea : str
        Task name to filter the files.
    etiq1 : str
        First label to filter subjects.
    etiq2 : str
        Second label to filter subjects.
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
        if etiq1 in subject:
            label = 1
        elif etiq2 in subject:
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
                    raw.resample(200)
                    raw.pick("eeg")
                    chs_info = [{"ch_name": ch} for ch in raw.ch_names]
                    eeg = raw.get_data().astype(np.float32)

                    # Normalización por canal- no es necesario para el modelo REVE, ya que este modelo tiene su propia normalización interna.
                    #eeg = (eeg - np.mean(eeg, axis=1, keepdims=True)) / (np.std(eeg, axis=1, keepdims=True) + 1e-8)

                    segments = segment_signal(eeg, window_size, step)

                    all_data.extend(segments)
                    all_labels.extend([label] * len(segments))
                    all_subjects.extend([subject] * len(segments))

    return (np.array(all_data),np.array(all_labels), np.array(all_subjects), chs_info)


#--------- crear datset --------------

class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]