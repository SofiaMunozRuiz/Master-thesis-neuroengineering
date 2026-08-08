import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
from collections import defaultdict, Counter
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, recall_score
import optuna
import sys
import os
import mne
print("=== FUNCTIONS ===")
print(sys.executable)
print(torch.__version__)
print(torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LocalFeatureLearner(nn.Module):
    def __init__(self, in_channels=1, eeg_channels=8, F1=7,  temporal_kernel=10, pool_size=10, dropout=0.25):
        super().__init__()

        # Temporal convolution
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(in_channels, F1, kernel_size=(1, temporal_kernel), padding=(0, temporal_kernel//2)),
            nn.BatchNorm2d(F1),
            nn.ELU()
        )

        # Spatial convolution
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(F1, F1, kernel_size=(eeg_channels, 1)),
            nn.BatchNorm2d(F1),
            nn.ELU()
        )

        # Pooling
        self.pool = nn.AvgPool2d(kernel_size=(1, pool_size))

        # Dropout
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x  # (B, F1, 1, T/k)


class EEGMeModel(nn.Module):
    def __init__(self, C=8, T=2000, f=10, e=64, nhead=8,
        num_layers=2, temporal_kernel=125, pool_size=10, dropout=0.2, num_classes=2):
        # 0.25
        super().__init__()

        self.T = T

        # Local
        self.local = LocalFeatureLearner(
            in_channels=1,
            eeg_channels=C,
            F1=f,
            temporal_kernel=temporal_kernel,
            pool_size=pool_size,
            dropout=dropout
        )

        # Embedding (Conv2D projection)
        self.proj = nn.Conv2d(f, e, kernel_size=(1,1))

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=e,
            nhead=nhead,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Embedding dimension final
        # self.embedding_dim = e * (T // 10)

        # Clasificador
        # self.fc = nn.Linear(self.embedding_dim, num_classes)

        self.embedding_dim = e
        self.fc = nn.Linear(e, num_classes)

    def forward(self, x):

        # ================= LOCAL FEATURES =================
        local_features = self.local(x)      # (B,f,1,T/k)

        # ================= PROJECTION =================
        x = self.proj(local_features)       # (B,e,1,T/k)

        x = x.squeeze(2)                    # (B,e,T/k)

        x = x.permute(0,2,1)                # (B,T/k,e)

        # ================= GLOBAL FEATURES =================
        global_features = self.transformer(x)   # (B,T/k,e)

        x = global_features

        # ================= POOLING =================
        x = torch.mean(x, dim=1)

        # ================= EMBEDDINGS =================
        embeddings = F.normalize(x, p=2, dim=1)

        # ================= CLASSIFICATION =================
        logits = self.fc(embeddings)

        return logits, embeddings, local_features, global_features


def compute_pairwise_distances(embeddings):
    return torch.cdist(embeddings, embeddings, p=2)


def semi_hard_triplet_mining(embeddings, labels, margin=1.0):
    dist_matrix = compute_pairwise_distances(embeddings)

    anchors, positives, negatives = [], [], []

    for i in range(len(labels)):
        anchor = embeddings[i]
        label = labels[i]

        pos_mask = (labels == label)
        neg_mask = (labels != label)

        pos_indices = pos_mask.nonzero(as_tuple=True)[0]
        neg_indices = neg_mask.nonzero(as_tuple=True)[0]

        for p_idx in pos_indices:
            if p_idx == i:
                continue

            d_ap = dist_matrix[i, p_idx]

            # semi-hard negatives
            valid_neg = []
            for n_idx in neg_indices:
                d_an = dist_matrix[i, n_idx]

                if d_ap < d_an < d_ap + margin:
                    valid_neg.append(n_idx)

            if len(valid_neg) > 0:
                n_idx = valid_neg[0]

                anchors.append(anchor)
                positives.append(embeddings[p_idx])
                negatives.append(embeddings[n_idx])

    if len(anchors) == 0:
        return None, None, None

    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)



def loso_split(data, labels, subjects, test_subject):

    train_idx = [i for i, s in enumerate(subjects) if s != test_subject]
    test_idx  = [i for i, s in enumerate(subjects) if s == test_subject]

    X_train = data[train_idx]
    y_train = labels[train_idx]
    s_train = subjects[train_idx]

    X_test = data[test_idx]
    y_test = labels[test_idx]
    s_test = subjects[test_idx]

    return (X_train, y_train, s_train), (X_test, y_test, s_test)

def get_loader(dataset, batch_size=32):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )



def segment_signal(eeg, window_size, step):
    """
    eeg: (C, T)
    """
    segments = []

    for i in range(0, eeg.shape[1] - window_size, step):
        seg = eeg[:, i:i+window_size]
        segments.append(seg)

    return np.array(segments)  # (N_segments, C, window_size)


class EEGDataset(Dataset):
    def __init__(self, data, labels, subjects):
        self.data = data
        self.labels = labels
        self.subjects = subjects

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]  # (C,T)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # (1,C,T)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        s = self.subjects[idx]

        return x, y, s
    


def evaluate_subject_level(model, loader):

    model.eval()

    # guardar predicciones por sujeto
    subject_preds = defaultdict(list)
    subject_labels = {}

    with torch.no_grad():

        for x, y, s in loader:

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)    
            
            logits, _, _, _ = model(x)

            preds = torch.argmax(logits, dim=1)

            for pred, label, subject in zip(preds, y, s):

                subject = subject.item()

                subject_preds[subject].append(pred.item())
                subject_labels[subject] = label.item()

    # ================= MAJORITY VOTING =================

    y_true = []
    y_pred = []

    for subject in subject_preds:

        final_pred = Counter(subject_preds[subject]).most_common(1)[0][0]
        true_label = subject_labels[subject]

        print(f"Sujeto {subject} | Pred final: {final_pred} | Real: {true_label}")

        y_true.append(true_label)
        y_pred.append(final_pred)

    # Accuracy
    acc = accuracy_score(y_true, y_pred)

    return acc

def train_loso(model_class, data, labels, subjects, num_epochs=100):

    # unique_subjects = np.unique(subjects)[:40]
    unique_subjects = np.unique(subjects)
    all_accs = []
    all_sens = []
    all_specs = []
    all_f1s = []
    for test_subject in unique_subjects:

        print(f"\n Test subject: {test_subject}")

        # SPLIT LOSO
        (X_train, y_train, s_train), (X_test, y_test, s_test) = \
            loso_split(data, labels, subjects, test_subject)

        '''# split train/val (IMPORTANTE)
        split = int(0.8 * len(X_train))

        X_val = X_train[split:]
        y_val = y_train[split:]
        s_val = s_train[split:]

        X_train = X_train[:split]
        y_train = y_train[:split]
        s_train = s_train[:split]
        '''
        # Sujetos disponibles para entrenamiento
        train_subjects = np.unique(s_train)

        # Mezclar sujetos
        np.random.shuffle(train_subjects)

        # Número de sujetos para validación (20%)
        n_val_subjects = max(1, int(0.2 * len(train_subjects)))

        # Sujetos de validación
        val_subjects = train_subjects[-n_val_subjects:]

        # Sujetos de entrenamiento
        train_subjects = train_subjects[:-n_val_subjects]

        # Máscaras
        train_mask = np.isin(s_train, train_subjects)
        val_mask = np.isin(s_train, val_subjects)

        # Train
        X_train_final = X_train[train_mask]
        y_train_final = y_train[train_mask]
        s_train_final = s_train[train_mask]

        X_val = X_train[val_mask]
        y_val = y_train[val_mask]
        s_val = s_train[val_mask]

        print("="*50)
        print("Sujetos entrenamiento:", np.unique(s_train_final))
        print("Sujetos validación:", np.unique(s_val))
        print("Sujeto test:", test_subject)
        print("="*50)
        
        # datasets
        train_dataset = EEGDataset(X_train_final, y_train_final, s_train_final)
        val_dataset   = EEGDataset(X_val, y_val, s_val)
        test_dataset  = EEGDataset(X_test, y_test, s_test)
        

        # loaders
        train_loader = get_loader(train_dataset)
        val_loader   = get_loader(val_dataset)
        test_loader  = get_loader(test_dataset)

        # modelo
        model = model_class().to(device)
        print("Dispositivo:", device)
        print("Modelo en:", next(model.parameters()).device)

        optimizer = optim.Adam(model.parameters(), lr=3e-4)   #algoritmo que actualiza los pesos
        
        #reducir automáticamente el learning rate
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10 )

        best_val_loss = float('inf')
        patience_counter = 0
        early_patience = 20

        # ================= TRAIN =================
        for epoch in range(num_epochs):

            model.train()
            total_loss = 0

            for x, y, _ in train_loader:

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                logits, embeddings, local_features, global_features = model(x)

                ce_loss = nn.CrossEntropyLoss()(logits, y)

                # activar triplet después (opcional)
                use_triplet = False

                if use_triplet:
                    A, P, N = semi_hard_triplet_mining(embeddings, y)

                    if A is not None:
                        tri_loss = nn.TripletMarginLoss(margin=1.0)(A, P, N)
                    else:
                        tri_loss = torch.tensor(0.0)

                    loss = ce_loss + 0.1 * tri_loss
                else:
                    loss = ce_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            # ================= VALIDATION =================
            model.eval()
            val_loss = 0

            with torch.no_grad():
                for x, y, _ in val_loader:

                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits, _, local_features, global_features  = model(x)
                    ce_loss = nn.CrossEntropyLoss()(logits, y)
                    val_loss += ce_loss.item()

            train_loss = total_loss / len(train_loader)
            val_loss = val_loss / len(val_loader)

            print(f"Epoch {epoch} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")
        
            
            scheduler.step(val_loss)

            # early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_patience:
                print("Early stopping")
                break

        
        # ================= TEST =================
        
        temporal_weights = model.local.temporal_conv[0].weight.data
        np.save(f"temporal_weights_subject_{test_subject}.npy",
        temporal_weights.cpu().numpy())
        # guardar embeddings
        all_embeddings = []
        all_labels_emb = []
        all_subjects_emb = []
        all_preds_emb = []
        all_local_features = []
        all_global_features = []
        model.eval()

        with torch.no_grad():

            for x, y, s in test_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits, embeddings, local_features, global_features = model(x)

                preds = torch.argmax(logits, dim=1)

                all_embeddings.append(embeddings.cpu().numpy())
                all_labels_emb.append(y.cpu().numpy())
                all_subjects_emb.append(s.cpu().numpy())
                all_preds_emb.append(preds.cpu().numpy())
                all_local_features.append(local_features.cpu().numpy())
                all_global_features.append(global_features.cpu().numpy())

        # concatenar
        all_embeddings = np.concatenate(all_embeddings, axis=0)
        all_labels_emb = np.concatenate(all_labels_emb, axis=0)
        all_subjects_emb = np.concatenate(all_subjects_emb, axis=0)
        all_preds_emb = np.concatenate(all_preds_emb, axis=0)
        all_local_features = np.concatenate(all_local_features,axis=0)
        all_global_features = np.concatenate(all_global_features,axis=0)


        # guardar
        np.save(f"embeddings_subject_{test_subject}.npy", all_embeddings)
        np.save(f"labels_subject_{test_subject}.npy", all_labels_emb)
        np.save(f"subjects_subject_{test_subject}.npy", all_subjects_emb)
        np.save(f"preds_subject_{test_subject}.npy", all_preds_emb)
        np.save(f"all_local_features_{test_subject}.npy", all_local_features)
        np.save(f"all_global_features_{test_subject}.npy", all_global_features)
        # evaluar
        acc = evaluate_subject_level(model, test_loader)

        all_accs.append(acc)
  

    # ================= RESULTADOS FINALES =================
    print("\n==== RESULTADOS FINALES ====")
    print("Accuracies:", all_accs)
    print("Mean:", np.mean(all_accs))
    print("Std:", np.std(all_accs))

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

                    raw.pick("eeg")

                    eeg = raw.get_data().astype(np.float32)

                    # Normalización por canal
                    eeg = (eeg - np.mean(eeg, axis=1, keepdims=True)) / (np.std(eeg, axis=1, keepdims=True) + 1e-8)

                    segments = segment_signal(eeg, window_size, step)

                    all_data.extend(segments)
                    all_labels.extend([label] * len(segments))
                    all_subjects.extend([subject] * len(segments))

    return (np.array(all_data),np.array(all_labels), np.array(all_subjects))