import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, LayerNormalization
from tensorflow.keras.layers import MultiHeadAttention, Add, GlobalAveragePooling1D
from tensorflow.keras.layers import BatchNormalization, Embedding
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

# Reproducibilidad
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)



def load_dataset(pickle_path):
    """Carga el dataframe generado por create_dicenet_dataset."""
    dataset = pd.read_pickle(pickle_path)
    print("Columnas:", dataset.columns.tolist())
    print("Shape:", dataset.shape)
    print("Distribución de clases:\n", dataset["label"].value_counts())
    return dataset


def dataframe_to_arrays(dataset, feature1, feature2):
    X_list, y_list, subj_list = [], [], []

    for i in range(len(dataset)):
        feat1 = np.array(dataset[feature1].iloc[i])      # (T, bands, channels)
        feat2 = np.array(dataset[feature2].iloc[i])  # (T, bands, channels)

        feat1_flat = feat1.reshape(feat1.shape[0], -1)       # (T, bands*channels)
        feat2_flat = feat2.reshape(feat2.shape[0], -1) # (T, bands*channels)

        combined = np.concatenate([feat1_flat, feat2_flat], axis=-1)  # (T, 2*bands*channels)

        X_list.append(combined)
        y_list.append(dataset["label"].iloc[i])
        subj_list.append(dataset["subj"].iloc[i])

    X = np.stack(X_list, axis=0)
    y = np.array(y_list)
    subject_ids = np.array(subj_list)

    return X, y, subject_ids


def check_shapes_consistency(dataset, expected_shape, feature1, feature2):
    """Verifica que todos los sujetos tengan la misma forma en power/psd."""
    ok = True
    for i in range(len(dataset)):
        p_shape = np.array(dataset[feature1].iloc[i]).shape
        e_shape = np.array(dataset[feature2].iloc[i]).shape
        if p_shape != expected_shape or e_shape != expected_shape:
            print(f"⚠️ Sujeto {dataset['subj'].iloc[i]} difiere: {feature1}={p_shape}, {feature2}={e_shape}")
            ok = False
    print("¿Todas las formas consistentes?", ok)
    return ok


# ==============================================================================
# 2. MODELO D: LSTM
# ==============================================================================

def build_lstm_model(
    input_shape,
    lstm_units_1=16,
    lstm_units_2=8,
    dropout_rate=0.3,
    learning_rate=1e-3
):
    """
    LSTM para clasificación binaria.

    Arquitectura:

    LSTM(32, return_sequences=True)
        ↓
    Dropout
        ↓
    LSTM(16)
        ↓
    Dropout
        ↓
    Dense(1, sigmoid)
    """

    model = Sequential([

        # Primera LSTM
        LSTM(
            lstm_units_1,
            return_sequences=True,
            input_shape=input_shape
        ),

        Dropout(
            dropout_rate
        ),

        # Segunda LSTM
        LSTM(
            lstm_units_2,
            return_sequences=False
        ),

        Dropout(
            dropout_rate
        ),

        # Clasificación binaria
        Dense(
            1,
            activation='sigmoid'
        )
    ])

    # Adam con learning rate configurable
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


# ==============================================================================
# 3. MODELO E: TRANSFORMER ENCODER
# ==============================================================================
'''
def transformer_encoder_block(inputs, num_heads=16, key_dim=64, ff_dim=1024, dropout_rate=0.2):
    """Multi-Head Attention -> Add&Norm -> FFPN -> Add&Norm"""
    attn_output, attn_weights = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout_rate)(inputs, inputs, return_attention_scores=True)

    x = Add()([inputs, attn_output])
    x = LayerNormalization(epsilon=1e-6)(x)

    ffn = Dense(ff_dim, activation='relu')(x)
    ffn = Dropout(dropout_rate)(ffn)
    ffn = Dense(inputs.shape[-1])(ffn)

    x = Add()([x, ffn])
    x = LayerNormalization(epsilon=1e-6)(x)

    return x, attn_weights


def build_transformer_model(input_shape, num_heads=16, key_dim=64,
                             ff_dim=1024, dropout_rate=0.2):
    """
    input_shape: (timesteps, features)
    Arquitectura:
        Positional Encoding
        MultiHeadAttention(16 heads) -> Add&Norm
        FFPN (Dense 1024 relu -> Dropout 20% -> Dense)  -> Add&Norm
        GlobalAveragePooling1D -> BatchNorm
        Dense(1, sigmoid)
    """
    inputs = Input(shape=input_shape)

    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    pos_embedding = Embedding(input_dim=input_shape[0], output_dim=input_shape[1])(positions)
    x = inputs + pos_embedding

    x, _ = transformer_encoder_block(
        x, num_heads=num_heads, key_dim=key_dim,
        ff_dim=ff_dim, dropout_rate=dropout_rate
    )

    x = GlobalAveragePooling1D()(x)
    x = BatchNormalization()(x)

    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inputs, outputs=outputs, name="EEG_Transformer_Encoder")
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model
'''



def transformer_encoder_block(
    inputs,
    num_heads=16,
    key_dim=64,
    ff_dim=1024,
    dropout_rate=0.2
):
    """
    Transformer Encoder Block

    Flujo:
    Multi-Head Self-Attention
        ↓
    Residual Connection + LayerNorm
        ↓
    Feed-Forward Positional Network (FFPN)
        ↓
    Residual Connection + LayerNorm

    Parameters
    ----------
    inputs : Tensor
        Forma: (batch, timesteps, features)

    num_heads : int
        Número de cabezas de atención.

    key_dim : int
        Dimensión de cada cabeza.

    ff_dim : int
        Dimensión interna de la FFPN.

    dropout_rate : float
        Tasa de dropout.

    Returns
    -------
    x : Tensor
        Representación transformada.

    attn_weights : Tensor
        Pesos de atención.
    """

    # =====================================================
    # 1. Multi-Head Self-Attention
    # =====================================================

    attention_layer = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout_rate
    )

    attn_output, attn_weights = attention_layer(
        inputs,
        inputs,
        return_attention_scores=True
    )

    # =====================================================
    # 2. Residual Connection + Layer Normalization
    # =====================================================

    x = Add()([
        inputs,
        attn_output
    ])

    x = LayerNormalization(
        epsilon=1e-6
    )(x)

    # =====================================================
    # 3. Feed-Forward Positional Network (FFPN)
    # =====================================================

    ffn = Dense(
        ff_dim,
        activation='relu'
    )(x)

    ffn = Dropout(
        dropout_rate
    )(ffn)

    # Regresa a la dimensión original
    ffn = Dense(
        inputs.shape[-1]
    )(ffn)

    # =====================================================
    # 4. Segunda Residual Connection + LayerNorm
    # =====================================================

    x = Add()([
        x,
        ffn
    ])

    x = LayerNormalization(
        epsilon=1e-6
    )(x)

    return x, attn_weights


def build_transformer_model(
    input_shape,
    num_heads=4,
    key_dim=32,
    ff_dim=256,
    dropout_rate=0.1
):
    """
    Transformer Encoder para clasificación binaria.

    Entrada:
        (timesteps, features)

    Para este proyecto:
        (20, 80)

    Arquitectura:

        Input
          ↓
        Positional Encoding
          ↓
        Multi-Head Self-Attention
          ↓
        Add + LayerNorm
          ↓
        Dense(1024, ReLU)
          ↓
        Dropout(0.2)
          ↓
        Dense(80)
          ↓
        Add + LayerNorm
          ↓
        Global Average Pooling
          ↓
        Batch Normalization
          ↓
        Dense(1, Sigmoid)
    """

    # =====================================================
    # Dimensiones de entrada
    # =====================================================

    timesteps = input_shape[0]
    features = input_shape[1]

    # =====================================================
    # 1. Input
    # =====================================================

    inputs = Input(
        shape=input_shape,
        name="EEG_features"
    )

    # =====================================================
    # 2. Positional Encoding
    # =====================================================

    positions = tf.range(
        start=0,
        limit=timesteps,
        delta=1
    )

    pos_embedding = Embedding(
        input_dim=timesteps,
        output_dim=features,
        name="positional_embedding"
    )(positions)

    # Añadir información posicional
    x = inputs + pos_embedding

    # =====================================================
    # 3. Transformer Encoder
    # =====================================================

    x, attention_weights = transformer_encoder_block(
        x,
        num_heads=num_heads,
        key_dim=key_dim,
        ff_dim=ff_dim,
        dropout_rate=dropout_rate
    )

    # =====================================================
    # 4. Global Average Pooling
    # =====================================================

    x = GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)

    # =====================================================
    # 5. Batch Normalization
    # =====================================================

    x = BatchNormalization(
        name="batch_normalization"
    )(x)

    # =====================================================
    # 6. Clasificación binaria
    # =====================================================

    outputs = Dense(
        1,
        activation='sigmoid',
        name="classification"
    )(x)

    # =====================================================
    # 7. Crear modelo
    # =====================================================

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="EEG_Transformer_Encoder"
    )

    # =====================================================
    # 8. Compilación
    # =====================================================
    optimizer = tf.keras.optimizers.Adam(
    learning_rate=1e-3
    )

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# ==============================================================================
# 4. PIPELINE LOSO (Leave-One-Subject-Out)
# ==============================================================================

def loso_cross_validation(build_model_fn, X, y, subject_ids,
                           epochs=100, batch_size=4, patience=10,
                           class_weight=None, verbose=0, **model_kwargs):
    """
    Ejecuta LOSO: en cada fold, un sujeto queda fuera para test
    y el resto se usa para entrenamiento.
    """
    unique_subjects = np.unique(subject_ids)
    results = []
    histories = []

    for test_subject in unique_subjects:
        train_mask = subject_ids != test_subject
        test_mask = subject_ids == test_subject

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]


        # Normalización (fit solo con train para evitar data leakage)
        n_train, t, f = X_train.shape
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train.reshape(-1, f)).reshape(n_train, t, f)
        X_test_scaled = scaler.transform(X_test.reshape(-1, f)).reshape(X_test.shape[0], t, f)

        # Modelo nuevo por fold (evita contaminación entre folds)
        model = build_model_fn(input_shape=(t, f), **model_kwargs)

        early_stop = EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)

        history = model.fit(
            X_train_scaled, y_train,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            class_weight=class_weight,
            verbose=verbose
        )

        loss, acc = model.evaluate(X_test_scaled, y_test, verbose=0)
        pred_prob = model.predict(X_test_scaled, verbose=0)
        pred_label = (pred_prob > 0.5).astype(int).flatten()

        results.append({
            "test_subject": test_subject,
            "true_label": int(y_test[0]),
            "pred_label": int(pred_label[0]),
            "pred_prob": float(pred_prob[0][0]),
            "loss": float(loss),
            "accuracy": float(acc)
        })
        histories.append(history)

        print(f"Sujeto {test_subject}: true={y_test[0]}, pred={pred_label[0]}, "
              f"prob={pred_prob[0][0]:.3f}")

    results_df = pd.DataFrame(results)
    print(f"\nAccuracy LOSO global: {results_df['accuracy'].mean():.4f}")
    return results_df, histories


# ==============================================================================
# 5. MÉTRICAS FINALES
# ==============================================================================

def evaluate_loso_results(results_df, model_name=""):
    y_true = results_df["true_label"].values
    y_pred = results_df["pred_label"].values
    y_prob = results_df["pred_prob"].values

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else None,
    }

    print(f"\n=== Métricas {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if v is not None else f"{k}: N/A")
    print(f"confusion_matrix:\n{cm}")

    metrics["confusion_matrix"] = cm
    return metrics


# LOSO con data augmentation
def augment_gaussian_noise(X, n_aug=2, noise_std=0.01):
    """
    Genera versiones aumentadas de X mediante ruido gaussiano.
    
    X: (n_subjects, time/features, n_features)
    n_aug: número de versiones adicionales por muestra
    noise_std: desviación estándar del ruido
    """
    X_aug = [X]

    for _ in range(n_aug):
        noise = np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=X.shape
        )
        X_aug.append(X + noise)

    return np.concatenate(X_aug, axis=0)


def loso_cross_validation_DA(build_model_fn, X, y, subject_ids,
    epochs=100,
    batch_size=4,
    patience=10,
    class_weight=None,
    verbose=0,
    augmentation=True,
    n_aug=2,
    noise_std=0.01,
    **model_kwargs
):


    unique_subjects = np.unique(subject_ids)
    results = []
    histories = []

    for test_subject in unique_subjects:

        # --------------------------------------------------
        # 1. Separar TRAIN / TEST
        # --------------------------------------------------
        train_mask = subject_ids != test_subject
        test_mask = subject_ids == test_subject

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        # --------------------------------------------------
        # 2. Normalización
        #    FIT solamente con TRAIN
        # --------------------------------------------------
        n_train, t, f = X_train.shape

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train.reshape(-1, f)
        ).reshape(n_train, t, f)

        X_test_scaled = scaler.transform(
            X_test.reshape(-1, f)
        ).reshape(X_test.shape[0], t, f)

        # --------------------------------------------------
        # 3. DATA AUGMENTATION
        #    SOLO TRAIN
        # --------------------------------------------------
        if augmentation:

            X_train_aug = augment_gaussian_noise(
                X_train_scaled,
                n_aug=n_aug,
                noise_std=noise_std
            )

            y_train_aug = np.tile(
                y_train,
                n_aug + 1
            )

        else:

            X_train_aug = X_train_scaled
            y_train_aug = y_train

        # --------------------------------------------------
        # Información del fold
        # --------------------------------------------------
        print(
            f"\nFold - Test subject: {test_subject}"
        )

        print(
            f"Train original: {X_train_scaled.shape}"
        )

        print(
            f"Train aumentado: {X_train_aug.shape}"
        )

        print(
            f"Test: {X_test_scaled.shape}"
        )

        # --------------------------------------------------
        # 4. Crear modelo NUEVO
        # --------------------------------------------------
        model = build_model_fn(
            input_shape=(t, f),
            **model_kwargs
        )

        # --------------------------------------------------
        # 5. Early stopping
        # --------------------------------------------------
        early_stop = EarlyStopping(
            monitor='loss',
            patience=patience,
            restore_best_weights=True
        )

        # --------------------------------------------------
        # 6. Entrenamiento
        # --------------------------------------------------
        history = model.fit(
            X_train_aug,
            y_train_aug,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            class_weight=class_weight,
            verbose=verbose
        )

        # --------------------------------------------------
        # 7. Evaluación en TEST
        #    IMPORTANTE: test NO aumentado
        # --------------------------------------------------
        loss, acc = model.evaluate(
            X_test_scaled,
            y_test,
            verbose=0
        )

        pred_prob = model.predict(
            X_test_scaled,
            verbose=0
        )

        pred_label = (
            pred_prob > 0.5
        ).astype(int).flatten()

        # --------------------------------------------------
        # 8. Guardar resultados
        # --------------------------------------------------
        results.append({
            "test_subject": test_subject,
            "true_label": int(y_test[0]),
            "pred_label": int(pred_label[0]),
            "pred_prob": float(pred_prob[0][0]),
            "loss": float(loss),
            "accuracy": float(acc)
        })

        histories.append(history)

        print(
            f"Sujeto {test_subject}: "
            f"true={y_test[0]}, "
            f"pred={pred_label[0]}, "
            f"prob={pred_prob[0][0]:.3f}"
        )

    # --------------------------------------------------
    # Resultados finales
    # --------------------------------------------------
    results_df = pd.DataFrame(results)

    print(
        f"\nAccuracy LOSO global: "
        f"{results_df['accuracy'].mean():.4f}"
    )

    return results_df, histories