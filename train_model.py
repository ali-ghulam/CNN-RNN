"""
Hybrid CNN-RNN model for Epigenetic Protein (EP) vs Non-Epigenetic Protein (Non-EP)
classification, following the architecture in Figure 1:
  Input -> Conv1D (Convolutional layer) -> MaxPooling1D (Pooling layer)
        -> LSTM (Recurrent Neural Network) -> Dense (Fully Connected layer)
        -> Output layer (EP / Non-EP)

Feature extraction: AAC, DPC, PseAAC, DDE (features.py)

NOTE on data: Training_dataset.txt (13,282 seqs) has NO class labels -- only
bare UniProt accessions. Testing_dataset.txt is labeled (821 seqs tagged '|1',
432 tagged '|2'). Since the training file cannot be labeled, this script uses
the labeled Testing_dataset.txt as the full labeled corpus and performs its
own stratified 80/20 train/test split. Label '1' is treated as Epigenetic
Protein (EP) and '2' as Non-Epigenetic (Non-EP) (positive class listed first
by convention) -- flagged clearly in the output.
"""
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, matthews_corrcoef, roc_auc_score,
                              confusion_matrix, classification_report)

from features import extract_all, clean_seq

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def parse_fasta(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    entries = [e for e in content.split('>') if e.strip()]
    records = []
    for e in entries:
        lines = e.replace('\r', '').split('\n')
        header = lines[0].strip()
        seq = ''.join(l.strip() for l in lines[1:])
        seq = re.sub(r'[^A-Za-z]', '', seq)
        records.append((header, seq))
    return records


def load_labeled(path):
    records = parse_fasta(path)
    data = []
    for header, seq in records:
        if '|' not in header:
            continue
        acc, lab = header.split('|', 1)
        seq = clean_seq(seq)
        if len(seq) == 0:
            continue
        label = 1 if lab.strip() == '1' else 0  # 1=EP, 0=Non-EP
        data.append((acc, seq, label))
    return data


print("=" * 70)
print("Loading labeled dataset (Testing_dataset.txt)")
print("=" * 70)
data = load_labeled('/mnt/user-data/uploads/Testing_dataset.txt')
print(f"Total labeled sequences: {len(data)}")
n_pos = sum(1 for _, _, l in data if l == 1)
n_neg = sum(1 for _, _, l in data if l == 0)
print(f"  Epigenetic (EP, label=1):     {n_pos}")
print(f"  Non-Epigenetic (Non-EP, label=0): {n_neg}")

accs = [d[0] for d in data]
seqs = [d[1] for d in data]
labels = np.array([d[2] for d in data])

print("\n" + "=" * 70)
print("Extracting features: AAC, DPC, DDE, PseAAC")
print("=" * 70)
feat_lists = {'AAC': [], 'DPC': [], 'DDE': [], 'PseAAC': []}
for i, s in enumerate(seqs):
    f = extract_all(s, lam=5)
    for k in feat_lists:
        feat_lists[k].append(f[k])
    if (i + 1) % 300 == 0:
        print(f"  processed {i+1}/{len(seqs)}")

for k in feat_lists:
    feat_lists[k] = np.array(feat_lists[k])
    print(f"  {k}: shape {feat_lists[k].shape}")

# Concatenate all four feature sets to form the full feature vector fed to the model
X_full = np.concatenate([feat_lists['AAC'], feat_lists['DPC'],
                          feat_lists['DDE'], feat_lists['PseAAC']], axis=1)
X_full = np.nan_to_num(X_full, nan=0.0, posinf=0.0, neginf=0.0)
print(f"\nCombined feature matrix shape: {X_full.shape}")

print("\n" + "=" * 70)
print("Stratified 80/20 train/test split (own split, since Training_dataset.txt is unlabeled)")
print("=" * 70)
X_train, X_test, y_train, y_test, acc_train, acc_test = train_test_split(
    X_full, labels, accs, test_size=0.20, stratify=labels, random_state=RANDOM_STATE
)
print(f"Train: {len(y_train)}  (EP={sum(y_train==1)}, Non-EP={sum(y_train==0)})")
print(f"Test:  {len(y_test)}  (EP={sum(y_test==1)}, Non-EP={sum(y_test==0)})")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# reshape to (samples, timesteps, 1) for Conv1D + RNN
X_train_r = X_train_s.reshape((X_train_s.shape[0], X_train_s.shape[1], 1)).astype('float32')
X_test_r = X_test_s.reshape((X_test_s.shape[0], X_test_s.shape[1], 1)).astype('float32')

print("\n" + "=" * 70)
print("Building Hybrid CNN-RNN model (Figure 1 architecture)")
print("=" * 70)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

tf.random.set_seed(RANDOM_STATE)

n_features = X_train_r.shape[1]

model = models.Sequential([
    layers.Input(shape=(n_features, 1)),
    # Convolutional layer
    layers.Conv1D(64, kernel_size=5, activation='relu', padding='same'),
    layers.BatchNormalization(),
    # Pooling layer
    layers.MaxPooling1D(pool_size=2),
    layers.Conv1D(32, kernel_size=5, activation='relu', padding='same'),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.3),
    # Recurrent Neural Network
    layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
    # Fully Connected layer
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(32, activation='relu'),
    # Output layer: EP or Non-EP
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss='binary_crossentropy',
              metrics=['accuracy'])
model.summary()

early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10,
                                      restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                         patience=5, min_lr=1e-6)

print("\n" + "=" * 70)
print("Training")
print("=" * 70)
history = model.fit(
    X_train_r, y_train,
    validation_split=0.15,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=2
)

print("\n" + "=" * 70)
print("Evaluating on independent test set")
print("=" * 70)
y_prob = model.predict(X_test_r, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall (Sensitivity): {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"MCC:       {mcc:.4f}")
print(f"AUC:       {auc:.4f}")
print("\nConfusion matrix:")
print(cm)
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=['Non-EP', 'EP']))

# Save model and history
model.save('/home/claude/epigenetic_model/cnn_rnn_ep_model.keras')
np.save('/home/claude/epigenetic_model/history.npy', history.history)

import json
metrics = {
    'accuracy': float(acc), 'precision': float(prec), 'recall': float(rec),
    'f1': float(f1), 'mcc': float(mcc), 'auc': float(auc),
    'confusion_matrix': cm.tolist(),
    'n_train': int(len(y_train)), 'n_test': int(len(y_test)),
    'train_pos': int(sum(y_train == 1)), 'train_neg': int(sum(y_train == 0)),
    'test_pos': int(sum(y_test == 1)), 'test_neg': int(sum(y_test == 0)),
}
with open('/home/claude/epigenetic_model/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("\nSaved model, training history, and metrics.")
