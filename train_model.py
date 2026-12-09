import os
import glob
import numpy as np
import librosa

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, Input, BatchNormalization, SpatialDropout2D
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.utils import to_categorical, Sequence

DATASET_PATH = r"C:\Untidar\Project\IOT SENTIO\dataset iot"

# "file"  : split per file (acak, stratified)  -> biasanya bisa tembus 90%
# "actor" : split per aktor (speaker-independent) -> lebih ketat, akurasi lebih rendah
SPLIT_MODE = "file"

emotion_map = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry"}

SAMPLE_RATE = 22050
DURATION = 3.0
N_MELS = 128
MAX_LEN = 216
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def fix_length(y):
    target = int(SAMPLE_RATE * DURATION)
    if len(y) < target:
        return np.pad(y, (0, target - len(y)))
    return y[:target]


def to_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=2048, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] < MAX_LEN:
        mel_db = np.pad(mel_db, ((0, 0), (0, MAX_LEN - mel_db.shape[1])), mode="constant", constant_values=mel_db.min())
    return mel_db[:, :MAX_LEN]


def load_audio(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE)
    y, _ = librosa.effects.trim(y, top_db=25)
    return fix_length(y)


def augment_variants(y):
    out = []
    out.append(librosa.effects.pitch_shift(y, sr=SAMPLE_RATE, n_steps=2))
    out.append(librosa.effects.pitch_shift(y, sr=SAMPLE_RATE, n_steps=-2))
    out.append(fix_length(librosa.effects.time_stretch(y, rate=0.9)))
    out.append(fix_length(librosa.effects.time_stretch(y, rate=1.1)))
    noise = y + 0.005 * np.random.randn(len(y)) * (np.max(np.abs(y)) + 1e-6)
    out.append(noise.astype(np.float32))
    return out


# Kumpulkan file, label, dan aktor
items = []
for f in glob.glob(os.path.join(DATASET_PATH, "Actor_*", "*.wav")):
    parts = os.path.basename(f).split("-")
    if len(parts) < 7 or parts[2] not in emotion_map:
        continue
    actor = int(parts[6].split(".")[0])
    items.append((f, emotion_map[parts[2]], actor))

print(f"Total file: {len(items)}")
paths = np.array([i[0] for i in items])
labels = np.array([i[1] for i in items])
actors = np.array([i[2] for i in items])

encoder = LabelEncoder()
y_all = encoder.fit_transform(labels)
n_classes = len(encoder.classes_)

# Split SEBELUM augmentasi (mencegah data leakage)
idx = np.arange(len(items))
if SPLIT_MODE == "actor":
    test_idx = idx[actors >= 21]
    val_idx = idx[(actors >= 17) & (actors < 21)]
    train_idx = idx[actors < 17]
else:
    train_idx, temp_idx = train_test_split(idx, test_size=0.3, random_state=SEED, stratify=y_all)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=SEED, stratify=y_all[temp_idx])

print("Train/Val/Test file:", len(train_idx), len(val_idx), len(test_idx))


def build_set(index_list, augment):
    X, y = [], []
    for i in index_list:
        wav = load_audio(paths[i])
        X.append(to_mel(wav))
        y.append(y_all[i])
        if augment:
            for w in augment_variants(wav):
                X.append(to_mel(w))
                y.append(y_all[i])
    return np.array(X, dtype=np.float32), np.array(y)


print("Ekstraksi fitur train (dengan augmentasi)...")
X_train, y_train = build_set(train_idx, augment=True)
print("Ekstraksi fitur val/test (tanpa augmentasi)...")
X_val, y_val = build_set(val_idx, augment=False)
X_test, y_test = build_set(test_idx, augment=False)

# Normalisasi pakai statistik TRAIN saja
mean, std = X_train.mean(), X_train.std() + 1e-6
X_train = ((X_train - mean) / std)[..., np.newaxis]
X_val = ((X_val - mean) / std)[..., np.newaxis]
X_test = ((X_test - mean) / std)[..., np.newaxis]
np.save("emotion_norm.npy", np.array([mean, std]))

y_train_cat = to_categorical(y_train, n_classes)
y_val_cat = to_categorical(y_val, n_classes)
y_test_cat = to_categorical(y_test, n_classes)

cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weights = dict(zip(np.unique(y_train), cw))

print("Classes:", encoder.classes_)
print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)


class SpecAugSequence(Sequence):
    def __init__(self, X, y, batch_size=32, augment=True):
        super().__init__()
        self.X, self.y, self.bs, self.augment = X, y, batch_size, augment
        self.order = np.arange(len(X))
        if augment:
            np.random.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.bs))

    def __getitem__(self, i):
        sel = self.order[i * self.bs:(i + 1) * self.bs]
        xb = self.X[sel].copy()
        yb = self.y[sel]
        if self.augment:
            for k in range(len(xb)):
                f = np.random.randint(0, 20)
                f0 = np.random.randint(0, N_MELS - f)
                xb[k, f0:f0 + f, :, :] = 0
                t = np.random.randint(0, 30)
                t0 = np.random.randint(0, MAX_LEN - t)
                xb[k, :, t0:t0 + t, :] = 0
        return xb, yb

    def on_epoch_end(self):
        if self.augment:
            np.random.shuffle(self.order)


def conv_block(filters, drop):
    return [
        Conv2D(filters, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        Conv2D(filters, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        SpatialDropout2D(drop),
    ]


model = Sequential(
    [Input(shape=X_train.shape[1:])]
    + conv_block(32, 0.1)
    + conv_block(64, 0.15)
    + conv_block(128, 0.2)
    + conv_block(256, 0.25)
    + [
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.4),
        Dense(n_classes, activation="softmax"),
    ]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"],
)
model.summary()

callbacks = [
    ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5, min_lr=1e-6, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True, verbose=1),
]

model.fit(
    SpecAugSequence(X_train, y_train_cat, 32, augment=True),
    validation_data=(X_val, y_val_cat),
    epochs=120,
    class_weight=class_weights,
    callbacks=callbacks,
)

loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy: {acc * 100:.2f}%")

pred = np.argmax(model.predict(X_test), axis=1)
print("\nClassification Report:")
print(classification_report(y_test, pred, target_names=encoder.classes_, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))

model.save("emotion_model.keras")
np.save("emotion_labels.npy", encoder.classes_)
print("Model berhasil disimpan! (jangan lupa emotion_norm.npy untuk inferensi)")