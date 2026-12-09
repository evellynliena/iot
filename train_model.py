import os
import glob
import numpy as np
import librosa
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, Input, BatchNormalization, SpatialDropout2D
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.utils import to_categorical


DATASET_PATH = r"C:\Untidar\Project\IOT SENTIO\dataset iot"

emotion_map = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry"
}


SAMPLE_RATE = 22050
N_MELS = 128
MAX_LEN = 216

features = []
labels = []

def extract_features_with_augmentation(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=3.0, offset=0.2)
    
    def get_mel(y_audio):
        mel_spec = librosa.feature.melspectrogram(y=y_audio, sr=sr, n_mels=N_MELS, n_fft=2048, hop_length=512)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        if mel_spec_db.shape[1] < MAX_LEN:
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, MAX_LEN - mel_spec_db.shape[1])), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :MAX_LEN]
        return mel_spec_db

    mels = [get_mel(audio)]
    
    try:
        audio_pitched = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=1.5)
        mels.append(get_mel(audio_pitched))
    except:
        pass

    return mels

files = glob.glob(os.path.join(DATASET_PATH, "Actor_*", "*.wav"))

print(f"Memproses {len(files)} file audio...")
for file in files:
    filename = os.path.basename(file)
    parts = filename.split("-")

    if len(parts) < 7:
        continue

    emotion_code = parts[2]
    if emotion_code not in emotion_map:
        continue

    emotion_label = emotion_map[emotion_code]

    try:
        mels_list = extract_features_with_augmentation(file)
        for mel in mels_list:
            features.append(mel)
            labels.append(emotion_label)
            
            if emotion_label == "happy":
                features.append(mel)
                labels.append(emotion_label)
    except Exception as error:
        print("Error:", file, error)

print("Total sampel setelah augmentasi:", len(features))

X = np.array(features)
y = np.array(labels)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, 
    test_size=0.2, 
    random_state=42, 
    stratify=y_encoded
)

X_train = (X_train - X_train.min()) / (X_train.max() - X_train.min() + 1e-6)
X_test = (X_test - X_test.min()) / (X_test.max() - X_test.min() + 1e-6)

X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

y_train_cat = to_categorical(y_train, num_classes=len(encoder.classes_))
y_test_cat = to_categorical(y_test, num_classes=len(encoder.classes_))

weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
class_weights = dict(zip(np.unique(y_train), weights))

print("Classes:", encoder.classes_)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3])),

    Conv2D(64, (3, 3), padding='same', activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.2),

    Conv2D(128, (3, 3), padding='same', activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.25),

    Conv2D(256, (3, 3), padding='same', activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.3),

    Conv2D(512, (3, 3), padding='same', activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.35),

    Flatten(),

    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),

    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

lr_reduction = ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5, min_lr=1e-6, verbose=1)
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)

history = model.fit(
    X_train,
    y_train_cat,
    epochs=70,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[lr_reduction, early_stopping]
)

loss, accuracy = model.evaluate(X_test, y_test_cat)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

model.save("emotion_model_ultimate.keras")
np.save("emotion_labels_ultimate.npy", encoder.classes_)

print("Model Ultimate berhasil disimpan!")
