# train_model.py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data/sequences")
MODEL_OUT = Path("models/model.h5")
SEQ_LENGTH = 30
IMG_SHAPE = (128,128,3)
BATCH_SIZE = 8
EPOCHS = 30

def load_data():
    X = []
    y = []
    labels = []
    for label_dir in DATA_DIR.iterdir():
        if not label_dir.is_dir(): continue
        lab = label_dir.name
        for npy in label_dir.glob("*.npy"):
            arr = np.load(npy)  # shape (seq_len, H, W, 3)
            if arr.shape[0] != SEQ_LENGTH:
                continue
            X.append(arr / 255.0)
            y.append(lab)
            labels.append(lab)
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y

def build_model(num_classes):
    # small CNN for per-frame feature extraction
    frame_input = layers.Input(shape=(SEQ_LENGTH, *IMG_SHAPE))  # (T, H, W, C)
    # TimeDistributed small convnet
    x = layers.TimeDistributed(layers.Conv2D(16, (3,3), activation='relu'))(frame_input)
    x = layers.TimeDistributed(layers.MaxPooling2D((2,2)))(x)
    x = layers.TimeDistributed(layers.Conv2D(32, (3,3), activation='relu'))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D((2,2)))(x)
    x = layers.TimeDistributed(layers.Conv2D(64, (3,3), activation='relu'))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D((2,2)))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    x = layers.TimeDistributed(layers.Dense(128, activation='relu'))(x)
    x = layers.LSTM(128, return_sequences=False)(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=frame_input, outputs=out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    X, y = load_data()
    if len(X)==0:
        print("No data found. Run capture_data.py first.")
        return
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    num_classes = len(le.classes_)
    print("Classes:", le.classes_)

    X_train, X_val, y_train, y_val = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_OUT.as_posix(), save_best_only=True, monitor='val_accuracy'),
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)
    ]

    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS,
              batch_size=BATCH_SIZE, callbacks=callbacks)

    # save label encoder
    np.save("models/labels.npy", le.classes_)
    print("Model saved to", MODEL_OUT)

if __name__ == "__main__":
    main()
