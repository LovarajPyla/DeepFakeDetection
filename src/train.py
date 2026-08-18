import os
# Force TensorFlow to use GPU 1
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 

import tensorflow as tf
from model_lib import build_model
from tensorflow.keras import optimizers, callbacks

# --- GPU setup ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"Running on: {gpus}")

# --- Data Loading ---
BATCH_SIZE = 32
IMG_SIZE = (480, 480) 

# --- CRITICAL FIX 1: Point to the actual data directory ---
DATA_DIR = './data' 

# --- CRITICAL FIX 2: Define class names to ignore the 'masks' folder ---
CLASSES = ['real', 'synthetic', 'tampered']

print("Loading Dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    f'{DATA_DIR}/train',
    class_names=CLASSES, # Explicitly ignore masks
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    f'{DATA_DIR}/val',
    class_names=CLASSES, # Explicitly ignore masks
    shuffle=False,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    label_mode='categorical'
)

# Performance optimization
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# --- Model Building ---
model, backbone = build_model()

# --- Callbacks ---
checkpoint = callbacks.ModelCheckpoint(
    './weights/best_sida.weights.h5', 
    monitor='val_accuracy', 
    save_best_only=True, 
    save_weights_only=True, 
    verbose=1
)
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)

my_callbacks = [checkpoint, early_stop, reduce_lr]

# --- Phase 1: Warm-up ---
print("\n>>> Phase 1: Warm-up (5 Epochs)")
backbone.trainable = False
model.compile(optimizer=optimizers.Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    callbacks=my_callbacks
)

# --- Phase 2: Fine-Tuning ---
print("\n>>> Phase 2: Fine-Tuning (50 Epochs)")
backbone.trainable = True
# Using a slightly higher LR for the start of fine-tuning, but 1e-6 is safe
model.compile(optimizer=optimizers.Adam(1e-6), loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=my_callbacks
)

# --- Final Save ---
print("\n>>> Saving Final Model...")
model.save('./weights/final_sida_model.keras')
print("Training Complete!")
