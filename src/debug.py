import os
import tensorflow as tf
import numpy as np

# --- CONFIGURATION ---
BASE_PATH = '/media/iiita/DriveA/Mtech/Lova/DeepFakeDetection'
TEST_DIR = os.path.join(BASE_PATH, 'data/test')
MODEL_PATH = os.path.join(BASE_PATH, 'weights/final_sida_model.keras')
TARGET_NAMES = ['real', 'synthetic', 'tampered']

def run_debug():
    print("\n" + "="*40)
    print("SIDA MODEL DEBUGGER")
    print("="*40)

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        return
    
    # Load model
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    
    # 1. Check Weights Mean (Random vs Trained)
    w_mean = np.mean(model.get_weights()[0])
    print(f"[1] Weights Mean: {w_mean:.8f}")

    # 2. Check Data Loading & Pixel Range
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, 
        class_names=TARGET_NAMES, 
        image_size=(480, 480), 
        batch_size=5, 
        shuffle=True
    )
    
    img_batch, label_batch = next(iter(test_ds))
    print(f"[2] Raw Pixel Range: {np.min(img_batch)} to {np.max(img_batch)}")

    # 3. Test Prediction with Normalization
    # EfficientNetV2-L usually needs [-1, 1]
    norm_batch = (tf.cast(img_batch, tf.float32) / 128.0) - 1.0
    preds = model.predict(norm_batch, verbose=0)
    
    print("\n[3] Test Predictions (Target vs Pred):")
    for i in range(5):
        t = TARGET_NAMES[label_batch[i]]
        p = TARGET_NAMES[np.argmax(preds[i])]
        print(f"    Sample {i}: True={t:10} | Predicted={p}")
    print("="*40)

if __name__ == "__main__":
    run_debug()
