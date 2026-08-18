import os
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

# --- DIRECTORY CONFIGURATION ---
BASE_PATH = '/media/iiita/DriveA/Mtech/Lova/DeepFakeDetection'
TEST_DIR = os.path.join(BASE_PATH, 'data/test')
MODEL_PATH = os.path.join(BASE_PATH, 'weights/final_sida_model.keras')
RESULTS_DIR = os.path.join(BASE_PATH, 'results')

IMG_SIZE = (480, 480) 
BATCH_SIZE = 128  

# Explicitly defining these 3 folders ensures 'masks' is ignored
TARGET_NAMES = ['real', 'synthetic', 'tampered']

def run_evaluation():
    # Detect GPUs (RTX 4090s)
    strategy = tf.distribute.MirroredStrategy()
    print(f"Number of devices in use: {strategy.num_replicas_in_sync}")
    
    with strategy.scope():
        if not os.path.exists(MODEL_PATH):
            print(f"ERROR: Model file not found at {MODEL_PATH}")
            return
        
        print("Loading SIDA Model...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        
        # Verify the weights mean to ensure the model isn't 'empty'
        w_mean = np.mean(model.get_weights()[0])
        print(f"Model Integrity Check - Weights Mean: {w_mean:.6f}")

    # Load images and filter out the 'masks' folder automatically
    print("Loading dataset (Filtering for real, synthetic, tampered)...")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels='inferred',
        label_mode='int',
        class_names=TARGET_NAMES, 
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    # Apply official EfficientNetV2 scaling (matches training)
    test_ds = test_ds.map(lambda x, y: (preprocess_input(x), y))
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    print(f"Inference starting on {len(test_ds) * BATCH_SIZE} estimated images...")
    predictions = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    
    # Collect true labels from the dataset for the report
    y_true = np.concatenate([y for x, y in test_ds], axis=0)

    # Generate detailed Classification Report
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=TARGET_NAMES, 
        digits=4
    )
    
    print("\nEvaluation Results:")
    print("-" * 30)
    print(report)

    # Save the report to the results folder
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_file = os.path.join(RESULTS_DIR, 'detection_report.txt')
    with open(report_file, 'w') as f:
        f.write(report)
    print(f"\n[DONE] Report saved to: {report_file}")

if __name__ == "__main__":
    # Prevent GPU memory fragmentation
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    run_evaluation()
