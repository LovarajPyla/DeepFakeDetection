import os
import warnings
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

# ==========================================================
# MANUAL GPU SELECTION
# ==========================================================
GPU_ID = input(
    "\nEnter GPU ID to use (0 / 1 / -1 for CPU): "
).strip()

os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID

# ==========================================================
# SILENCE WARNINGS & LOGS
# ==========================================================
warnings.filterwarnings("ignore", category=UserWarning)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ==========================================================
# CONFIGURATION
# ==========================================================
MODEL_PATH = './weights/final_sida_model.keras'

IMG_SIZE = (480, 480)

CLASSES = [
    'real',
    'synthetic',
    'tampered'
]

# ==========================================================
# GRAD-CAM FUNCTION
# ==========================================================
def get_gradcam_heatmap(model, img_tensor, class_index):

    try:

        # --------------------------------------------------
        # FIND EFFICIENTNETV2 BACKBONE
        # --------------------------------------------------
        backbone = None

        for layer in model.layers:

            if 'efficientnetv2' in layer.name.lower():

                backbone = layer

                break

        if backbone is None:

            backbone = model

        # --------------------------------------------------
        # LAST CONVOLUTION LAYER
        # --------------------------------------------------
        last_conv_layer = backbone.get_layer(
            "top_activation"
        )

        # --------------------------------------------------
        # CREATE GRADCAM MODEL
        # --------------------------------------------------
        grad_model = tf.keras.Model(
            inputs=backbone.input,
            outputs=[
                last_conv_layer.output,
                backbone.output
            ]
        )

        # --------------------------------------------------
        # COMPUTE GRADIENTS
        # --------------------------------------------------
        with tf.GradientTape() as tape:

            conv_outputs, predictions = grad_model(
                img_tensor
            )

            loss = predictions[:, class_index]

        # --------------------------------------------------
        # GET GRADIENTS
        # --------------------------------------------------
        grads = tape.gradient(
            loss,
            conv_outputs
        )[0]

        # --------------------------------------------------
        # FEATURE MAPS
        # --------------------------------------------------
        output = conv_outputs[0]

        # --------------------------------------------------
        # GUIDED GRADCAM
        # --------------------------------------------------
        gate_f = tf.cast(
            output > 0,
            tf.float32
        )

        gate_r = tf.cast(
            grads > 0,
            tf.float32
        )

        guided_grads = (
            tf.cast(output, tf.float32)
            * gate_f
            * tf.cast(grads, tf.float32)
            * gate_r
        )

        # --------------------------------------------------
        # CHANNEL WEIGHTS
        # --------------------------------------------------
        weights = tf.reduce_mean(
            guided_grads,
            axis=(0, 1)
        )

        # --------------------------------------------------
        # GENERATE CAM
        # --------------------------------------------------
        cam = np.dot(
            output,
            weights
        )

        # --------------------------------------------------
        # RESIZE
        # --------------------------------------------------
        cam = cv2.resize(
            cam,
            (
                IMG_SIZE[0],
                IMG_SIZE[1]
            )
        )

        # --------------------------------------------------
        # RELU
        # --------------------------------------------------
        cam = np.maximum(
            cam,
            0
        )

        # --------------------------------------------------
        # NORMALIZE
        # --------------------------------------------------
        heatmap = cam / (
            np.max(cam) + 1e-10
        )

        return heatmap

    except Exception as e:

        print(f"\nGradCAM Error: {e}")

        return None

# ==========================================================
# MAIN FUNCTION
# ==========================================================
def main():

    # ------------------------------------------------------
    # CHECK MODEL
    # ------------------------------------------------------
    if not os.path.exists(MODEL_PATH):

        print(
            f"\nERROR: Model not found at:\n{MODEL_PATH}"
        )

        return

    # ------------------------------------------------------
    # LOAD MODEL
    # ------------------------------------------------------
    print("\nLoading model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Model loaded successfully!")

    # ------------------------------------------------------
    # INPUT IMAGE
    # ------------------------------------------------------
    img_path = input(
        "\nEnter image path to test: "
    ).strip()

    if not os.path.exists(img_path):

        print("\nInvalid image path!")

        return

    # ------------------------------------------------------
    # READ IMAGE
    # ------------------------------------------------------
    original_img = cv2.imread(img_path)

    if original_img is None:

        print("\nCould not read image!")

        return

    # ------------------------------------------------------
    # RGB CONVERSION
    # ------------------------------------------------------
    img_rgb = cv2.cvtColor(
        original_img,
        cv2.COLOR_BGR2RGB
    )

    # ------------------------------------------------------
    # RESIZE IMAGE
    # ------------------------------------------------------
    img_resized = cv2.resize(
        img_rgb,
        IMG_SIZE
    )

    # ------------------------------------------------------
    # PREPROCESS INPUT
    # ------------------------------------------------------
    img_input = np.expand_dims(
        img_resized,
        axis=0
    )

    img_input = preprocess_input(
        img_input
    )

    # ------------------------------------------------------
    # MODEL PREDICTION
    # ------------------------------------------------------
    preds = model.predict(
        img_input,
        verbose=0
    )[0]

    class_idx = np.argmax(preds)

    label = CLASSES[class_idx]

    confidence = preds[class_idx] * 100

    # ------------------------------------------------------
    # TERMINAL OUTPUT
    # ------------------------------------------------------
    print("\n==============================")
    print("      PREDICTION RESULTS")
    print("==============================")

    print(
        f"\nPredicted Output : {label.upper()}"
    )

    print(
        f"Confidence       : {confidence:.2f}%"
    )

    # ------------------------------------------------------
    # DEFAULT DISPLAY IMAGE
    # ------------------------------------------------------
    display_img = img_rgb.copy()

    # ------------------------------------------------------
    # APPLY HEATMAP ONLY FOR TAMPERED
    # ------------------------------------------------------
    if label == 'tampered':

        print(
            "\nGenerating GradCAM heatmap..."
        )

        heatmap = get_gradcam_heatmap(
            model,
            img_input,
            class_idx
        )

        if heatmap is not None:

            # ----------------------------------------------
            # RESIZE HEATMAP
            # ----------------------------------------------
            heatmap_resized = cv2.resize(
                heatmap,
                (
                    original_img.shape[1],
                    original_img.shape[0]
                )
            )

            # ----------------------------------------------
            # CONVERT TO UINT8
            # ----------------------------------------------
            heatmap_uint8 = np.uint8(
                255 * heatmap_resized
            )

            # ----------------------------------------------
            # APPLY COLORMAP
            # ----------------------------------------------
            heatmap_color = cv2.applyColorMap(
                heatmap_uint8,
                cv2.COLORMAP_JET
            )

            # ----------------------------------------------
            # OVERLAY HEATMAP
            # ----------------------------------------------
            overlay = cv2.addWeighted(
                original_img,
                0.55,
                heatmap_color,
                0.45,
                0
            )

            display_img = cv2.cvtColor(
                overlay,
                cv2.COLOR_BGR2RGB
            )

    # ------------------------------------------------------
    # EXPLANATION
    # ------------------------------------------------------
    print("\n")

    if label == 'real':

        print("EXPLANATION:")
        print(
            "The model detects natural textures"
        )
        print(
            "and authentic image statistics."
        )

    elif label == 'synthetic':

        print("EXPLANATION:")
        print(
            "The model detects AI-generated"
        )
        print(
            "artifacts and structural anomalies."
        )

    else:

        print("EXPLANATION:")
        print(
            "The model highlights manipulated"
        )
        print(
            "regions and tampering artifacts."
        )

    print("\n")

    # ------------------------------------------------------
    # IMAGE NAME
    # ------------------------------------------------------
    image_name = os.path.basename(img_path)

    # ------------------------------------------------------
    # CREATE FIGURE
    # ------------------------------------------------------
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 7)
    )

    # ======================================================
    # LEFT : ORIGINAL IMAGE
    # ======================================================
    axes[0].imshow(img_rgb)

    axes[0].set_title(
        f"Original Image\n{image_name}",
        fontsize=12,
        pad=15
    )

    axes[0].axis('off')

    # ======================================================
    # RIGHT : OUTPUT IMAGE
    # ======================================================
    axes[1].imshow(display_img)

    if label == 'tampered':

        pred_title = (
            f"Tampered Region Localization\n"
            f"Prediction: {label.upper()} "
            f"({confidence:.2f}%)"
        )

    else:

        pred_title = (
            f"Predicted Output\n"
            f"{label.upper()} "
            f"({confidence:.2f}%)"
        )

    axes[1].set_title(
        pred_title,
        fontsize=12,
        pad=15
    )

    axes[1].axis('off')

    # ------------------------------------------------------
    # REMOVE FIGURE-1 TITLE
    # ------------------------------------------------------
    try:

        fig.canvas.manager.set_window_title(
            f"Deepfake Detection - {image_name}"
        )

    except:

        pass

    # ------------------------------------------------------
    # LAYOUT
    # ------------------------------------------------------
    plt.tight_layout(
        pad=3.0
    )

    plt.show()

# ==========================================================
# ENTRY POINT
# ==========================================================
if __name__ == "__main__":

    # ------------------------------------------------------
    # ENABLE GPU MEMORY GROWTH
    # ------------------------------------------------------
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:

        for gpu in gpus:

            try:

                tf.config.experimental.set_memory_growth(
                    gpu,
                    True
                )

            except RuntimeError:

                pass

    # ------------------------------------------------------
    # SHOW AVAILABLE GPUS
    # ------------------------------------------------------
    print("\nAvailable GPUs:")

    print(
        tf.config.list_physical_devices('GPU')
    )

    # ------------------------------------------------------
    # START
    # ------------------------------------------------------
    main()