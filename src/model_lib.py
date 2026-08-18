import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():
    # Optimization for RTX 4090 Mixed Precision
    # This is great for 40-series cards
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    
    # EfficientNetV2-L backbone
    # input_shape=(480, 480, 3) matches your train.py BATCH_SIZE and IMG_SIZE
    base = tf.keras.applications.EfficientNetV2L(
        weights='imagenet', 
        include_top=False, 
        input_shape=(480, 480, 3)
    )
    
    inputs = layers.Input(shape=(480, 480, 3))
    
    # Preprocessing for EfficientNetV2
    # EfficientNetV2 expects pixels scaled differently than V1. 
    # Using the built-in preprocessing layer is safest:
    x = tf.keras.applications.efficientnet_v2.preprocess_input(inputs)
    
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # GELU is a great choice for modern architectures like EfficientNetV2
    x = layers.Dense(512, activation='gelu')(x)
    x = layers.Dropout(0.4)(x)
    
    # Classes: 0:Real, 1:Synthetic, 2:Tampered
    # dtype='float32' is REQUIRED here because of mixed_precision policy
    outputs = layers.Dense(3, activation='softmax', dtype='float32')(x)
    
    model = models.Model(inputs, outputs)
    
    return model, base
