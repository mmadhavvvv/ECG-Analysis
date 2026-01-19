import tensorflow as tf
from tensorflow.keras import layers, models

def create_model(input_shape=(5000, 12), num_classes=5):
    """
    Builds a 1D CNN for 12-lead ECG classification (PTB-XL).
    Input shape: (5000, 12)
    Classes: 5 (NORM, MI, STTC, CD, HYP)
    """
    inputs = layers.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv1D(32, kernel_size=15, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    # Block 2
    x = layers.Conv1D(64, kernel_size=15, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    # Block 3
    x = layers.Conv1D(128, kernel_size=15, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    # Block 4
    x = layers.Conv1D(256, kernel_size=15, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    # Global Pooling instead of Flatten for variable length support (though we fix to 5000)
    x = layers.GlobalAveragePooling1D()(x)
    
    # Dense
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy', # Changed to sparse since we use integer labels
                  metrics=['accuracy'])
    
    return model
    
if __name__ == '__main__':
    model = create_model()
    model.summary()
