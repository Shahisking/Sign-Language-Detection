import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
import numpy as np
import os
from utils import load_data, preprocess_data

# Configuration
TRAIN_FILE = 'sign_mnist_train/sign_mnist_train.csv'
TEST_FILE = 'sign_mnist_test/sign_mnist_test.csv'
MODEL_SAVE_PATH = 'sign_language_model.h5'
BATCH_SIZE = 128
EPOCHS = 30  # Increased for better accuracy

def build_model(input_shape, num_classes):
    model = Sequential([
        # Block 1
        Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),
        
        # Block 2
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        
        # Block 3
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.4),
        
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print("Loading data...")
    # Adjust paths if necessary (absolute or relative)
    # Assuming the script is run from 'sign language' folder
    # We might need to handle the directory names carefully.
    
    # Check if files exist with the default names or the user provided ones
    # In the file list we saw 'sign__lan.csv' and '--sign_mnist_test.csv'
    # Wait, the user has 'sign__lan.csv' which seems to be the training file given its size (83MB)
    # and '--sign_mnist_test.csv' (21MB).
    # The folders 'sign_mnist_train' and 'sign_mnist_test' also exist.
    # I should check what's inside them or use the files in the root if they are better.
    # The list_dir output showed 'sign_mnist_train' directory has 'sign_mnist_train.csv'.
    # I will rely on the standard folders first as per my plan, but I'll add a fallback or check.
    
    train_path = os.path.join('sign_mnist_train', 'sign_mnist_train.csv')
    test_path = os.path.join('sign_mnist_test', 'sign_mnist_test.csv')
    
    # Fallback to root files if directory files don't exist
    if not os.path.exists(train_path):
        if os.path.exists('sign__lan.csv'):
            train_path = 'sign__lan.csv'
            print(f"Using root file for training: {train_path}")
    
    if not os.path.exists(test_path):
        if os.path.exists('--sign_mnist_test.csv'):
            test_path = '--sign_mnist_test.csv'
            print(f"Using root file for testing: {test_path}")

    train_df, test_df = load_data(train_path, test_path)
    
    print("Preprocessing data...")
    X_train, y_train, X_test, y_test, classes = preprocess_data(train_df, test_df)
    
    print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
    print(f"Number of classes: {len(classes)}")
    
    # Data Augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=False  # Signs are hand-dependent, so flipping might change meaning or validity
    )
    datagen.fit(X_train)
    
    model = build_model(X_train.shape[1:], len(classes))
    model.summary()
    
    # Callbacks
    learning_rate_reduction = ReduceLROnPlateau(monitor='val_accuracy', patience=2, verbose=1, factor=0.5, min_lr=0.00001)
    early_stopping = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
    
    print("Starting training...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=[learning_rate_reduction, early_stopping]
    )
    
    print("Saving model...")
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    # Evaluate
    print("Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy*100:.2f}%")

if __name__ == "__main__":
    main()
