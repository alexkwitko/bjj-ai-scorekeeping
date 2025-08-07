import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import json

MODEL_PATH = 'gesture_data/model/gesture_model.h5'
FRAME_PATH = 'gesture_data/frames'
MODEL_CONFIG_PATH = 'gesture_data/model/model_config.json'

# Ensure model directory exists
os.makedirs('gesture_data/model', exist_ok=True)

def create_model(num_classes, input_shape=(128, 128, 3)):
    """Create CNN model for gesture recognition"""
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Convolutional layers
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and dense layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def load_and_preprocess_data():
    """Load and preprocess training data from frame folders"""
    images = []
    labels = []
    
    if not os.path.exists(FRAME_PATH):
        raise Exception("No frame data found. Please extract frames first.")
    
    # Get all label folders
    label_folders = [d for d in os.listdir(FRAME_PATH) if os.path.isdir(os.path.join(FRAME_PATH, d))]
    
    if not label_folders:
        raise Exception("No labeled frame folders found. Please extract frames first.")
    
    print(f"Found {len(label_folders)} label folders: {label_folders}")
    
    for label in label_folders:
        label_path = os.path.join(FRAME_PATH, label)
        frame_files = [f for f in os.listdir(label_path) if f.endswith('.jpg')]
        
        print(f"Loading {len(frame_files)} frames for label '{label}'")
        
        for frame_file in frame_files:
            frame_path = os.path.join(label_path, frame_file)
            try:
                # Load and preprocess image
                image = cv2.imread(frame_path)
                if image is not None:
                    # Resize to standard size
                    image = cv2.resize(image, (128, 128))
                    # Convert BGR to RGB
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    # Normalize pixel values
                    image = image.astype(np.float32) / 255.0
                    
                    images.append(image)
                    labels.append(label)
            except Exception as e:
                print(f"Error loading {frame_path}: {e}")
    
    if not images:
        raise Exception("No valid images found in frame folders.")
    
    # Convert to numpy arrays
    X = np.array(images)
    y = np.array(labels)
    
    print(f"Loaded {len(X)} images with {len(np.unique(y))} unique labels")
    
    return X, y

def train_model(epochs=50, batch_size=32, validation_split=0.2):
    """Train the gesture recognition model"""
    print("Loading training data...")
    X, y = load_and_preprocess_data()
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes=len(label_encoder.classes_))
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_categorical, test_size=validation_split, random_state=42, stratify=y_categorical
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Classes: {label_encoder.classes_}")
    
    # Create model
    model = create_model(num_classes=len(label_encoder.classes_))
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train model
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save model configuration
    model_config = {
        'classes': label_encoder.classes_.tolist(),
        'input_shape': [128, 128, 3],
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'final_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'final_loss': float(history.history['loss'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1])
    }
    
    with open(MODEL_CONFIG_PATH, 'w') as f:
        json.dump(model_config, f, indent=2)
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate final model
    final_accuracy = history.history['val_accuracy'][-1]
    final_loss = history.history['val_loss'][-1]
    
    print(f"Training completed!")
    print(f"Final validation accuracy: {final_accuracy:.4f}")
    print(f"Final validation loss: {final_loss:.4f}")
    
    return final_accuracy, final_loss

def plot_training_history(history):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('gesture_data/model/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()

def load_model():
    """Load the trained model"""
    if not os.path.exists(MODEL_PATH):
        raise Exception("No trained model found. Please train the model first.")
    
    if not os.path.exists(MODEL_CONFIG_PATH):
        raise Exception("No model configuration found.")
    
    # Load model configuration
    with open(MODEL_CONFIG_PATH, 'r') as f:
        config = json.load(f)
    
    # Load model
    model = keras.models.load_model(MODEL_PATH)
    
    return model, config

def predict_gesture(image, confidence_threshold=0.5):
    """Predict gesture from image"""
    try:
        # Load model if not already loaded
        model, config = load_model()
        
        # Preprocess image
        if len(image.shape) == 3:
            # Resize to model input size
            image = cv2.resize(image, (128, 128))
            # Convert BGR to RGB if needed
            if image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Normalize
            image = image.astype(np.float32) / 255.0
            # Add batch dimension
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        # Get class name
        predicted_class = config['classes'][predicted_class_idx]
        
        # Return prediction only if confidence is above threshold
        if confidence >= confidence_threshold:
            return predicted_class, confidence
        else:
            return 'unknown', confidence
            
    except Exception as e:
        print(f"Error in gesture prediction: {e}")
        return 'unknown', 0.0

def predict_batch(images):
    """Predict gestures for a batch of images"""
    try:
        model, config = load_model()
        
        # Preprocess images
        processed_images = []
        for image in images:
            if len(image.shape) == 3:
                image = cv2.resize(image, (128, 128))
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = image.astype(np.float32) / 255.0
                processed_images.append(image)
        
        if not processed_images:
            return []
        
        # Convert to numpy array
        X = np.array(processed_images)
        
        # Make predictions
        predictions = model.predict(X, verbose=0)
        
        results = []
        for pred in predictions:
            predicted_class_idx = np.argmax(pred)
            confidence = pred[predicted_class_idx]
            predicted_class = config['classes'][predicted_class_idx]
            results.append((predicted_class, confidence))
        
        return results
        
    except Exception as e:
        print(f"Error in batch prediction: {e}")
        return []

def get_model_info():
    """Get information about the trained model"""
    if not os.path.exists(MODEL_CONFIG_PATH):
        return None
    
    with open(MODEL_CONFIG_PATH, 'r') as f:
        config = json.load(f)
    
    return config

def evaluate_model():
    """Evaluate model on validation data"""
    try:
        model, config = load_model()
        X, y = load_and_preprocess_data()
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes=len(label_encoder.classes_))
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
        )
        
        # Evaluate
        loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
        
        return {
            'accuracy': float(accuracy),
            'loss': float(loss),
            'validation_samples': len(X_val),
            'classes': config['classes']
        }
        
    except Exception as e:
        print(f"Error evaluating model: {e}")
        return None

def get_supported_gestures():
    """Get list of supported gestures and their point values"""
    return {
        'combate': {'points': 0, 'description': 'Start/resume match'},
        'pause': {'points': 0, 'description': 'Pause match'},
        'restart': {'points': 0, 'description': 'Resume match'},
        'stop': {'points': 0, 'description': 'End match'},
        'sweep': {'points': 2, 'description': 'Sweep (+2 points)'},
        'pass': {'points': 3, 'description': 'Pass (+3 points)'},
        'mount': {'points': 4, 'description': 'Mount (+4 points)'},
        'advantage': {'points': 0, 'description': 'Advantage (+1 advantage)'},
        'penalty': {'points': 0, 'description': 'Penalty (+1 penalty)'}
    } 