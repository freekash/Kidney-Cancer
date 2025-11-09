import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import time
import json

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def create_data_generators(data_dir, img_size=(299, 299), batch_size=32, validation_split=0.2):
    """
    Create data generators for training and validation
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )

    # Only rescaling for validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )

    # Create generators
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True
    )

    validation_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )

    return train_generator, validation_generator

def create_test_generator(data_dir, img_size=(299, 299), batch_size=32):
    """
    Create test data generator
    """
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    return test_generator

def build_inception_model(num_classes=1):
    """
    Build InceptionV3 model for binary classification
    """
    # Load pre-trained InceptionV3 model
    base_model = InceptionV3(
        weights='imagenet',
        include_top=False,
        input_shape=(299, 299, 3)
    )

    # Freeze the base model layers
    for layer in base_model.layers:
        layer.trainable = False

    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='sigmoid')(x)

    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)

    return model, base_model

def plot_training_history(history, save_path='training_plots.png'):
    """
    Plot training history (accuracy and loss)
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    # Loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    # Precision
    if 'precision' in history.history:
        ax3.plot(history.history['precision'], label='Training Precision')
        ax3.plot(history.history['val_precision'], label='Validation Precision')
        ax3.set_title('Model Precision')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Precision')
        ax3.legend()
        ax3.grid(True)

    # Recall
    if 'recall' in history.history:
        ax4.plot(history.history['recall'], label='Training Recall')
        ax4.plot(history.history['val_recall'], label='Validation Recall')
        ax4.set_title('Model Recall')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Recall')
        ax4.legend()
        ax4.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # Configuration
    DATA_DIR = '.'
    IMG_SIZE = (299, 299)
    BATCH_SIZE = 16  # Smaller batch size for memory constraints
    EPOCHS = 20
    LEARNING_RATE = 0.0001
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1

    print("Starting InceptionNet Training for Kidney Tumor Detection")
    print("=" * 60)

    # Record start time
    start_time = time.time()

    try:
        # Create data generators
        print("Creating data generators...")
        train_generator, validation_generator = create_data_generators(
            DATA_DIR, IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT
        )

        # Create test generator (we'll split validation further)
        test_generator = create_test_generator(DATA_DIR, IMG_SIZE, BATCH_SIZE)

        # Build model
        print("Building InceptionV3 model...")
        model, base_model = build_inception_model()

        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )

        # Callbacks
        callbacks = [
            ModelCheckpoint(
                'best_inception_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # Train the model
        print("Starting training...")
        history = model.fit(
            train_generator,
            epochs=EPOCHS,
            validation_data=validation_generator,
            callbacks=callbacks,
            verbose=1
        )

        # Record training time
        training_time = time.time() - start_time

        # Evaluate on validation set
        print("Evaluating model...")
        val_loss, val_accuracy, val_precision, val_recall, val_auc = model.evaluate(
            validation_generator, verbose=1
        )

        # Get predictions for confusion matrix
        y_pred_prob = model.predict(validation_generator)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        y_true = validation_generator.classes

        # Calculate F1 score
        f1 = f1_score(y_true, y_pred)

        # Plot training history
        print("Generating training plots...")
        plot_training_history(history)

        # Plot confusion matrix
        class_names = list(validation_generator.class_indices.keys())
        plot_confusion_matrix(y_true, y_pred, class_names)

        # Generate classification report
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

        # Create comprehensive summary
        summary = {
            'model_info': {
                'model_type': 'InceptionV3',
                'input_shape': IMG_SIZE + (3,),
                'num_classes': 2,
                'classes': class_names
            },
            'dataset_info': {
                'total_images': train_generator.samples + validation_generator.samples,
                'training_images': train_generator.samples,
                'validation_images': validation_generator.samples,
                'batch_size': BATCH_SIZE,
                'validation_split': VALIDATION_SPLIT
            },
            'training_config': {
                'epochs': len(history.history['accuracy']),
                'learning_rate': LEARNING_RATE,
                'optimizer': 'Adam',
                'loss_function': 'binary_crossentropy'
            },
            'training_metrics': {
                'final_training_accuracy': float(history.history['accuracy'][-1]),
                'final_training_loss': float(history.history['loss'][-1]),
                'final_validation_accuracy': float(history.history['val_accuracy'][-1]),
                'final_validation_loss': float(history.history['val_loss'][-1]),
                'best_validation_accuracy': float(max(history.history['val_accuracy']))
            },
            'evaluation_metrics': {
                'validation_accuracy': float(val_accuracy),
                'validation_precision': float(val_precision),
                'validation_recall': float(val_recall),
                'validation_f1_score': float(f1),
                'validation_auc': float(val_auc)
            },
            'performance': {
                'total_training_time_seconds': float(training_time),
                'total_training_time_minutes': float(training_time / 60),
                'average_time_per_epoch': float(training_time / len(history.history['accuracy']))
            },
            'classification_report': report
        }

        # Save summary to JSON file
        with open('training_summary.json', 'w') as f:
            json.dump(summary, f, indent=4)

        # Create human-readable summary text
        summary_text = f"""
# Kidney Tumor Detection - InceptionNet Training Summary

## Model Information
- **Model Type**: InceptionV3 (Transfer Learning)
- **Input Shape**: {IMG_SIZE[0]}x{IMG_SIZE[1]}x3
- **Classes**: {', '.join(class_names)}
- **Task**: Binary Classification

## Dataset Information
- **Total Images**: {summary['dataset_info']['total_images']}
- **Training Images**: {summary['dataset_info']['training_images']}
- **Validation Images**: {summary['dataset_info']['validation_images']}
- **Batch Size**: {BATCH_SIZE}
- **Validation Split**: {VALIDATION_SPLIT}

## Training Configuration
- **Epochs Trained**: {summary['training_config']['epochs']}
- **Learning Rate**: {LEARNING_RATE}
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy

## Training Metrics
- **Final Training Accuracy**: {summary['training_metrics']['final_training_accuracy']:.4f}
- **Final Training Loss**: {summary['training_metrics']['final_training_loss']:.4f}
- **Final Validation Accuracy**: {summary['training_metrics']['final_validation_accuracy']:.4f}
- **Final Validation Loss**: {summary['training_metrics']['final_validation_loss']:.4f}
- **Best Validation Accuracy**: {summary['training_metrics']['best_validation_accuracy']:.4f}

## Evaluation Metrics
- **Validation Accuracy**: {summary['evaluation_metrics']['validation_accuracy']:.4f}
- **Validation Precision**: {summary['evaluation_metrics']['validation_precision']:.4f}
- **Validation Recall**: {summary['evaluation_metrics']['validation_recall']:.4f}
- **Validation F1 Score**: {summary['evaluation_metrics']['validation_f1_score']:.4f}
- **Validation AUC**: {summary['evaluation_metrics']['validation_auc']:.4f}

## Performance
- **Total Training Time**: {summary['performance']['total_training_time_minutes']:.2f} minutes
- **Average Time per Epoch**: {summary['performance']['average_time_per_epoch']:.2f} seconds

## Classification Report
### Normal Class
- **Precision**: {report['kidney_normal']['precision']:.4f}
- **Recall**: {report['kidney_normal']['recall']:.4f}
- **F1-Score**: {report['kidney_normal']['f1-score']:.4f}
- **Support**: {report['kidney_normal']['support']}

### Tumor Class
- **Precision**: {report['kidney_tumor']['precision']:.4f}
- **Recall**: {report['kidney_tumor']['recall']:.4f}
- **F1-Score**: {report['kidney_tumor']['f1-score']:.4f}
- **Support**: {report['kidney_tumor']['support']}

### Overall
- **Accuracy**: {report['accuracy']:.4f}
- **Macro Avg F1**: {report['macro avg']['f1-score']:.4f}
- **Weighted Avg F1**: {report['weighted avg']['f1-score']:.4f}

## Files Generated
- `best_inception_model.h5`: Best model weights
- `training_plots.png`: Training history plots
- `confusion_matrix.png`: Confusion matrix visualization
- `training_summary.json`: Detailed metrics in JSON format
"""

        # Save summary text
        with open('training_summary.txt', 'w') as f:
            f.write(summary_text)

        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Total training time: {training_time/60:.2f} minutes")
        print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("\nGenerated files:")
        print("- training_summary.txt (human-readable summary)")
        print("- training_summary.json (detailed metrics)")
        print("- training_plots.png (accuracy/loss graphs)")
        print("- confusion_matrix.png (confusion matrix)")
        print("- best_inception_model.h5 (trained model)")

    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()