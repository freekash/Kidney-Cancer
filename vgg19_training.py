import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import time
from tensorflow.keras.applications import VGG19
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


base_dir = "dataset" 
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")
test_dir = os.path.join(base_dir, "test")

img_height, img_width = 224, 224
batch_size = 32
epochs = 15
learning_rate = 1e-4


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary'
)

val_gen = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary'
)

test_gen = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)


base_model = VGG19(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))
for layer in base_model.layers:
    layer.trainable = False  # Freeze base layers

model = Sequential([
    base_model,
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=learning_rate),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()


start_time = time.time()
history = model.fit(
    train_gen,
    epochs=epochs,
    validation_data=val_gen
)
training_time = time.time() - start_time


test_loss, test_accuracy = model.evaluate(test_gen)
preds = (model.predict(test_gen) > 0.5).astype("int32")
y_true = test_gen.classes

precision = np.sum((preds.flatten() == 1) & (y_true == 1)) / np.sum(preds)
recall = np.sum((preds.flatten() == 1) & (y_true == 1)) / np.sum(y_true)
f1_score = 2 * (precision * recall) / (precision + recall)
cm = confusion_matrix(y_true, preds)
cr = classification_report(y_true, preds, target_names=['Normal', 'Tumor'], digits=3)


plt.figure(figsize=(20, 12))
epochs_range = range(1, epochs + 1)

# 1. Accuracy
plt.subplot(2, 4, 1)
plt.plot(epochs_range, history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
plt.plot(epochs_range, history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Loss
plt.subplot(2, 4, 2)
plt.plot(epochs_range, history.history['loss'], 'b-', label='Training Loss', linewidth=2)
plt.plot(epochs_range, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
plt.title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. Confusion Matrix
plt.subplot(2, 4, 3)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Normal', 'Predicted Tumor'],
            yticklabels=['Actual Normal', 'Actual Tumor'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')

# 4. Metrics Bar
plt.subplot(2, 4, 4)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [test_accuracy, precision, recall, f1_score]
colors = ['lightblue', 'lightcoral', 'lightgreen', 'gold']
bars = plt.bar(metrics, values, color=colors, alpha=0.7)
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{value:.3f}', ha='center', va='bottom')
plt.ylim(0, 1)
plt.title('Performance Metrics', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# Save figure
plt.tight_layout()
plt.savefig('vgg19_training_analysis.png', dpi=300, bbox_inches='tight')


with open('vgg19_training_summary.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("VGG19 KIDNEY CANCER CLASSIFICATION - TRAINING REPORT\n")
    f.write("=" * 80 + "\n\n")

    f.write("PERFORMANCE METRICS\n")
    f.write("-" * 20 + "\n")
    f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1_score:.4f}\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Training Time: {training_time/60:.2f} minutes\n\n")

    f.write("CONFUSION MATRIX\n")
    f.write("-" * 20 + "\n")
    f.write(str(cm))
    f.write("\n\n")

    f.write("CLASSIFICATION REPORT\n")
    f.write("-" * 25 + "\n")
    f.write(cr)
    f.write("\n")

    f.write("EPOCH PERFORMANCE SUMMARY\n")
    f.write("-" * 30 + "\n")
    f.write("Epoch | Train Acc | Val Acc | Train Loss | Val Loss\n")
    f.write("-" * 50 + "\n")
    for i in range(epochs):
        f.write(f"{i+1:5d} | {history.history['accuracy'][i]:.4f} | {history.history['val_accuracy'][i]:.4f} | "
                f"{history.history['loss'][i]:.4f} | {history.history['val_loss'][i]:.4f}\n")

    f.write("\nFILES GENERATED\n")
    f.write("-" * 15 + "\n")
    f.write("1. vgg19_training_summary.txt\n")
    f.write("2. vgg19_training_analysis.png\n")

print("\nVGG19 training complete!")
print(f"Accuracy: {test_accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1_score:.3f}")
print("Report and plots generated successfully.")
