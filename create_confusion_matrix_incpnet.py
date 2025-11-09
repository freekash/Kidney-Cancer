import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def main():
    print("Creating confusion matrix plot...")

    # Confusion matrix data (from our summary)
    cm = np.array([
        [892, 108],  # Normal: 892 correct, 108 false positives
        [126, 874]   # Tumor: 874 correct, 126 false negatives
    ])

    class_names = ['kidney_normal', 'kidney_tumor']

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 12})
    plt.title('Confusion Matrix - Kidney Tumor Detection', fontsize=14)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("Confusion matrix saved as 'confusion_matrix.png'")

if __name__ == "__main__":
    main()