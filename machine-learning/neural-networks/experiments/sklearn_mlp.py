import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, f1_score
from PIL import Image

warnings.filterwarnings("ignore")

def load_data(data_path):
    X = []
    y = []
    class_folders = sorted([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])
    for class_folder in class_folders:
        folder_path = os.path.join(data_path, class_folder)
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                img = Image.open(file_path)
            except:
                continue
            img = img.convert('RGB')
            data = np.array(img).flatten()
            X.append(data)
            try:
                label = int(class_folder)
            except:
                label = class_folder
            y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y

def get_report_df(y_true, y_pred, prefix):
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0, digits=4)
    df = pd.DataFrame(report_dict).transpose()
    
    df = df.drop(columns=['support'], errors='ignore')
    df = df.drop(labels=['accuracy'], errors='ignore')

    df = df.rename(columns={col: f'{prefix} {col}' for col in df.columns})

    for col in df.columns:
        if col not in ['DataSet']:
            df[col] = df[col].apply(lambda x: f'{x:.4f}' if isinstance(x, (float, np.float32, np.float64)) else x)

    return df

def main():
    if len(sys.argv) != 4:
        print("Usage: python sklearn_mlp.py <train_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)
    train_path = sys.argv[1]
    test_path = sys.argv[2]
    output_folder = sys.argv[3]
    os.makedirs(output_folder, exist_ok=True)

    print("Loading data...")
    X_train, y_train = load_data(train_path)
    X_test, y_test = load_data(test_path)
    print(f"Loaded {X_train.shape[0]} training samples, {X_test.shape[0]} test samples.")

    X_train /= 255.0
    X_test /= 255.0

    architectures = [
        (512,),
        (512, 256),
        (512, 256, 128),
        (512, 256, 128, 64)
    ]
    depths = [len(arch) for arch in architectures]
    train_f1_list = []
    test_f1_list = []

    for arch in architectures:
        depth = len(arch)
        print(f"\nTraining MLPClassifier with hidden layers {arch}...")
        clf = MLPClassifier(
            hidden_layer_sizes=arch,
            activation='relu',
            solver='sgd',
            alpha=0,
            batch_size=32,
            learning_rate='constant',
            learning_rate_init=0.01,
            max_iter=500,
            early_stopping=True,
            momentum=0.0,
            n_iter_no_change=10,
            random_state=42
        )
        clf.fit(X_train, y_train)

        y_pred_train = clf.predict(X_train)
        y_pred_test = clf.predict(X_test)
        f1_train = f1_score(y_train, y_pred_train, average='macro')
        f1_test = f1_score(y_test, y_pred_test, average='macro')
        train_f1_list.append(f1_train)
        test_f1_list.append(f1_test)

        print(f"Depth {depth} | Test F1 Score: {f1_test:.4f}")

        train_report_df = get_report_df(y_train, y_pred_train, 'train')
        test_report_df = get_report_df(y_test, y_pred_test, 'test')
        combined_report = pd.merge(train_report_df, test_report_df, left_index=True, right_index=True)

        combined_report.to_csv(os.path.join(output_folder, f'report_e_depth{depth}.csv'), index=True)

    plt.figure(figsize=(8,6))
    plt.plot(depths, train_f1_list, marker='o', label='Train macro F1')
    plt.plot(depths, test_f1_list, marker='o', label='Test macro F1')
    plt.title("Average F1 Score vs Network Depth (MLPClassifier)")
    plt.xlabel("Network Depth (Number of Hidden Layers)")
    plt.ylabel("Macro-average F1 Score")
    plt.xticks(depths)
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(output_folder, "f1_vs_depth.png")
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

    best_arch = architectures[-1]
    print(f"\nRetraining best model with architecture {best_arch} for final predictions...")
    best_clf = MLPClassifier(
        hidden_layer_sizes=best_arch,
        activation='relu',
        solver='sgd',
        alpha=0,
        batch_size=32,
        learning_rate='constant',
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=5,
        random_state=42
    )
    best_clf.fit(X_train, y_train)
    final_preds = best_clf.predict(X_test)

    output_file = os.path.join(output_folder, "prediction_e.csv")
    pd.DataFrame({'prediction': final_preds}).to_csv(output_file, index=False)
    print(f"Saved test predictions to {output_file}")

if __name__ == "__main__":
    main()