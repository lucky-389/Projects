import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from neural_network import NeuralNetwork

warnings.filterwarnings("ignore")

def load_dataset(folder_path: str, image_size=(32, 32), label_offset=0):
    data = []
    labels = []
    class_names = sorted([d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))])
    class_to_idx = {name: idx + label_offset for idx, name in enumerate(class_names)}

    for class_name in class_names:
        class_dir = os.path.join(folder_path, class_name)
        for img_name in sorted(os.listdir(class_dir)):
            img_path = os.path.join(class_dir, img_name)
            try:
                img = Image.open(img_path).convert('RGB').resize(image_size)
                img_array = np.array(img).astype(np.float32) / 255.0
                data.append(img_array.flatten())
                labels.append(class_to_idx[class_name])
            except:
                continue
    return np.array(data), np.array(labels)

def save_predictions(preds, output_path):
    df = pd.DataFrame({'prediction': preds})
    df.to_csv(output_path, index=False)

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

def evaluate_model(model, X_train, y_train, X_test, y_test, prefix, output_path):
    train_f1s = []
    test_f1s = []
    for epoch in range(20):
        model.fit(X_train, y_train, epochs=1, batch_size=32)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        f1_train = f1_score(y_train, y_train_pred, average='macro')
        f1_test = f1_score(y_test, y_test_pred, average='macro')
        train_f1s.append(f1_train)
        test_f1s.append(f1_test)

        if epoch == 19:
            train_report_df = get_report_df(y_train, y_train_pred, 'train')
            test_report_df = get_report_df(y_test, y_test_pred, 'test')
            combined_report = pd.merge(train_report_df, test_report_df, left_index=True, right_index=True)
            combined_report.to_csv(os.path.join(output_path, f'reportf_{prefix}.csv'), index=True)

    return train_f1s, test_f1s, y_test_pred

def main(digit_train_path, digit_test_path, output_path):
    os.makedirs(output_path, exist_ok=True)

    print("Loading digit dataset...")
    X_d_train, y_d_train = load_dataset(digit_train_path, label_offset=0)
    X_d_test, y_d_test = load_dataset(digit_test_path, label_offset=0)

    input_size = X_d_train.shape[1]

    print("\nTraining from scratch on digit dataset...")
    scratch_model = NeuralNetwork(input_size, [512, 256, 128, 64], 10, lr=0.01, activation='relu')
    train_f1_scratch, test_f1_scratch, preds_scratch = evaluate_model(
        scratch_model, X_d_train, y_d_train, X_d_test, y_d_test, "scratch", output_path
    )
    save_predictions(preds_scratch, os.path.join(output_path, 'predictionf_scratch.csv'))
    print(f"Final Scratch Test F1: {test_f1_scratch[-1]:.4f}")

    print("\nLoading pretrained weights from consonant model...")
    pretrain_weights = np.load(os.path.join(output_path, "depth4_weights.npy"), allow_pickle=True)
    pretrain_biases = np.load(os.path.join(output_path, "depth4_biases.npy"), allow_pickle=True)

    print("\nTransferring and fine-tuning on digit dataset...")
    transfer_model = NeuralNetwork(input_size, [512, 256, 128, 64], 10, lr=0.01, activation='relu')
    transfer_model.weights[:-1] = [w.copy() for w in pretrain_weights[:-1]]
    transfer_model.biases[:-1] = [b.copy() for b in pretrain_biases[:-1]]
    train_f1_transfer, test_f1_transfer, preds_transfer = evaluate_model(
        transfer_model, X_d_train, y_d_train, X_d_test, y_d_test, "transfer", output_path
    )
    save_predictions(preds_transfer, os.path.join(output_path, 'predictionf_transfer.csv'))
    print(f"Final Transfer Test F1: {test_f1_transfer[-1]:.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 21), train_f1_scratch, label='Scratch Train F1', marker='o')
    plt.plot(range(1, 21), test_f1_scratch, label='Scratch Test F1', marker='o')
    plt.plot(range(1, 21), train_f1_transfer, label='Transfer Train F1', marker='o')
    plt.plot(range(1, 21), test_f1_transfer, label='Transfer Test F1', marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1 Score")
    plt.title("Train/Test F1 Scores for Transfer vs Scratch Learning")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_path, 'f1_transfer_vs_scratch.png'))
    plt.close()

if __name__ == '__main__':
    if len(sys.argv) != 4:
        print("Usage: python transfer_learning.py <train_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)

    digit_train_path = sys.argv[1]
    digit_test_path = sys.argv[2]
    output_folder_path = sys.argv[3]
    main(digit_train_path, digit_test_path, output_folder_path)