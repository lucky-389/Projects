import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, f1_score
import matplotlib.pyplot as plt
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from neural_network import NeuralNetwork

warnings.filterwarnings("ignore")

def load_dataset(folder_path: str, image_size=(32, 32)):
    data = []
    labels = []
    class_names = sorted([d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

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

def save_predictions(preds_series, output_path):
    df = pd.DataFrame({'prediction': preds_series})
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

def main(train_path, test_path, output_path):
    hidden_units_list = [1, 5, 10, 50, 100]
    batch_size = 32
    learning_rate = 0.01
    num_epochs = 100

    print("Loading training data...")
    X_train, y_train = load_dataset(train_path)
    print("Loading test data...")
    X_test, y_test = load_dataset(test_path)

    input_size = X_train.shape[1]
    num_classes = len(np.unique(y_train))

    avg_f1_scores = []
    all_test_preds_list = []

    for hidden_units in hidden_units_list:
        print(f"\nTraining with hidden units: {hidden_units}")
        model = NeuralNetwork(input_size, [hidden_units], num_classes, lr=learning_rate)
        model.fit(X_train, y_train, epochs=num_epochs, batch_size=batch_size)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        f1 = f1_score(y_test, y_test_pred, average='macro')
        avg_f1_scores.append(f1)

        print(f"Hidden Units: {hidden_units} | Test F1 Score: {f1:.4f}")

        all_test_preds_list.extend(y_test_pred)

        train_report_df = get_report_df(y_train, y_train_pred, 'train')
        test_report_df = get_report_df(y_test, y_test_pred, 'test')
        
        combined_report = pd.merge(train_report_df, test_report_df, left_index=True, right_index=True)
        
        combined_report.to_csv(os.path.join(output_path, f'report_b_h{hidden_units}.csv'), index=True)

    save_predictions(pd.Series(all_test_preds_list), os.path.join(output_path, 'prediction_b.csv'))

    plt.figure(figsize=(8, 6))
    plt.plot(hidden_units_list, avg_f1_scores, marker='o')
    
    for hu, f1 in zip(hidden_units_list, avg_f1_scores):
        plt.annotate(f'{f1:.4f}', (hu, f1), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)

    plt.xlabel("Number of Hidden Units")
    plt.ylabel("Average F1 Score (Test)")
    plt.title("F1 Score vs Hidden Layer Size")
    plt.grid(True)
    plt.savefig(os.path.join(output_path, "f1_vs_hidden_units.png"))
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python width_analysis.py <train_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)

    train_data_path = sys.argv[1]
    test_data_path = sys.argv[2]
    output_folder_path = sys.argv[3]
    os.makedirs(output_folder_path, exist_ok=True)

    main(train_data_path, test_data_path, output_folder_path)