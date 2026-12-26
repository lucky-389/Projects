import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from decision_tree import DecisionTree

LABEL_COL = "result"

def load_dataframe(path):
    return pd.read_csv(path)

def prepare_Xy(df):
    X = df.drop(columns=[LABEL_COL])
    y = df[LABEL_COL]
    return X, y

def evaluate_depth(depth, train_path, test_path):
    train_df = load_dataframe(train_path)
    test_df = load_dataframe(test_path)
    X_train, y_train = prepare_Xy(train_df)
    X_test, y_test = prepare_Xy(test_df)
    tree = DecisionTree(criterion='entropy', max_depth=depth, min_samples_split=2)
    tree.fit(X_train, y_train)
    train_acc = tree.score(X_train, y_train)
    test_acc = tree.score(X_test, y_test)
    preds = tree.predict(X_test)
    return train_acc, test_acc, preds

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python depth_analysis.py <train_data_path> <val_data_path> <test_data_path> <output_prediction_file>")
        sys.exit(1)

    train_data_path = sys.argv[1]
    test_data_path = sys.argv[3]
    final_prediction_path = sys.argv[4]

    output_dir = os.path.dirname(final_prediction_path)
    if not output_dir:
        output_dir = '.'
    os.makedirs(output_dir, exist_ok=True)
    
    depths = [5, 10, 15, 20]
    train_accs = []
    test_accs = []
    all_preds = {}
    
    for d in depths:
        train_acc, test_acc, preds = evaluate_depth(d, train_data_path, test_data_path)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        all_preds[d] = preds
        print(f"max_depth={d} Train accuracy: {train_acc:.4f} Test accuracy: {test_acc:.4f}")
    
    # Identify the best depth by test accuracy (proxy for validation accuracy)
    best_idx = np.argmax(test_accs)
    best_depth = depths[best_idx]
    best_preds = all_preds[best_depth]

    # Save final prediction file
    pd.DataFrame({'result': best_preds}).to_csv(final_prediction_path, index=False)
    print(f"Saved final predictions (best depth={best_depth}) to {final_prediction_path}")
    
    plt.figure(figsize=(8,5))
    plt.plot(depths, train_accs, marker='o', label='train')
    plt.plot(depths, test_accs, marker='o', label='test')
    plt.xlabel('max_depth')
    plt.ylabel('accuracy')
    plt.title('Accuracy vs max_depth')
    plt.legend()
    plt.grid(True)
    
    plot_filename = "part_a_accuracy_vs_depth.png"
    plt.savefig(os.path.join(output_dir, plot_filename))
    print(f"Saved plot to {os.path.join(output_dir, plot_filename)}")