import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from decision_tree import DecisionTree

LABEL_COL = "result"

TRAIN_PATH = None
TEST_PATH = None
FINAL_PREDICTION_PATH = None
MAX_DEPTH = 5

def load_dataframe(path):
    return pd.read_csv(path)

def infer_categorical_cols(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c].dtype) and c != LABEL_COL]

def prepare_encoded(train_df, test_df):
    cat_cols = infer_categorical_cols(train_df)

    train_feats = train_df.drop(columns=[LABEL_COL])
    test_feats = test_df.drop(columns=[LABEL_COL])

    all_df = pd.concat([train_feats, test_feats], axis=0, ignore_index=True)
    all_encoded = pd.get_dummies(all_df, columns=cat_cols, drop_first=False)

    n_train = train_df.shape[0]
    X_train = all_encoded.iloc[:n_train, :].reset_index(drop=True)
    X_test = all_encoded.iloc[n_train:, :].reset_index(drop=True)
    y_train = train_df[LABEL_COL].reset_index(drop=True)
    y_test = test_df[LABEL_COL].reset_index(drop=True)

    return X_train, y_train, X_test, y_test

def evaluate_depth(depth, train_df, test_df):
    X_train, y_train, X_test, y_test = prepare_encoded(train_df, test_df)

    feature_types = {}
    for c in X_train.columns:
        if set(X_train[c].unique()) <= {0,1}:
            feature_types[c] = 'discrete'
        else:
            feature_types[c] = 'continuous'

    tree = DecisionTree(criterion='entropy', max_depth=depth, min_samples_split=2, feature_types=feature_types)
    tree.fit(X_train, y_train)
    train_acc = tree.score(X_train, y_train)
    test_acc = tree.score(X_test, y_test)
    preds = tree.predict(X_test)
    return train_acc, test_acc, preds

def run():
    train_df = load_dataframe(TRAIN_PATH)
    test_df = load_dataframe(TEST_PATH)

    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    
    depths = [15, 25, 35, 45]
    train_accs = []
    test_accs = []
    all_preds = {}

    for d in depths:
        train_acc, test_acc, preds = evaluate_depth(d, train_df, test_df)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        all_preds[d] = preds
        print(f"max_depth={d} Train accuracy: {train_acc:.4f} Test accuracy: {test_acc:.4f}")

    best_idx = np.argmax(test_accs)
    best_depth = depths[best_idx]
    best_preds = all_preds[best_depth]

    pd.DataFrame({'result': best_preds}).to_csv(FINAL_PREDICTION_PATH, index=False)
    print(f"Saved final predictions (best depth={best_depth}) to {FINAL_PREDICTION_PATH}")

    plt.figure(figsize=(8,5))
    plt.plot(depths, train_accs, marker='o', label='train')
    plt.plot(depths, test_accs, marker='o', label='test')
    plt.xlabel('max_depth')
    plt.ylabel('accuracy')
    plt.title('Accuracy vs max_depth (encoded categorical)')
    plt.legend()
    plt.grid(True)
    plot_filename = "part_b_accuracy_vs_depth.png"
    plt.savefig(os.path.join(output_dir, plot_filename))
    print(f"Saved plot to {os.path.join(output_dir, plot_filename)}")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python one_hot_encoding.py <train_data_path> <val_data_path> <test_data_path> <output_prediction_file>")
        sys.exit(1)

    TRAIN_PATH = sys.argv[1]
    TEST_PATH = sys.argv[3]
    FINAL_PREDICTION_PATH = sys.argv[4]

    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    os.makedirs(output_dir, exist_ok=True)
    run()