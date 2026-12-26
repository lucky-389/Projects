import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

TRAIN_PATH = None
VAL_PATH = None
TEST_PATH = None
FINAL_PREDICTION_PATH = None

LABEL_COL = "result"

def load_dataframe(path):
    return pd.read_csv(path)


def infer_categorical_cols(df):
    return [c for c in df.columns if (c != LABEL_COL) and (not pd.api.types.is_numeric_dtype(df[c].dtype))]


def one_hot_align(train_df, val_df, test_df):
    all_X = pd.concat(
        [train_df.drop(columns=[LABEL_COL]), val_df.drop(columns=[LABEL_COL]), test_df.drop(columns=[LABEL_COL])],
        axis=0, ignore_index=True
    )

    cat_cols = infer_categorical_cols(train_df)
    if len(cat_cols) > 0:
        all_encoded = pd.get_dummies(all_X, columns=cat_cols, drop_first=False)
    else:
        all_encoded = all_X.copy()

    n_train = train_df.shape[0]
    n_val = val_df.shape[0]

    X_train = all_encoded.iloc[:n_train, :].reset_index(drop=True)
    X_val = all_encoded.iloc[n_train:n_train + n_val, :].reset_index(drop=True)
    X_test = all_encoded.iloc[n_train + n_val:, :].reset_index(drop=True)

    y_train = train_df[LABEL_COL].reset_index(drop=True)
    y_val = val_df[LABEL_COL].reset_index(drop=True)
    y_test = test_df[LABEL_COL].reset_index(drop=True)

    return X_train, y_train, X_val, y_val, X_test, y_test


def experiment_vary_max_depth(X_train, y_train, X_val, y_val, X_test, y_test, depths, output_dir, criterion='entropy'):
    train_accs = []
    val_accs = []
    test_accs = []

    for d in depths:
        clf = DecisionTreeClassifier(criterion=criterion, max_depth=d, random_state=42)
        clf.fit(X_train, y_train)

        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        val_accs.append(accuracy_score(y_val, clf.predict(X_val)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

        print(f"[max_depth={d}] train={train_accs[-1]:.4f}, val={val_accs[-1]:.4f}, test={test_accs[-1]:.4f}")

    best_idx = int(np.argmax(val_accs))
    best_depth = depths[best_idx]
    print(f"Best depth by validation acc: {best_depth} (val_acc={val_accs[best_idx]:.4f})")

    best_clf = DecisionTreeClassifier(criterion=criterion, max_depth=best_depth, random_state=42)
    best_clf.fit(X_train, y_train)

    test_preds = best_clf.predict(X_test)

    plt.figure(figsize=(8,5))
    plt.plot(depths, train_accs, marker='o', label='train')
    plt.plot(depths, val_accs, marker='o', label='val')
    plt.plot(depths, test_accs, marker='o', label='test')

    plt.xlabel('max_depth')
    plt.ylabel('accuracy')
    plt.title('Accuracy vs max_depth (sklearn DecisionTree, criterion=entropy)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "part_e_depth_accuracy.png"))
    plt.close()

    return {
        'val_acc': val_accs[best_idx],
        'best_test_preds': test_preds,
        'best_param': best_depth
    }


def experiment_vary_ccp_alpha(X_train, y_train, X_val, y_val, X_test, y_test, alphas, output_dir, criterion='entropy'):
    train_accs = []
    val_accs = []
    test_accs = []

    for a in alphas:
        clf = DecisionTreeClassifier(criterion=criterion, ccp_alpha=a, random_state=42)
        clf.fit(X_train, y_train)

        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        val_accs.append(accuracy_score(y_val, clf.predict(X_val)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

        print(f"[ccp_alpha={a}] train={train_accs[-1]:.4f}, val={val_accs[-1]:.4f}, test={test_accs[-1]:.4f}")

    best_idx = int(np.argmax(val_accs))
    best_alpha = alphas[best_idx]
    print(f"Best ccp_alpha by validation acc: {best_alpha} (val_acc={val_accs[best_idx]:.4f})")

    best_clf = DecisionTreeClassifier(criterion=criterion, ccp_alpha=best_alpha, random_state=42)
    best_clf.fit(X_train, y_train)

    test_preds = best_clf.predict(X_test)

    plt.figure(figsize=(8,5))
    plt.plot(alphas, train_accs, marker='o', label='train')
    plt.plot(alphas, val_accs, marker='o', label='val')
    plt.plot(alphas, test_accs, marker='o', label='test')

    plt.xlabel('ccp_alpha')
    plt.xscale('log' if min(alphas) > 0 else 'linear')
    plt.ylabel('accuracy')
    plt.title('Accuracy vs ccp_alpha (sklearn DecisionTree, criterion=entropy)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "part_e_ccpalpha_accuracy.png"))
    plt.close()

    return {
        'val_acc': val_accs[best_idx],
        'best_test_preds': test_preds,
        'best_param': best_alpha
    }


def run():
    train_df = load_dataframe(TRAIN_PATH)
    val_df = load_dataframe(VAL_PATH)
    test_df = load_dataframe(TEST_PATH)

    X_train, y_train, X_val, y_val, X_test, y_test = one_hot_align(train_df, val_df, test_df)
    
    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    
    depths = [15, 25, 35, 45]
    print("Running experiment (i): vary max_depth")
    result_depth = experiment_vary_max_depth(X_train, y_train, X_val, y_val, X_test, y_test, depths, output_dir, criterion='entropy')

    pd.DataFrame({'result': result_depth['best_test_preds']}).to_csv(os.path.join(output_dir, "part_e_best_depth_predictions.csv"), index=False)
    print(f"Saved {os.path.join(output_dir, 'part_e_best_depth_predictions.csv')}")

    alphas = [0.0, 0.0001, 0.0003, 0.0005]
    print("\nRunning experiment (ii): vary ccp_alpha")
    result_alpha = experiment_vary_ccp_alpha(X_train, y_train, X_val, y_val, X_test, y_test, alphas, output_dir, criterion='entropy')

    pd.DataFrame({'result': result_alpha['best_test_preds']}).to_csv(os.path.join(output_dir, "part_e_best_ccpalpha_predictions.csv"), index=False)
    print(f"Saved {os.path.join(output_dir, 'part_e_best_ccpalpha_predictions.csv')}")


    if result_depth['val_acc'] >= result_alpha['val_acc']:
        best_acc = result_depth['val_acc']
        final_preds = result_depth['best_test_preds']
        best_param_type = "max_depth"
        best_param_val = result_depth['best_param']
    else:
        best_acc = result_alpha['val_acc']
        final_preds = result_alpha['best_test_preds']
        best_param_type = "ccp_alpha"
        best_param_val = result_alpha['best_param']

    pd.DataFrame({'result': final_preds}).to_csv(FINAL_PREDICTION_PATH, index=False)
    print(f"Saved final predictions (Best model: {best_param_type}={best_param_val}, val acc={best_acc:.4f}) to {FINAL_PREDICTION_PATH}")
    
    print("\nSummary of chosen models (based on validation):")
    print(f" - Best max_depth: {result_depth['best_param']} (val acc = {result_depth['val_acc']:.4f})")
    print(f" - Best ccp_alpha: {result_alpha['best_param']} (val acc = {result_alpha['val_acc']:.4f})")
    print(f"Overall best model: {best_param_type}={best_param_val}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python sklearn_tree.py <train_data_path> <val_data_path> <test_data_path> <output_prediction_file>")
        sys.exit(1)

    TRAIN_PATH = sys.argv[1]
    VAL_PATH = sys.argv[2]
    TEST_PATH = sys.argv[3]
    FINAL_PREDICTION_PATH = sys.argv[4]

    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    os.makedirs(output_dir, exist_ok=True)
    
    run()