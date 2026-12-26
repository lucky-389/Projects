import pandas as pd
import numpy as np
import os
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from itertools import product
import warnings

TRAIN_PATH = None
VAL_PATH = None
TEST_PATH = None
FINAL_PREDICTION_PATH = None

LABEL_COL = "result"

N_ESTIMATORS_LIST = [50, 150, 250, 350]
MAX_FEATURES_LIST = [0.1, 0.3, 0.5, 0.7, 0.9]
MIN_SAMPLES_SPLIT_LIST = [2, 4, 6, 8, 10]

RANDOM_STATE = 42
N_JOBS = -1


def load_dataframe(path):
    df = pd.read_csv(path)
    return df


def infer_categorical_cols(df):
    return [c for c in df.columns if (c != LABEL_COL) and (not pd.api.types.is_numeric_dtype(df[c].dtype))]


def one_hot_align(train_df, val_df, test_df):
    all_X = pd.concat([
        train_df.drop(columns=[LABEL_COL]),
        val_df.drop(columns=[LABEL_COL]),
        test_df.drop(columns=[LABEL_COL])
    ], axis=0, ignore_index=True)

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


def run_grid_search(X_train, y_train, X_val, y_val, X_test, y_test, output_dir):
    results = []
    best_val_acc = -1.0
    best_entry = None
    best_model = None

    total = len(N_ESTIMATORS_LIST) * len(MAX_FEATURES_LIST) * len(MIN_SAMPLES_SPLIT_LIST)
    comb_idx = 0
    warnings.filterwarnings("ignore", category=UserWarning)

    for n_est, max_feat, min_split in product(N_ESTIMATORS_LIST, MAX_FEATURES_LIST, MIN_SAMPLES_SPLIT_LIST):
        comb_idx += 1
        print(f"[{comb_idx}/{total}] n_estimators={n_est}, max_features={max_feat}, min_samples_split={min_split} ...", end=" ")

        clf = RandomForestClassifier(
            criterion='entropy',
            n_estimators=n_est,
            max_features=max_feat,
            min_samples_split=min_split,
            oob_score=True,
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )

        clf.fit(X_train, y_train)

        train_pred = clf.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)

        oob_score = clf.oob_score_ if hasattr(clf, 'oob_score_') else np.nan

        val_pred = clf.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)

        test_pred = clf.predict(X_test)
        test_acc = accuracy_score(y_test, test_pred)

        results.append({
            'n_estimators': n_est,
            'max_features': max_feat,
            'min_samples_split': min_split,
            'train_accuracy': train_acc,
            'oob_score': oob_score,
            'val_accuracy': val_acc,
            'test_accuracy': test_acc
        })

        print(f"train={train_acc:.4f}, val={val_acc:.4f}, test={test_acc:.4f}, oob={oob_score:.4f}")

        is_better = False
        if val_acc > best_val_acc:
            is_better = True
        elif val_acc == best_val_acc and best_entry is not None:
            if oob_score > best_entry['oob_score']:
                is_better = True
            elif oob_score == best_entry['oob_score'] and train_acc > best_entry['train_accuracy']:
                is_better = True

        if is_better:
            best_val_acc = val_acc
            best_entry = results[-1]
            best_model = clf

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='val_accuracy', ascending=False).reset_index(drop=True)
    results_df.to_csv(os.path.join(output_dir, "part_f_rf_grid_results.csv"), index=False)
    print("\nSaved grid search results to part_f_rf_grid_results.csv")

    print("\nBest model (by validation accuracy):")
    print(best_entry)

    return results_df, best_entry, best_model


def run():
    train_df = load_dataframe(TRAIN_PATH)
    val_df = load_dataframe(VAL_PATH)
    test_df = load_dataframe(TEST_PATH)

    X_train, y_train, X_val, y_val, X_test, y_test = one_hot_align(train_df, val_df, test_df)

    print("Feature matrix shapes:")
    print(" X_train:", X_train.shape, " X_val:", X_val.shape, " X_test:", X_test.shape)

    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    
    results_df, best_entry, best_model = run_grid_search(X_train, y_train, X_val, y_val, X_test, y_test, output_dir)

    if best_entry is not None and best_model is not None:
        best_test_preds = best_model.predict(X_test)
        
        pd.DataFrame({'result': best_test_preds}).to_csv(FINAL_PREDICTION_PATH, index=False)
        print(f"Saved final predictions (Best RF model) to {FINAL_PREDICTION_PATH}")

        print("\n--- Summary for best parameters ---")
        print(f"n_estimators = {best_entry['n_estimators']}")
        print(f"max_features = {best_entry['max_features']}")
        print(f"min_samples_split = {best_entry['min_samples_split']}")
        print(f"train_accuracy = {best_entry['train_accuracy']:.4f}")
        print(f"oob_score = {best_entry['oob_score']:.4f}")
        print(f"val_accuracy = {best_entry['val_accuracy']:.4f}")
        print(f"test_accuracy = {best_entry['test_accuracy']:.4f}")
    else:
        print("No best model found (unexpected).")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python random_forest.py <train_data_path> <val_data_path> <test_data_path> <output_prediction_file>")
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