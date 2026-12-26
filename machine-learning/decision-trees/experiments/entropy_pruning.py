import pandas as pd
import numpy as np
from collections import Counter, deque
import sys
import os
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from decision_tree import DecisionTree

LABEL_COL = "result"

TRAIN_PATH = None
VAL_PATH = None
TEST_PATH = None
FINAL_PREDICTION_PATH = None

MAX_DEPTH = 10

def load_dataframe(path):
    df = pd.read_csv(path)
    return df

def prepare_Xy(df):
    X = df.drop(columns=[LABEL_COL])
    y = df[LABEL_COL]
    return X, y

def make_leaf_from_node(node):
    label_counts = node.get('label_counts', {})

    if isinstance(label_counts, dict) and len(label_counts) > 0:
        majority_label = max(label_counts.items(), key=lambda kv: kv[1])[0]
    elif hasattr(label_counts, 'most_common'):
        majority_label = label_counts.most_common(1)[0][0]
    else:
        majority_label = None

    leaf = {
        'is_leaf': True,
        'prediction': majority_label,
        'depth': node.get('depth', 0),
        'n_samples': node.get('n_samples', 0),
        'label_counts': node.get('label_counts', Counter())
    }

    return leaf

def traverse_set_parents(root):
    nodes = []

    def recurse(node, parent):
        if node is None:
            return
        node['_parent'] = parent
        nodes.append(node)

        if node.get('is_leaf', False):
            return

        if node.get('feature_type') == 'continuous':
            recurse(node.get('left'), node)
            recurse(node.get('right'), node)
        else:
            for c in node.get('children', {}).values():
                recurse(c, node)

    recurse(root, None)

    return nodes

def descend_path_for_row(root, row):
    node = root
    path = []

    while node is not None:
        path.append(node)
        if node.get('is_leaf', False):
            break

        ftype = node.get('feature_type')
        feature = node.get('feature')

        if ftype == 'continuous':
            if (feature not in row) or pd.isna(row[feature]):
                break
            try:
                v = float(row[feature])
            except Exception:
                break

            left = node.get('left')
            right = node.get('right')

            if v <= node.get('threshold', float('inf')):
                if left is None:
                    break
                node = left
            else:
                if right is None:
                    break
                node = right
        else:
            val = row.get(feature, None)
            child = node.get('children', {}).get(val)
            if child is None:
                break
            node = child

    return path

def majority_label_from_counts(counts):
    if counts is None:
        return None

    if isinstance(counts, dict) and len(counts) > 0:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    elif hasattr(counts, 'most_common'):
        mc = counts.most_common(1)
        return mc[0][0] if mc else None

    return None

def mark_subtree_inactive(node):
    if node is None:
        return

    node['_active'] = False

    if node.get('is_leaf', False):
        return

    if node.get('feature_type') == 'continuous':
        mark_subtree_inactive(node.get('left'))
        mark_subtree_inactive(node.get('right'))
    else:
        for c in node.get('children', {}).values():
            mark_subtree_inactive(c)

def count_nodes(node):
    if node is None:
        return 0

    cnt = 1
    if node.get('is_leaf', False):
        return cnt

    if node.get('feature_type') == 'continuous':
        cnt += count_nodes(node.get('left')) + count_nodes(node.get('right'))
    else:
        for c in node.get('children', {}).values():
            cnt += count_nodes(c)

    return cnt

def prune_tree_efficient_with_history(tree, X_train, y_train, X_val, y_val, X_test, y_test, output_dir):
    root = tree.root

    nodes = traverse_set_parents(root)

    for n in nodes:
        n.setdefault('_active', True)
        n.setdefault('_n_val', 0)
        n.setdefault('_cnt_val', Counter())
        n.setdefault('_curr_correct', 0)
        n['_majority_train'] = majority_label_from_counts(n.get('label_counts', {}))
        n.setdefault('_delta', 0)

    X_iter = X_val.reset_index(drop=True)
    y_iter = y_val.reset_index(drop=True)
    n_val_samples = len(X_iter)

    for i in range(n_val_samples):
        row = X_iter.iloc[i]
        true_label = y_iter.iloc[i]

        path = descend_path_for_row(root, row)

        stopping_node = path[-1] if len(path) > 0 else None
        if stopping_node is None:
            pred_label = None
        else:
            if stopping_node.get('is_leaf', False):
                pred_label = stopping_node.get('prediction')
            else:
                pred_label = majority_label_from_counts(stopping_node.get('label_counts', {}))

        for n in path:
            n['_n_val'] += 1
            n['_cnt_val'][true_label] += 1

        if pred_label is not None and pred_label == true_label:
            for n in path:
                n['_curr_correct'] += 1

    internal_nodes = [n for n in nodes if not n.get('is_leaf', False)]
    for n in internal_nodes:
        maj = n.get('_majority_train', None)
        leaf_correct = n['_cnt_val'].get(maj, 0) if maj is not None else 0
        n['_delta'] = leaf_correct - n['_curr_correct']

    node_counts = []
    train_accs = []
    val_accs = []
    test_accs = []

    node_counts.append(count_nodes(root))
    train_accs.append(tree.score(X_train, y_train))
    val_accs.append(tree.score(X_val, y_val))
    test_accs.append(tree.score(X_test, y_test))

    iteration = 0
    while True:
        best_node = None
        best_delta = 0

        for n in internal_nodes:
            if not n.get('_active', True):
                continue
            if n.get('is_leaf', False):
                continue
            d = n.get('_delta', 0)
            if d > best_delta:
                best_delta = d
                best_node = n

        if best_node is None or best_delta <= 0:
            print("No pruning candidate improved validation accuracy. Stopping.")
            break

        iteration += 1
        delta = best_delta

        parent_saved = best_node.get('_parent')
        cnt_val_saved = best_node.get('_cnt_val', Counter())
        n_val_saved = best_node.get('_n_val', 0)
        depth_saved = best_node.get('depth', None)

        leaf_node = make_leaf_from_node(best_node)

        mark_subtree_inactive(best_node)

        best_node.clear()
        best_node.update(leaf_node)

        best_node['_cnt_val'] = cnt_val_saved
        best_node['_n_val'] = n_val_saved

        maj = best_node.get('_majority_train', None)
        leaf_correct = cnt_val_saved.get(maj, 0) if maj is not None else 0
        best_node['_curr_correct'] = leaf_correct
        best_node['_delta'] = 0
        best_node['_parent'] = parent_saved
        best_node['_active'] = False

        parent = parent_saved
        while parent is not None:
            parent['_curr_correct'] += delta

            p_maj = parent.get('_majority_train', None)
            p_leaf_correct = parent.get('_cnt_val', {}).get(p_maj, 0) if p_maj is not None else 0
            parent['_delta'] = p_leaf_correct - parent.get('_curr_correct', 0)

            parent = parent.get('_parent')

        node_counts.append(count_nodes(root))
        train_accs.append(tree.score(X_train, y_train))
        val_accs.append(tree.score(X_val, y_val))
        test_accs.append(tree.score(X_test, y_test))

        print(f"Iteration {iteration}: improved val acc by {delta/len(X_val):.6f} -> val acc {val_accs[-1]:.6f} (pruned node depth={depth_saved})")

    final_acc = tree.score(X_val, y_val)
    print(f"Final validation acc after pruning: {final_acc:.6f}")

    return tree, node_counts, train_accs, val_accs, test_accs

def infer_categorical_cols(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c].dtype) and c != LABEL_COL]

def prepare_encoded(train_df, val_df, test_df):
    cat_cols = infer_categorical_cols(train_df)

    train_feats = train_df.drop(columns=[LABEL_COL])
    val_feats = val_df.drop(columns=[LABEL_COL])
    test_feats = test_df.drop(columns=[LABEL_COL])

    all_df = pd.concat([train_feats, val_feats, test_feats], axis=0, ignore_index=True)
    all_encoded = pd.get_dummies(all_df, columns=cat_cols, drop_first=False)

    n_train = train_df.shape[0]
    n_val = val_df.shape[0]

    X_train = all_encoded.iloc[:n_train, :].reset_index(drop=True)
    X_val = all_encoded.iloc[n_train:n_train + n_val, :].reset_index(drop=True)
    X_test = all_encoded.iloc[n_train + n_val:, :].reset_index(drop=True)

    y_train = train_df[LABEL_COL].reset_index(drop=True)
    y_val = val_df[LABEL_COL].reset_index(drop=True)
    y_test = test_df[LABEL_COL].reset_index(drop=True)

    return X_train, y_train, X_val, y_val, X_test, y_test

def plot_pruning_history(node_counts, train_accs, val_accs, test_accs, max_depth, output_dir):
    plt.figure(figsize=(8, 5))

    plt.plot(node_counts, train_accs, marker='o', label='Train accuracy')
    plt.plot(node_counts, val_accs, marker='o', label='Val accuracy')
    plt.plot(node_counts, test_accs, marker='o', label='Test accuracy')

    plt.xlabel('Number of nodes in tree')
    plt.ylabel('Accuracy')
    plt.title(f'Pruning history (max_depth={max_depth})')
    plt.gca().invert_xaxis()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    fname = os.path.join(output_dir, f'pruning_history_maxdepth_{max_depth}.png')
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved plot to {fname}")

    plt.close()

def run(current_max_depth):
    print(f"\nEvaluating Decision Tree with max_depth={current_max_depth}")

    train_df = load_dataframe(TRAIN_PATH)
    val_df = load_dataframe(VAL_PATH)
    test_df = load_dataframe(TEST_PATH)

    X_train_raw, y_train_raw = prepare_Xy(train_df)
    X_val_raw, y_val_raw = prepare_Xy(val_df)
    X_test_raw, y_test_raw = prepare_Xy(test_df)

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_encoded(train_df, val_df, test_df)

    feature_types = {}
    for c in X_train.columns:
        if set(X_train[c].unique()) <= {0,1}:
            feature_types[c] = 'discrete'
        else:
            feature_types[c] = 'continuous'

    tree = DecisionTree(criterion='entropy', max_depth=current_max_depth, min_samples_split=2, feature_types=feature_types)
    tree.fit(X_train, y_train)

    print("Before pruning: validation acc", tree.score(X_val, y_val), "test acc", tree.score(X_test, y_test))

    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    
    pruned_tree, node_counts, train_accs, val_accs, test_accs = prune_tree_efficient_with_history(tree, X_train, y_train, X_val, y_val, X_test, y_test, output_dir)

    print("After pruning: validation acc", pruned_tree.score(X_val, y_val), "test acc", pruned_tree.score(X_test, y_test), "train acc", pruned_tree.score(X_train, y_train))

    plot_pruning_history(node_counts, train_accs, val_accs, test_accs, current_max_depth, output_dir)
    
    return pruned_tree.predict(X_test)

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python entropy_pruning.py <train_data_path> <val_data_path> <test_data_path> <output_prediction_file>")
        sys.exit(1)

    TRAIN_PATH = sys.argv[1]
    VAL_PATH = sys.argv[2]
    TEST_PATH = sys.argv[3]
    FINAL_PREDICTION_PATH = sys.argv[4]
    
    output_dir = os.path.dirname(FINAL_PREDICTION_PATH)
    if not output_dir:
        output_dir = '.'
    os.makedirs(output_dir, exist_ok=True)

    max_depths = [10, 15, 25, 35, 45]
    target_depth = 35
    target_preds = None
    
    for d in max_depths:
        preds = run(d)
        
        if d == target_depth:
            target_preds = preds

    if target_preds is not None:
        pd.DataFrame({'result': target_preds}).to_csv(FINAL_PREDICTION_PATH, index=False)
        print(f"Saved final predictions (pruned tree from max_depth={target_depth}) to {FINAL_PREDICTION_PATH}")
    else:
        print(f"Error: Could not find predictions for max_depth={target_depth}.")