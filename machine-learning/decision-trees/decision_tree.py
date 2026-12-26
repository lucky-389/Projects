import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from typing import Optional, Dict, Any, List, Tuple


class DecisionTree:

    def __init__(self, criterion = 'entropy', max_depth = 5, min_samples_split = 2, feature_types = None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.feature_types = feature_types
        self.root = None
        self.feature_names = None
        self.n_classes = 2
        self.classes = None

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if isinstance(y, np.ndarray):
            y = pd.Series(y)
        self.feature_names = list(X.columns)

        if self.feature_types is None:
            self.feature_types = self.decide_feature_types(X)

        self.classes = [0,1]

        df_all = X.copy()
        df_all['_label_'] = y.values
        self.root = self.build_tree(df_all, depth=0)
        return self

    def predict(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        preds = [self.predict_one(row) for _, row in X.iterrows()]
        return np.array(preds)

    def predict_proba(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        probs = [self._predict_proba_one(row) for _, row in X.iterrows()]
        return probs

    def save_predictions(self, preds, filename):
        out = pd.DataFrame({'result': preds})
        out.to_csv(filename, index=False)

    def decide_feature_types(self, df):
        types = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col].dtype):
                types[col] = 'continuous'
            else:
                types[col] = 'discrete'
        return types

    def one_hot_encode_df(df, cols):
        return pd.get_dummies(df, columns=cols, prefix=cols, drop_first=False)

    def _entropy(self, labels):
        if len(labels) == 0:
            return 0.0
        counts = np.array(list(Counter(labels).values()), dtype=float)
        probs = counts / counts.sum()

        eps = 1e-12
        return -float(np.sum(probs * np.log2(probs + eps)))

    def _gini(self, labels):
        if len(labels) == 0:
            return 0.0
        counts = np.array(list(Counter(labels).values()), dtype=float)
        probs = counts / counts.sum()
        return float(1.0 - np.sum(probs ** 2))

    def _impurity(self, labels):
        if self.criterion == 'entropy':
            return self._entropy(labels)
        else:
            return self._gini(labels)

    def _information_gain_for_split(self, parent_labels, children_label_groups):
        parent_imp = self._impurity(parent_labels)
        total = len(parent_labels)
        weighted_imp = 0.0
        for grp in children_label_groups:
            weighted_imp += (len(grp) / total) * self._impurity(grp)
        return float(parent_imp - weighted_imp)

    def _split_dataframe_on_continuous(self, df, col):
        vals = df[col].dropna().values
        if vals.size == 0:
            thresh = 0.0
        else:
            thresh = float(np.median(vals))
        left = df[df[col] <= thresh]
        right = df[df[col] > thresh]
        return left, right, thresh

    def _split_dataframe_on_discrete(self, df, col):
        groups = {}
        for val, grp in df.groupby(col):
            groups[val] = grp
        return groups

    def build_tree(self, df, depth):
        labels = df['_label_'].values
        n_samples = len(labels)
        label_counts = Counter(labels)
        majority_label, majority_count = label_counts.most_common(1)[0]

        if (len(label_counts) == 1) or (depth >= self.max_depth) or (n_samples < max(2, self.min_samples_split)):
            return {'is_leaf': True, 'prediction': majority_label, 'depth': depth, 'n_samples': n_samples, 'label_counts': label_counts}

        best_gain = -np.inf
        best_feature = None
        best_feature_type = None
        best_split_info = None

        parent_labels = labels

        for feature in self.feature_names:
            if (feature not in df.columns) or (df[feature].nunique(dropna=True) <= 1):
                continue

            ftype = self.feature_types.get(feature, 'discrete')
            if ftype == 'continuous':
                left, right, thresh = self._split_dataframe_on_continuous(df, feature)
                if len(left) == 0 or len(right) == 0:
                    continue
                children_labels = [left['_label_'].values, right['_label_'].values]
                gain = self._information_gain_for_split(parent_labels, children_labels)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_feature_type = 'continuous'
                    best_split_info = {'threshold': thresh, 'left_df': left, 'right_df': right}
            else:
                groups = self._split_dataframe_on_discrete(df, feature)
                children_labels = [grp['_label_'].values for grp in groups.values()]
                if len(children_labels) <= 1:
                    continue
                gain = self._information_gain_for_split(parent_labels, children_labels)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_feature_type = 'discrete'
                    best_split_info = {'groups': groups}

        if best_feature is None or best_gain < 0:
            return {'is_leaf': True, 'prediction': majority_label, 'depth': depth, 'n_samples': n_samples, 'label_counts': label_counts}

        node = {
            'is_leaf': False,
            'prediction': majority_label,
            'depth': depth,
            'n_samples': n_samples,
            'label_counts': label_counts,
            'feature': best_feature,
            'feature_type': best_feature_type
        }

        if best_feature_type == 'continuous':
            thresh = best_split_info['threshold']
            node['threshold'] = float(thresh)
            left_node = self.build_tree(best_split_info['left_df'], depth + 1) \
                if not best_split_info['left_df'].empty else {
                    'is_leaf': True,
                    'prediction': majority_label,
                    'depth': depth + 1,
                    'n_samples': 0,
                    'label_counts': Counter()
                }
            right_node = self.build_tree(best_split_info['right_df'], depth + 1) \
                if not best_split_info['right_df'].empty else {
                    'is_leaf': True,
                    'prediction': majority_label,
                    'depth': depth + 1,
                    'n_samples': 0,
                    'label_counts': Counter()
                }
            node['left'] = left_node
            node['right'] = right_node
        else:
            node['children'] = {}
            groups = best_split_info['groups']
            for val, grp_df in groups.items():
                child_node = self.build_tree(grp_df, depth + 1)
                node['children'][val] = child_node

        return node

    def predict_one(self, row):
        node = self.root
        while not node['is_leaf']:
            feature = node['feature']
            ftype = node['feature_type']
            if ftype == 'continuous':
                thresh = node['threshold']
                if (feature not in row) or (pd.isna(row[feature])):
                    return node['prediction']
                try:
                    v = float(row[feature])
                except Exception:
                    return node['prediction']
                if v <= thresh:
                    node = node['left']
                else:
                    node = node['right']
            else:
                if (feature not in row) or (pd.isna(row[feature])):
                    return node['prediction']
                val = row[feature]
                if val in node['children']:
                    node = node['children'][val]
                else:
                    return node['prediction']
        return node['prediction']

    def _predict_proba_one(self, row):
        node = self.root
        while not node['is_leaf']:
            feature = node['feature']
            ftype = node['feature_type']
            if ftype == 'continuous':
                if (feature not in row) or (pd.isna(row[feature])):
                    counts = node['label_counts']
                    total = sum(counts.values()) if hasattr(counts, 'values') else 0
                    if total == 0:
                        return {}
                    return {lbl: cnt / total for lbl, cnt in counts.items()}
                try:
                    v = float(row[feature])
                except Exception:
                    counts = node['label_counts']
                    total = sum(counts.values()) if hasattr(counts, 'values') else 0
                    if total == 0:
                        return {}
                    return {lbl: cnt / total for lbl, cnt in counts.items()}
                if v <= node['threshold']:
                    node = node['left']
                else:
                    node = node['right']
            else:
                if feature not in row or pd.isna(row[feature]):
                    counts = node['label_counts']
                    total = sum(counts.values()) if hasattr(counts, 'values') else 0
                    if total == 0:
                        return {}
                    return {lbl: cnt / total for lbl, cnt in counts.items()}
                val = row[feature]
                if val in node['children']:
                    node = node['children'][val]
                else:
                    counts = node['label_counts']
                    total = sum(counts.values()) if hasattr(counts, 'values') else 0
                    if total == 0:
                        return {}
                    return {lbl: cnt / total for lbl, cnt in counts.items()}
        counts = node['label_counts']
        total = sum(counts.values()) if hasattr(counts, 'values') else 0
        if total == 0:
            return {}
        return {lbl: cnt / total for lbl, cnt in counts.items()}

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == np.array(y)))

    # temporary: for debugging
    def print_tree(self, node: Optional[dict] = None, indent: str = ""):
        if node is None:
            node = self.root
        if node['is_leaf']:
            print(f"{indent}Leaf(depth={node['depth']}, samples={node['n_samples']}, pred={node['prediction']}, counts={dict(node['label_counts'])})")
            return
        feat = node['feature']
        ftype = node['feature_type']
        print(f"{indent}Node(depth={node['depth']}, samples={node['n_samples']}, feature={feat}, type={ftype}, pred={node['prediction']})")
        if ftype == 'continuous':
            print(f"{indent}  if {feat} <= {node['threshold']}:")
            self.print_tree(node['left'], indent + "    ")
            print(f"{indent}  else:  # {feat} > {node['threshold']}")
            self.print_tree(node['right'], indent + "    ")
        else:
            for val, child in node['children'].items():
                print(f"{indent}  if {feat} == {val}:")
                self.print_tree(child, indent + "    ")

# temporary (has to be removed in final submission)
if __name__ == "__main__":
    df = pd.DataFrame({
        'A': [2.5, 3.5, 1.2, 0.4, 0.5, 7.9, 8.0],
        'B': ['x', 'y', 'x', 'x', 'z', 'y', 'y']
    })
    y = pd.Series([1, 1, 0, 0, 0, 1, 1])
    tree = DecisionTree(criterion='entropy', max_depth=3)
    tree.fit(df, y)
    print("Train acc:", tree.score(df, y))
    tree.print_tree()
