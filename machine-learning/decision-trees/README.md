# Decision trees for cricket match outcomes

[DecisionTree](decision_tree.py) chooses splits by impurity reduction. It partitions continuous values at the node median and branches on distinct categorical values. The pruning experiments cache validation counts at each node, replace the subtree with the largest positive gain in correct validation predictions, then update its ancestors. Pruning stops when no replacement improves validation accuracy.

## Run

From the parent directory, supply three CSV files with the same columns and a binary `result` label. The original header was

```text
Unnamed,team,opp,host,year,month,toss,day_match,bat_first,format,fow,score,rpo,result
```

The original experiments retain the index-like Unnamed field and include match statistics such as score and run rate. Interpret these as classification experiments with the supplied features, not pre-match forecasts. Some scripts combine splits to align one-hot columns before training.

```sh
python decision-trees/experiments/entropy_pruning.py data/train.csv data/validation.csv data/test.csv outputs/entropy/predictions.csv
```

All six scripts take the same arguments. Use separate output directories to keep plots and predictions distinct.

| Script | Experiment |
| --- | --- |
| depth_analysis.py | Vary depth with categorical splits |
| one_hot_encoding.py | Vary depth after one-hot encoding |
| entropy_pruning.py | Greedy validation pruning with entropy |
| gini_pruning.py | Repeat pruning with Gini impurity |
| sklearn_tree.py | Compare depth limits and cost-complexity pruning |
| random_forest.py | Sweep forest parameters and evaluate out-of-bag accuracy |

At maximum depth 35 the saved pruned trees scored 61.74% (entropy) and 61.84% (Gini) on the 967-row test split. The saved random forest predictions scored 68.56%.
