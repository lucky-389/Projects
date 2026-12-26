# Decision Trees and Neural Networks

Two classification studies from Assignment 3 of IIT Delhi’s COL774 Machine Learning course (2025–26). The tree experiments examine how pruning changes model size and accuracy. The neural network experiments examine how depth and activation functions affect handwritten character recognition.

| Study | Implementation | Evaluation |
| --- | --- | --- |
| [Cricket match outcomes](decision-trees/) | Recursive decision trees with entropy or Gini impurity | Accuracy before and after validation-based pruning |
| [Devanagari characters](neural-networks/) | NumPy multilayer perceptron with manual backpropagation | Macro F1 across 36 consonant classes |

## Findings

For the entropy tree with a maximum depth of 35, both the original one-hot encoded tree and the pruned tree classified 597 of 967 test examples correctly (61.74%). The pruning procedure simplified the tree while preserving aggregate test accuracy in this run.

The two-hidden-layer ReLU network (512 and 256 units) achieved the highest test macro F1 among the custom consonant networks in the depth comparison. The sigmoid model with the same widths scored 0.7946, compared with 0.8962 for ReLU. Initialization also differed between the two configurations.

These results come from saved course predictions and classification reports. They describe individual runs on the supplied splits. The experiments examined test scores across configurations, and the neural network uses unseeded initialization and shuffling.

## Setup

From this directory, use Python 3.9 and the package versions from the local test environment.

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs
```

See each study for input formats and commands. Datasets, course handouts, model checkpoints and generated outputs are excluded. Use data you have permission to use. Reproducing the reported numbers requires the original splits.

The model implementations are unchanged from the submission. Experiment files have descriptive names, updated imports and usage messages. The ReLU script explicitly stores differently shaped layers in object arrays for compatibility with NumPy 2.
