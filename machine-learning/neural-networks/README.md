# Handwritten Devanagari character recognition

[NeuralNetwork](neural_network.py) implements dense layers, sigmoid or ReLU activations, softmax, cross-entropy and backpropagation in NumPy. Mini-batch gradient descent updates weights and biases. Early stopping monitors training loss.

## Run

From the parent directory, use matching class subfolders in each split, for example `data/consonants/train/1/` and `data/consonants/test/1/`. The custom depth experiments resize RGB images to 32 × 32, scale pixels to [0, 1] and flatten them. The original data had 36 consonant classes and 10 digit classes.

```sh
python neural-networks/experiments/relu_depth.py data/consonants/train data/consonants/test outputs/nn
python neural-networks/experiments/transfer_learning.py data/digits/train data/digits/test outputs/nn
```

Run the ReLU experiment first. Transfer learning reads the four-hidden-layer weights and biases from the same output directory and copies the hidden layers into a digit classifier. Only use checkpoints you generated yourself because loading uses NumPy pickle support.

For other consonant experiments, substitute `width_analysis.py`, `sigmoid_depth.py` or `sklearn_mlp.py` in the first command. The scripts write classification reports, predictions and plots.

## Original test macro F1

| Hidden layers | Sigmoid | ReLU |
| --- | ---: | ---: |
| 512 | 0.8216 | 0.8909 |
| 512, 256 | 0.7946 | 0.8962 |
| 512, 256, 128 | 0.7348 | 0.8939 |
| 512, 256, 128, 64 | 0.2774 | 0.8913 |

On digits, training from scratch reached 0.9740 and fine-tuning reached 0.9716. Transferring the hidden layers did not improve final macro F1 in this run.
