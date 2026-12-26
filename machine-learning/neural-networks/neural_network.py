import numpy as np
from typing import List, Tuple

class NeuralNetwork:
    def __init__(self, input_size: int, hidden_layers: List[int], output_size: int, lr: float = 0.01, activation: str = 'sigmoid'):
        self.lr = lr
        self.activation = activation
        self.layer_sizes = [input_size] + hidden_layers + [output_size]
        self.num_layers = len(self.layer_sizes) - 1
        self.weights = []
        self.biases = []

        for i in range(self.num_layers):
            if activation == 'relu':
                W = np.random.randn(self.layer_sizes[i], self.layer_sizes[i + 1]) * np.sqrt(2. / self.layer_sizes[i])
            else:
                W = np.random.randn(self.layer_sizes[i], self.layer_sizes[i + 1]) * np.sqrt(1. / self.layer_sizes[i])
            b = np.zeros((1, self.layer_sizes[i + 1]))
            self.weights.append(W)
            self.biases.append(b)

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
        return a * (1 - a)

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(a: np.ndarray) -> np.ndarray:
        grad = np.array(a, copy=True)
        grad[grad > 0] = 1
        grad[grad <= 0] = 0
        return grad

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - np.max(z, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    @staticmethod
    def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
        one_hot_matrix = np.zeros((len(y), num_classes))
        one_hot_matrix[np.arange(len(y)), y] = 1
        return one_hot_matrix

    def forward(self, X: np.ndarray) -> List[np.ndarray]:
        activations = [X]
        A = X
        for i in range(self.num_layers - 1):
            Z = A @ self.weights[i] + self.biases[i]
            if self.activation == 'relu':
                A = self.relu(Z)
            else:
                A = self.sigmoid(Z)
            activations.append(A)

        Z = A @ self.weights[-1] + self.biases[-1]
        A = self.softmax(Z)
        activations.append(A)
        return activations

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        m = y_true.shape[0]
        y_pred = np.clip(y_pred, 1e-12, 1.0)
        return -np.sum(y_true * np.log(y_pred)) / m

    def backward(self, activations: List[np.ndarray], y_true: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        m = y_true.shape[0]
        grads_W = [None] * self.num_layers
        grads_b = [None] * self.num_layers

        delta = activations[-1] - y_true
        grads_W[-1] = activations[-2].T @ delta / m
        grads_b[-1] = np.sum(delta, axis=0, keepdims=True) / m

        for l in range(self.num_layers - 2, -1, -1):
            if self.activation == 'relu':
                deriv = self.relu_derivative(activations[l+1])
            else:
                deriv = self.sigmoid_derivative(activations[l+1])
            delta = (delta @ self.weights[l + 1].T) * deriv
            grads_W[l] = activations[l].T @ delta / m
            grads_b[l] = np.sum(delta, axis=0, keepdims=True) / m

        return grads_W, grads_b

    def update_params(self, grads_W: List[np.ndarray], grads_b: List[np.ndarray]):
        for i in range(self.num_layers):
            self.weights[i] -= self.lr * grads_W[i]
            self.biases[i] -= self.lr * grads_b[i]

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1, batch_size: int = 32, early_stopping = True, patience = 5, tolerance: float = 1e-4):
        y_encoded = self.one_hot(y, self.layer_sizes[-1])
        n = X.shape[0]
        best_loss = float('inf')
        no_improve = 0

        for epoch in range(epochs):
            perm = np.random.permutation(n)
            X_shuffled = X[perm]
            y_shuffled = y_encoded[perm]

            for i in range(0, n, batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]
                activations = self.forward(X_batch)
                grads_W, grads_b = self.backward(activations, y_batch)
                self.update_params(grads_W, grads_b)

            if early_stopping:
                y_pred = self.forward(X)[-1]
                loss = self.compute_loss(y_encoded, y_pred)
                if best_loss - loss > tolerance:
                    best_loss = loss
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"Early stopping at epoch {epoch+1}, loss: {loss:.6f}")
                        break

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X)[-1], axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1]
