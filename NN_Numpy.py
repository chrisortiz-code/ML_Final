"""
Pure-NumPy neural network building blocks.

Layers
------
LinearLayer   — fully-connected layer with manual weight update
ReLU          — rectified linear unit
Sigmoid       — sigmoid (also used as binary output activation)

Model
-----
NeuralNetwork — stacked MLP supporting both binary (BCE) and
                multi-class (softmax + CE) classification.
"""

import numpy as np


# ── Layers ────────────────────────────────────────────────────────────────────

class LinearLayer:
    def __init__(self, n_inputs, n_neurons):
        # He initialisation: good default for ReLU networks
        self.W  = np.random.randn(n_inputs, n_neurons) * np.sqrt(2.0 / n_inputs)
        self.b  = np.zeros((1, n_neurons))
        self.x  = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, d_out, alpha, lambda_=0.0):
        self.dW = self.x.T @ d_out
        if lambda_:
            self.dW += lambda_ * self.W   # L2 gradient: ∂(λ/2·‖W‖²)/∂W = λW
        self.db = d_out.sum(axis=0, keepdims=True)
        d_input = d_out @ self.W.T
        self.W -= alpha * self.dW
        self.b -= alpha * self.db
        return d_input


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d_out, alpha=None):
        return d_out * self.mask


class Sigmoid:
    """
    Sigmoid activation σ(x) = 1 / (1 + e^-x).
    Used as the output activation for binary classification.
    When placed at the output, backprop sends gradient of BCE+sigmoid
    combined (p - y), so this backward is only called for hidden-layer sigmoids.
    """
    def forward(self, x):
        self.out = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return self.out

    def backward(self, d_out, alpha=None):
        return d_out * self.out * (1.0 - self.out)


# ── Model ─────────────────────────────────────────────────────────────────────

class NeuralNetwork:
    """
    Fully-connected MLP with manual backprop.

    Parameters
    ----------
    input_size     : number of input features (e.g. k PCA components)
    hidden_size    : neurons per hidden layer
    output_size    : number of output classes (ignored when binary=True)
    activation_cls : hidden activation class  (default: ReLU)
    n_hidden       : number of hidden layers  (default: 2)
    binary         : True  → 1 output neuron + sigmoid + BCE loss
                     False → output_size neurons + softmax + CE loss
    """

    def __init__(
        self,
        input_size:     int,
        hidden_size:    int   = 256,
        output_size:    int   = 1,
        activation_cls        = ReLU,
        n_hidden:       int   = 2,
        binary:         bool  = True,
        lambda_:        float = 0.0,
    ):
        self.binary  = binary
        self.lambda_ = lambda_   # L2 regularisation strength (0 = disabled)
        self.layers  = []

        # Build layers: input → [hidden × n_hidden] → output
        sizes = [input_size] + [hidden_size] * n_hidden
        for i in range(len(sizes) - 1):
            self.layers.append(LinearLayer(sizes[i], sizes[i + 1]))
            if activation_cls is not None:
                self.layers.append(activation_cls())

        out_dim = 1 if binary else output_size
        self.layers.append(LinearLayer(hidden_size, out_dim))

    # ── Forward helpers ───────────────────────────────────────────────────────

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def _softmax(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    # ── Training ──────────────────────────────────────────────────────────────

    def train_step(self, X_batch, y_batch, alpha):
        """
        One forward+backward pass on a mini-batch. Updates weights in-place.

        Parameters
        ----------
        X_batch : (B, D)  input features
        y_batch : (B,)    binary labels {0,1}  when binary=True
                  (B, C)  one-hot labels        when binary=False
        alpha   : learning rate

        Returns
        -------
        loss : float  (scalar batch loss)
        """
        logits = self.forward(X_batch)
        B = X_batch.shape[0]

        if self.binary:
            probs = self._sigmoid(logits.squeeze(axis=1))        # (B,)
            eps   = 1e-12
            loss  = -float(np.mean(
                y_batch * np.log(probs + eps) +
                (1 - y_batch) * np.log(1 - probs + eps)
            ))
            # Combined gradient of BCE+sigmoid at the pre-activation logit:
            # dL/dz = (σ(z) - y) / B
            d_out = (probs - y_batch).reshape(-1, 1) / B

        else:
            probs = self._softmax(logits)                        # (B, C)
            eps   = 1e-12
            loss  = -float(np.mean(np.sum(y_batch * np.log(probs + eps), axis=1)))
            d_out = (probs - y_batch) / B

        for layer in reversed(self.layers):
            if isinstance(layer, LinearLayer):
                d_out = layer.backward(d_out, alpha, self.lambda_)
            else:
                d_out = layer.backward(d_out, alpha)

        return loss

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X):
        """
        Returns
        -------
        probs : (N,)   probabilities for binary mode
                (N, C) class probabilities for multi-class mode
        """
        logits = self.forward(X)
        if self.binary:
            return self._sigmoid(logits.squeeze(axis=1))
        return self._softmax(logits)

    def evaluate(self, X, y):
        """
        Returns (loss, accuracy).

        Parameters
        ----------
        X : (N, D)
        y : (N,)    binary labels  when binary=True
            (N, C)  one-hot        when binary=False
        """
        probs = self.predict_proba(X)
        eps   = 1e-12

        if self.binary:
            loss = -float(np.mean(
                y * np.log(probs + eps) +
                (1 - y) * np.log(1 - probs + eps)
            ))
            acc  = float(np.mean((probs >= 0.5).astype(int) == y.astype(int)))
        else:
            loss = -float(np.mean(np.sum(y * np.log(probs + eps), axis=1)))
            acc  = float(np.mean(np.argmax(probs, axis=1) == np.argmax(y, axis=1)))

        return loss, acc
