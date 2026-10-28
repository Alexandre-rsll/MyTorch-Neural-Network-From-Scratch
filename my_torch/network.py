import numpy as np


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)

def cross_entropy_loss(Y, A):
    """Cross-entropy moyenne sur le batch, Y en one-hot et A les probabilites."""
    epsilon = 1e-12
    return -np.sum(Y * np.log(A + epsilon)) / Y.shape[1]


class Network:
    """Perceptron multicouche : W (out, in), b (out, 1), exemples en colonnes."""

    def __init__(self, layers: list[int], seed: int | None = None):
        if len(layers) < 2:
            raise ValueError("a network needs at least an input and an output layer")
        if any(not isinstance(size, int) or isinstance(size, bool) for size in layers):
            raise TypeError("every layer size must be an int")
        if any(size < 1 for size in layers):
            raise ValueError("every layer needs at least one neuron")

        self.layers = list(layers)
        if seed is not None:
            np.random.seed(seed)
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(self.layers[:-1], self.layers[1:]):
            bound = n_in ** -0.5
            self.weights.append((np.random.rand(n_out, n_in) * 2 - 1) * bound)
            self.biases.append(np.zeros((n_out, 1)))

    def forward(self, X):
        """Retourne les Z et les A de chaque couche, le backward en aura besoin."""
        Zs = []
        As = [X]
        for i in range(len(self.weights)):
            Z = np.dot(self.weights[i], As[-1]) + self.biases[i]
            Zs.append(Z)
            if i == len(self.weights) - 1:
                As.append(softmax(Z))
            else:
                As.append(relu(Z))
        return Zs, As
