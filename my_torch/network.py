import numpy as np


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(z.dtype)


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

    def backward(self, Zs, As, Y, l2=0.0):
        """Gradients de la cross-entropy (+ L2) par rapport a chaque W et b."""
        m = Y.shape[1]
        dWs = [None] * len(self.weights)
        dbs = [None] * len(self.biases)
        # softmax + cross-entropy : la derivee se simplifie en A - Y
        dZ = As[-1] - Y
        for i in reversed(range(len(self.weights))):
            dWs[i] = np.dot(dZ, As[i].T) / m + l2 * self.weights[i]
            dbs[i] = np.sum(dZ, axis=1, keepdims=True) / m
            if i > 0:
                dZ = np.dot(self.weights[i].T, dZ) * relu_derivative(Zs[i - 1])
        return dWs, dbs

    def update(self, dWs, dbs, learning_rate):
        """Descente de gradient classique."""
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * dWs[i]
            self.biases[i] -= learning_rate * dbs[i]

    def predict_proba(self, X):
        _, As = self.forward(X)
        return As[-1]

    def predict(self, X):
        """Indice de la classe predite pour chaque exemple (colonne)."""
        return np.argmax(self.predict_proba(X), axis=0)

    def evaluate(self, X, Y):
        """Retourne (loss, accuracy) sur X avec Y en one-hot."""
        A = self.predict_proba(X)
        loss = cross_entropy_loss(Y, A)
        accuracy = np.mean(np.argmax(A, axis=0) == np.argmax(Y, axis=0))
        return loss, accuracy

    def train(self, X, Y, epochs=10, learning_rate=0.01, batch_size=32,
              l2=0.0, X_val=None, Y_val=None, patience=None, verbose=True):
        """Mini-batch SGD, avec early stopping sur le set de validation si patience est donne."""
        m = X.shape[1]
        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        best_val_loss = np.inf
        best_params = None
        epochs_without_improvement = 0

        for epoch in range(epochs):
            permutation = np.random.permutation(m)
            X_shuffled = X[:, permutation]
            Y_shuffled = Y[:, permutation]
            for start in range(0, m, batch_size):
                X_batch = X_shuffled[:, start:start + batch_size]
                Y_batch = Y_shuffled[:, start:start + batch_size]
                Zs, As = self.forward(X_batch)
                dWs, dbs = self.backward(Zs, As, Y_batch, l2)
                self.update(dWs, dbs, learning_rate)

            loss, accuracy = self.evaluate(X, Y)
            history["loss"].append(loss)
            history["accuracy"].append(accuracy)
            message = f"epoch {epoch + 1}/{epochs} - loss {loss:.4f} - acc {accuracy:.4f}"

            if X_val is not None and Y_val is not None:
                val_loss, val_accuracy = self.evaluate(X_val, Y_val)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_accuracy)
                message += f" - val_loss {val_loss:.4f} - val_acc {val_accuracy:.4f}"
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = ([W.copy() for W in self.weights],
                                   [b.copy() for b in self.biases])
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

            if verbose:
                print(message)
            if patience is not None and epochs_without_improvement >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch + 1}")
                break

        if patience is not None and best_params is not None:
            self.weights, self.biases = best_params
        return history

    def save(self, path):
        """Sauvegarde l'architecture et les poids au format npz."""
        params = {"layers": np.array(self.layers)}
        for i in range(len(self.weights)):
            params[f"W{i}"] = self.weights[i]
            params[f"b{i}"] = self.biases[i]
        # file object pour que numpy n'ajoute pas l'extension .npz
        with open(path, "wb") as f:
            np.savez(f, **params)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = np.load(f)
            network = cls([int(size) for size in data["layers"]])
            network.weights = [data[f"W{i}"] for i in range(len(network.layers) - 1)]
            network.biases = [data[f"b{i}"] for i in range(len(network.layers) - 1)]
        return network
