import os
import time
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

np.random.seed(42)
start = time.time()

# ---- Data ----
# Put train.csv next to this file or adjust the path below.
DATA_PATH = os.path.join(os.path.dirname(__file__), "train.csv")
arr = pd.read_csv(DATA_PATH).to_numpy()
m, n = arr.shape  # col 0 = label, cols 1..784 = pixels

dev_size = 10_000
dev = arr[:dev_size].T
y_dev = dev[0].astype(int)
X_dev = (dev[1:n] / 255.0).astype(np.float32)          # (784, dev_m)

train = arr[dev_size:].T
y_train = train[0].astype(int)
X_train = (train[1:n] / 255.0).astype(np.float32)      # (784, train_m)

# ---- KNN (L2) ----
def knn_predict(X_train, y_train, x_query, k=5):
    """
    x_query: (784, 1)
    returns: int label
    """
    # Compute squared L2 distances to all training samples (vectorized per query)
    diff = X_train - x_query            # (784, train_m)
    dists = np.sum(diff * diff, axis=0) # (train_m,)
    idx = np.argpartition(dists, k)[:k] # indices of k nearest neighbors (unordered)
    votes = y_train[idx]
    vals, counts = np.unique(votes, return_counts=True)
    return int(vals[np.argmax(counts)])

def evaluate(X_train, y_train, X_dev, y_dev, k=5, max_samples=None, log_every=500):
    total = X_dev.shape[1] if max_samples is None else min(max_samples, X_dev.shape[1])
    correct = 0
    for i in range(total):
        pred = knn_predict(X_train, y_train, X_dev[:, i:i+1], k=k)
        if pred == int(y_dev[i]):
            correct += 1
        if (i + 1) % log_every == 0:
            print(f"[{i+1}/{total}] acc={correct/(i+1):.4f}")
    acc = correct / total
    return acc, correct, total

def show_example(idx, k=5):
    """Quick visual check on a dev sample."""
    pred = knn_predict(X_train, y_train, X_dev[:, idx:idx+1], k=k)
    labl = int(y_dev[idx])
    print(f"Prediction: {pred} | Label: {labl}")
    img = (X_dev[:, idx].reshape(28, 28) * 255.0)
    plt.gray(); plt.imshow(img, interpolation="nearest"); plt.show()

if __name__ == "__main__":
    print(f"Train: {X_train.shape[1]} | Dev: {X_dev.shape[1]}")
    k = 5
    # KNN on full 10k can be slow; start with 2000 for a quick, credible run.
    acc, corr, tot = evaluate(X_train, y_train, X_dev, y_dev, k=k, max_samples=2000)
    print(f"K={k}  Accuracy: {acc:.4f}  ({corr}/{tot})")
    print(f"Elapsed: {time.time() - start:.2f}s")
    # show_example(310, k=k)  # uncomment to visualize one sample