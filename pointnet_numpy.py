"""PointNet-style classifier for part categorization.

PointNet (Qi et al., CVPR 2017) core idea:
    per-point shared MLP  ->  symmetric max-pool  ->  FC head

We implement this in pure NumPy so the experiment runs without torch.
To keep backprop tractable we use a *single* hidden layer in the
per-point MLP (3 -> F) followed by max-pool, then a 2-layer FC head.
This preserves the architectural signature (per-point transform +
order-invariant pooling) while being easy to differentiate by hand.

Forward:
    x  : (B, N, 3)
    h1 = relu(x @ W1 + b1)          # (B, N, F)
    f  = max over N of h1            # (B, F)
    z1 = relu(f @ W2 + b2)           # (B, H)
    logits = z1 @ W3 + b3            # (B, C)

Backward is implemented analytically.
"""

import numpy as np


class PointNetLike:
    def __init__(self, num_classes, feat_dim=128, hidden=256, seed=0):
        rng = np.random.default_rng(seed)
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.hidden = hidden

        # Xavier init
        self.W1 = rng.normal(0, np.sqrt(2 / 3), (3, feat_dim)).astype(np.float32)
        self.b1 = np.zeros(feat_dim, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2 / feat_dim),
                             (feat_dim, hidden)).astype(np.float32)
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.W3 = rng.normal(0, np.sqrt(2 / hidden),
                             (hidden, num_classes)).astype(np.float32)
        self.b3 = np.zeros(num_classes, dtype=np.float32)

    # ---------- helpers ----------
    @staticmethod
    def _relu(x):
        return np.maximum(x, 0)

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def params(self):
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }

    def set_params(self, p):
        self.W1, self.b1 = p["W1"], p["b1"]
        self.W2, self.b2 = p["W2"], p["b2"]
        self.W3, self.b3 = p["W3"], p["b3"]

    # ---------- forward ----------
    def forward(self, x, return_cache=False):
        """x: (B, N, 3) -> logits (B, C)"""
        # per-point transform
        z1 = np.einsum("bna,af->bnf", x, self.W1) + self.b1  # (B,N,F)
        h1 = self._relu(z1)
        # max-pool over points
        f = h1.max(axis=1)  # (B,F)
        # FC head
        a2 = self._relu(f @ self.W2 + self.b2)  # (B,H)
        logits = a2 @ self.W3 + self.b3          # (B,C)
        if return_cache:
            return logits, (x, z1, h1, f, a2)
        return logits

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

    # ---------- backward ----------
    def _backward(self, x, y):
        """One batch. Returns (loss, grads)."""
        B, N, _ = x.shape
        logits, (x_, z1, h1, f, a2) = self.forward(x, return_cache=True)

        # softmax + CE
        p = self._softmax(logits)
        loss = -np.log(p[np.arange(B), y] + 1e-12).mean()
        dlogits = p
        dlogits[np.arange(B), y] -= 1
        dlogits /= B

        # FC3
        gW3 = a2.T @ dlogits
        gb3 = dlogits.sum(axis=0)
        da2 = dlogits @ self.W3.T
        dz2 = da2 * (a2 > 0)

        # FC2
        gW2 = f.T @ dz2
        gb2 = dz2.sum(axis=0)
        df = dz2 @ self.W2.T  # (B,F)

        # max-pool backward: route df to argmax positions of h1
        # h1: (B,N,F); find argmax index per (b,f)
        argmax_idx = h1.argmax(axis=1)  # (B,F)
        dh1 = np.zeros_like(h1)
        # use np.put_along_axis for vectorized scatter
        np.put_along_axis(dh1, argmax_idx[:, :, None],
                          df[:, None, :], axis=1)

        # per-point MLP backward
        dz1 = dh1 * (z1 > 0)
        gW1 = np.einsum("bna,bnf->af", x, dz1)
        gb1 = dz1.sum(axis=(0, 1))

        grads = {
            "W1": gW1, "b1": gb1,
            "W2": gW2, "b2": gb2,
            "W3": gW3, "b3": gb3,
        }
        return loss, grads

    # ---------- training ----------
    def train(self, X, y, epochs=80, batch_size=16, lr=5e-3,
              val_split=0.15, seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        M = len(X)
        perm = rng.permutation(M)
        n_val = max(2, int(M * val_split))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # Adam
        params = self.params()
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        t = 0
        history = []

        for ep in range(epochs):
            order = rng.permutation(len(X_tr))
            ep_loss, nb = 0.0, 0
            for s in range(0, len(order), batch_size):
                bidx = order[s:s + batch_size]
                xb, yb = X_tr[bidx], y_tr[bidx]
                loss, grads = self._backward(xb, yb)
                ep_loss += loss
                nb += 1
                t += 1
                params = self.params()
                for k, g in grads.items():
                    m[k] = b1 * m[k] + (1 - b1) * g
                    v[k] = b2 * v[k] + (1 - b2) * g * g
                    mh = m[k] / (1 - b1 ** t)
                    vh = v[k] / (1 - b2 ** t)
                    params[k] -= lr * mh / (np.sqrt(vh) + eps)
                self.set_params(params)
            ep_loss /= max(nb, 1)

            va_pred = self.predict(X_va)
            va_acc = float(np.mean(va_pred == y_va))
            history.append({"epoch": ep, "loss": ep_loss, "val_acc": va_acc})
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f"    epoch {ep:3d}  loss={ep_loss:.4f}  "
                      f"val_acc={va_acc:.3f}")
        return history

    def accuracy(self, X, y):
        pred = self.predict(X)
        return float(np.mean(pred == y))

    def save(self, path):
        np.savez(path, **{k: v for k, v in self.params().items()},
                 num_classes=self.num_classes,
                 feat_dim=self.feat_dim, hidden=self.hidden)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(int(d["num_classes"]), int(d["feat_dim"]),
                  int(d["hidden"]))
        net.W1, net.b1 = d["W1"], d["b1"]
        net.W2, net.b2 = d["W2"], d["b2"]
        net.W3, net.b3 = d["W3"], d["b3"]
        return net


def subsample_cloud(pc, n_points, seed=0):
    """Randomly subsample (or pad with replacement) a cloud to n_points."""
    pc = np.asarray(pc, dtype=np.float32)
    N = len(pc)
    rng = np.random.default_rng(seed)
    if N >= n_points:
        idx = rng.choice(N, n_points, replace=False)
        return pc[idx]
    idx = rng.choice(N, n_points - N, replace=True)
    return np.concatenate([pc, pc[idx]], axis=0)
