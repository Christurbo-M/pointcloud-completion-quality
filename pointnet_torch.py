"""PointNet classifier in PyTorch.

Based on PointNet: Deep Learning on Points for Object Classification (Qi et al., CVPR 2017).

Architecture:
    Input (B, N, 3)
      -> T-Net (3x3 input transform, optional)
      -> per-point MLP (3 -> 64 -> 128 -> 256 -> 1024)
      -> max-pool over points  -> global feature (1024,)
      -> FC head (1024 -> 512 -> 256 -> num_classes)

Device placement: auto-detects GPU if available; falls back to CPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np


class TNet(nn.Module):
    """Small transformation network for input alignment (3x3)."""
    def __init__(self, in_channels=3):
        super().__init__()
        self.in_channels = in_channels
        self.fc1 = nn.Linear(in_channels, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, in_channels * in_channels)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)

    def forward(self, x):
        """x: (B, N, in_channels) -> (B, in_channels, in_channels)"""
        # max-pool over points
        f = x.max(dim=1)[0]  # (B, in_channels)
        f = F.relu(self.bn1(self.fc1(f)))
        f = F.relu(self.bn2(self.fc2(f)))
        # output identity matrix + residual
        t = self.fc3(f)  # (B, in_channels * in_channels)
        t = t.view(-1, self.in_channels, self.in_channels)
        # add identity to stabilize training
        t = t + torch.eye(self.in_channels, device=x.device).unsqueeze(0)
        return t


class PointNetClassifier(nn.Module):
    """PointNet for classification."""
    def __init__(self, num_classes, use_tnet=True):
        super().__init__()
        self.num_classes = num_classes
        self.use_tnet = use_tnet

        if use_tnet:
            self.tnet = TNet(in_channels=3)

        # per-point MLP
        self.fc1 = nn.Linear(3, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 256)
        self.fc4 = nn.Linear(256, 1024)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(1024)

        # FC head
        self.fc5 = nn.Linear(1024, 512)
        self.fc6 = nn.Linear(512, 256)
        self.fc7 = nn.Linear(256, num_classes)
        self.bn5 = nn.BatchNorm1d(512)
        self.bn6 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        """x: (B, N, 3) -> logits (B, num_classes)"""
        B, N, _ = x.shape

        # T-Net (optional input transform)
        if self.use_tnet:
            t = self.tnet(x)  # (B, 3, 3)
            x = torch.bmm(x, t)  # (B, N, 3)

        # per-point MLP
        # BatchNorm1d expects (N, C) or (N, C, L); transpose (B, N, C) ->
        # (B, C, N) so the feature dim (not the point count) is normalized.
        def _mlp_bn(inp, fc, bn):
            y = fc(inp).transpose(1, 2)
            y = bn(y).transpose(1, 2)
            return F.relu(y)

        x = _mlp_bn(x, self.fc1, self.bn1)  # (B, N, 64)
        x = _mlp_bn(x, self.fc2, self.bn2)  # (B, N, 128)
        x = _mlp_bn(x, self.fc3, self.bn3)  # (B, N, 256)
        x = _mlp_bn(x, self.fc4, self.bn4)  # (B, N, 1024)

        # max-pool over points
        f = x.max(dim=1)[0]  # (B, 1024)

        # FC head
        z = F.relu(self.bn5(self.fc5(f)))
        z = self.dropout(z)
        z = F.relu(self.bn6(self.fc6(z)))
        z = self.dropout(z)
        logits = self.fc7(z)  # (B, num_classes)
        return logits

    def predict(self, x):
        """x: (B, N, 3) -> class indices (B,)"""
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=1)


def subsample_cloud_torch(pc, n_points, seed=0):
    """Randomly subsample / pad a point cloud to n_points."""
    pc = np.asarray(pc, dtype=np.float32)
    N = len(pc)
    rng = np.random.default_rng(seed)
    if N >= n_points:
        idx = rng.choice(N, n_points, replace=False)
        return pc[idx]
    idx = rng.choice(N, n_points - N, replace=True)
    return np.concatenate([pc, pc[idx]], axis=0)


def train_pointnet(X_train, y_train, num_classes, epochs=80,
                   batch_size=16, lr=1e-3, val_split=0.15, seed=0,
                   use_tnet=True, device=None, verbose=True):
    """Train PointNet classifier.

    Parameters
    ----------
    X_train : np.ndarray (M, N, 3)
        Training point clouds.
    y_train : np.ndarray (M,)
        Labels.
    num_classes : int
    epochs : int
    batch_size : int
    lr : float
    val_split : float
    seed : int
    use_tnet : bool
        Include T-Net for input alignment.
    device : torch.device or None
        If None, auto-detects GPU or falls back to CPU.
    verbose : bool

    Returns
    -------
    history : list of dicts
        Training history.
    model : PointNetClassifier
        Trained model (on CPU for portability).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"[train] using device: {device}")

    # train / val split
    M = len(X_train)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    n_val = max(2, int(M * val_split))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr = torch.from_numpy(X_train[tr_idx]).float()
    y_tr = torch.from_numpy(y_train[tr_idx]).long()
    X_va = torch.from_numpy(X_train[va_idx]).float()
    y_va = torch.from_numpy(y_train[va_idx]).long()

    train_ds = TensorDataset(X_tr, y_tr)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = PointNetClassifier(num_classes, use_tnet=use_tnet).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        nb = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            nb += 1
        ep_loss /= nb

        # validation
        model.eval()
        with torch.no_grad():
            X_va_dev = X_va.to(device)
            logits = model(X_va_dev)
            pred = logits.argmax(dim=1).cpu().numpy()
            va_acc = float(np.mean(pred == y_va.numpy()))

        history.append({"epoch": ep, "loss": ep_loss, "val_acc": va_acc})
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"    epoch {ep:3d}  loss={ep_loss:.4f}  val_acc={va_acc:.3f}")

    # move model to CPU for portability
    model.cpu()
    return history, model


def accuracy_pointnet(model, X, y, batch_size=32, device=None):
    """Compute accuracy on dataset."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    pred_all = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = X_t[i:i + batch_size].to(device)
            logits = model(xb)
            pred_all.append(logits.argmax(dim=1).cpu().numpy())
    pred = np.concatenate(pred_all)
    return float(np.mean(pred == y))


def save_model(model, path):
    """Save model to .pth file."""
    torch.save(model.state_dict(), path)


def load_model(path, num_classes, use_tnet=True, device=None):
    """Load model from .pth file."""
    model = PointNetClassifier(num_classes, use_tnet=use_tnet)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    if device:
        model.to(device)
    return model
