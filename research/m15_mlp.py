"""MLP training and frame-level metrics shared by m15 and label experiments."""

import random

import numpy as np
import torch
import torch.nn as nn

DEFAULT_WIDTHS = (128, 64)


def mlp(widths=DEFAULT_WIDTHS):
    layers = []
    inputs = 63
    for width in widths:
        layers.extend((nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(0.2)))
        inputs = width
    layers.append(nn.Linear(inputs, 24))
    return nn.Sequential(*layers)


def aug(X, rng):
    X = X.copy()
    th = rng.uniform(-10, 10, len(X)) * np.pi / 180
    c, sn = np.cos(th), np.sin(th)
    x, y = X[:, 0::3].copy(), X[:, 1::3].copy()
    X[:, 0::3] = x * c[:, None] - y * sn[:, None]
    X[:, 1::3] = x * sn[:, None] + y * c[:, None]
    N = rng.normal(0, 0.02, X.shape).astype(np.float32)
    N[:, :3] = 0  # 손목 좌표는 정규화 후 항상 0이다.
    return X + N


def train(Xtr, ytr, seed, epochs, Xva=None, yva=None, *, widths=DEFAULT_WIDTHS):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Tn = lambda a: torch.tensor((a - mu) / sd)
    rng = np.random.default_rng(seed)
    yy = torch.tensor(ytr)
    m = mlp(widths)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    best, bep, bs = -1, -1, None
    for ep in range(epochs):
        xt = Tn(aug(Xtr, rng)).float()
        m.train()
        perm = torch.randperm(len(xt), generator=g)
        for k in range(0, len(xt), 64):
            b = perm[k:k + 64]
            opt.zero_grad()
            lf(m(xt[b]), yy[b]).backward()
            opt.step()
        if Xva is not None:
            m.eval()
            with torch.no_grad():
                a = (m(Tn(Xva)).argmax(1).numpy() == yva).mean()
            if a > best:
                best, bep, bs = a, ep + 1, {k: v.clone() for k, v in m.state_dict().items()}
    if bs:
        m.load_state_dict(bs)
    m.eval()
    return m, mu, sd, bep


def f1s(t, p):
    o = []
    for c in range(24):
        tp = ((t == c) & (p == c)).sum()
        fp = ((t != c) & (p == c)).sum()
        fn = ((t == c) & (p != c)).sum()
        o.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return np.array(o)
