"""The trained classification head.

This is the only part of the router that has weights. Everything upstream of it
is frozen: the decoder, the encoder, the TF-IDF vocabulary. That is what makes
the whole router experiment cheap enough to sweep exhaustively, because features
are computed once, cached, and reused across every configuration.

Two backends, one contract
--------------------------
``numpy`` is a reference implementation. ``torch`` is the production path. Both
implement identical maths (softmax regression, AdamW with decoupled weight decay,
early stopping on dev macro-F1) and are checked against each other in
``tests/test_head_backends.py``.

The reference backend is not decoration. It means the router can be trained and
the convergence gate verified on a laptop with no CUDA, no torch and no model
weights, which is the difference between validating the pipeline before booking
GPU time and discovering a label-alignment bug at 2am on the node. A linear head
over a few hundred cached feature vectors is a problem numpy handles in
milliseconds, so there is no performance argument for torch here; torch earns its
place only once a LoRA fine-tune is on the table.

Standardisation is on by default, and the reason is narrower than it first looks.
Decoder hidden states carry a handful of dimensions with magnitudes far above the
rest (the outlier features of large transformers). The intuition is that those
dimensions swamp the gradient, but AdamW's per-parameter step sizes already
absorb most of that. Measured on synthetic data with two pure-noise outlier
dimensions (``tests/test_head.py::test_standardize_rescues_extreme_outliers``):

    outlier scale    1e0    1e2    1e4    1e6
    delta dev F1   +0.011 -0.002 +0.021 +0.463

So standardisation buys nothing up to about 1e4 and rescues the extreme case
outright. It is on by default because it costs one pass over the features and
removes a whole failure mode, not because it is doing heavy lifting in the normal
case. Worth knowing which of those two claims is true before repeating it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chartgen.router.labels import NUM_LABELS


@dataclass
class HeadConfig:
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 32
    max_epochs: int = 200
    #: Epochs without dev improvement before stopping. Ignored when no dev set.
    patience: int = 20
    standardize: bool = True
    #: Applied to the input features. Only the torch backend implements it; the
    #: numpy reference ignores a non-zero value and says so in the history.
    dropout: float = 0.0
    seed: int = 0
    backend: str = "numpy"
    #: Adam betas/eps, exposed because the professor wants every setting visible
    #: and changeable rather than buried.
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((y.shape[0], k), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int = NUM_LABELS) -> float:
    """Unweighted mean per-class F1.

    Implemented here rather than imported from sklearn so the head has no
    dependency beyond numpy, and so the early-stopping criterion is identical
    across both backends. Verified against sklearn in the test suite.
    """
    f1s = []
    for c in range(k):
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        f1s.append(1.0 if denom == 0 else (2 * tp) / denom)
    return float(np.mean(f1s))


class _Standardizer:
    """Zero-mean unit-variance per feature, fitted on train only."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> _Standardizer:
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        # A constant feature has zero variance; dividing would produce inf/nan.
        scale[scale < 1e-8] = 1.0
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            return X
        return (X - self.mean_) / self.scale_

    def state(self) -> dict[str, Any]:
        if self.mean_ is None:
            return {}
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    def load_state(self, state: dict[str, Any]) -> None:
        if state:
            self.mean_ = np.asarray(state["mean"], dtype=np.float64)
            self.scale_ = np.asarray(state["scale"], dtype=np.float64)


class LinearHead:
    """Softmax regression over frozen features."""

    def __init__(self, config: HeadConfig | None = None, n_classes: int = NUM_LABELS):
        self.config = config or HeadConfig()
        self.n_classes = n_classes
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.scaler = _Standardizer()
        self.history: dict[str, Any] = {}
        #: Set by calibrate(); 1.0 means uncalibrated.
        self.temperature: float = 1.0

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> dict[str, Any]:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(
                f"labels must be in [0, {self.n_classes - 1}], got "
                f"[{y.min()}, {y.max()}] -- check LABEL_ORDER alignment"
            )

        if self.config.standardize:
            self.scaler.fit(X)
        X = self.scaler.transform(X)
        if X_dev is not None:
            X_dev = self.scaler.transform(np.asarray(X_dev, dtype=np.float64))
            y_dev = np.asarray(y_dev, dtype=np.int64)

        if self.config.backend == "torch":
            return self._fit_torch(X, y, X_dev, y_dev)
        return self._fit_numpy(X, y, X_dev, y_dev)

    # ------------------------------------------------------- numpy backend
    def _fit_numpy(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_dev: np.ndarray | None,
        y_dev: np.ndarray | None,
    ) -> dict[str, Any]:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        n, d = X.shape
        k = self.n_classes

        # Small symmetric init. Zero init also converges for a convex problem but
        # makes the two backends harder to compare step for step.
        W = rng.normal(0.0, 0.01, size=(d, k))
        b = np.zeros(k)
        mW = np.zeros_like(W); vW = np.zeros_like(W)
        mb = np.zeros_like(b); vb = np.zeros_like(b)
        Y = _one_hot(y, k)
        step = 0

        best = {"f1": -1.0, "epoch": -1, "W": W.copy(), "b": b.copy()}
        hist = {"train_loss": [], "train_acc": [], "dev_f1": [], "dev_acc": []}
        bad_epochs = 0
        batch = max(1, min(cfg.batch_size, n))

        for epoch in range(cfg.max_epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                xb, yb = X[idx], Y[idx]
                logits = xb @ W + b
                P = _softmax(logits)
                # Mean cross-entropy over the batch.
                epoch_loss += float(-np.sum(yb * np.log(P + 1e-12)))
                dlogits = (P - yb) / xb.shape[0]
                gW = xb.T @ dlogits
                gb = dlogits.sum(axis=0)

                step += 1
                b1, b2 = cfg.beta1, cfg.beta2
                mW = b1 * mW + (1 - b1) * gW
                vW = b2 * vW + (1 - b2) * (gW * gW)
                mb = b1 * mb + (1 - b1) * gb
                vb = b2 * vb + (1 - b2) * (gb * gb)
                mW_h = mW / (1 - b1**step)
                vW_h = vW / (1 - b2**step)
                mb_h = mb / (1 - b1**step)
                vb_h = vb / (1 - b2**step)
                # AdamW: weight decay applied to the parameter, not the gradient,
                # and not applied to the bias.
                W -= cfg.lr * (mW_h / (np.sqrt(vW_h) + cfg.eps) + cfg.weight_decay * W)
                b -= cfg.lr * (mb_h / (np.sqrt(vb_h) + cfg.eps))

            self.W, self.b = W, b
            train_pred = np.argmax(X @ W + b, axis=1)
            hist["train_loss"].append(epoch_loss / n)
            hist["train_acc"].append(float(np.mean(train_pred == y)))

            if X_dev is not None:
                dev_pred = np.argmax(X_dev @ W + b, axis=1)
                f1 = macro_f1(y_dev, dev_pred, k)
                hist["dev_f1"].append(f1)
                hist["dev_acc"].append(float(np.mean(dev_pred == y_dev)))
                if f1 > best["f1"] + 1e-6:
                    best = {"f1": f1, "epoch": epoch, "W": W.copy(), "b": b.copy()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= cfg.patience:
                        break

        if X_dev is not None and best["epoch"] >= 0:
            # Restore the best-dev weights rather than the last epoch's.
            self.W, self.b = best["W"], best["b"]

        self.history = {
            **hist,
            "backend": "numpy",
            "epochs_run": len(hist["train_loss"]),
            "best_dev_f1": best["f1"] if X_dev is not None else None,
            "best_epoch": best["epoch"] if X_dev is not None else None,
            "final_train_acc": hist["train_acc"][-1] if hist["train_acc"] else None,
            "n_train": int(n),
            "n_features": int(d),
            "dropout_ignored": cfg.dropout > 0,
            "config": cfg.to_dict(),
        }
        return self.history

    # ------------------------------------------------------- torch backend
    def _fit_torch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_dev: np.ndarray | None,
        y_dev: np.ndarray | None,
    ) -> dict[str, Any]:
        try:
            import torch
            from torch import nn
        except ImportError as exc:  # pragma: no cover - exercised on the node
            raise ImportError(
                "backend='torch' needs the models extra: pip install -e '.[models]'. "
                "The numpy backend is numerically equivalent and needs nothing."
            ) from exc

        cfg = self.config
        torch.manual_seed(cfg.seed)
        device = torch.device("cpu")  # the head is tiny; data transfer dominates
        n, d = X.shape
        k = self.n_classes

        Xt = torch.tensor(X, dtype=torch.float32, device=device)
        yt = torch.tensor(y, dtype=torch.long, device=device)
        model = nn.Sequential(
            nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity(),
            nn.Linear(d, k),
        ).to(device)
        # Match the numpy init so the two backends are comparable.
        with torch.no_grad():
            gen = torch.Generator().manual_seed(cfg.seed)
            linear = model[-1]
            linear.weight.copy_(
                torch.normal(0.0, 0.01, size=(k, d), generator=gen)
            )
            linear.bias.zero_()

        # Weight decay on the weight only, never the bias.
        opt = torch.optim.AdamW(
            [
                {"params": [linear.weight], "weight_decay": cfg.weight_decay},
                {"params": [linear.bias], "weight_decay": 0.0},
            ],
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.eps,
        )
        loss_fn = nn.CrossEntropyLoss()

        Xd = yd = None
        if X_dev is not None:
            Xd = torch.tensor(X_dev, dtype=torch.float32, device=device)
            yd = np.asarray(y_dev, dtype=np.int64)

        hist = {"train_loss": [], "train_acc": [], "dev_f1": [], "dev_acc": []}
        best = {"f1": -1.0, "epoch": -1, "state": None}
        bad_epochs = 0
        batch = max(1, min(cfg.batch_size, n))

        for epoch in range(cfg.max_epochs):
            model.train()
            perm = torch.randperm(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = perm[start : start + batch]
                opt.zero_grad()
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(idx)

            model.eval()
            with torch.no_grad():
                train_pred = model(Xt).argmax(dim=1).cpu().numpy()
            hist["train_loss"].append(total / n)
            hist["train_acc"].append(float(np.mean(train_pred == y)))

            if Xd is not None:
                with torch.no_grad():
                    dev_pred = model(Xd).argmax(dim=1).cpu().numpy()
                f1 = macro_f1(yd, dev_pred, k)
                hist["dev_f1"].append(f1)
                hist["dev_acc"].append(float(np.mean(dev_pred == yd)))
                if f1 > best["f1"] + 1e-6:
                    best = {
                        "f1": f1,
                        "epoch": epoch,
                        "state": {kk: v.clone() for kk, v in model.state_dict().items()},
                    }
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= cfg.patience:
                        break

        if best["state"] is not None:
            model.load_state_dict(best["state"])
        with torch.no_grad():
            self.W = linear.weight.detach().cpu().numpy().T.astype(np.float64)
            self.b = linear.bias.detach().cpu().numpy().astype(np.float64)

        self.history = {
            **hist,
            "backend": "torch",
            "epochs_run": len(hist["train_loss"]),
            "best_dev_f1": best["f1"] if Xd is not None else None,
            "best_epoch": best["epoch"] if Xd is not None else None,
            "final_train_acc": hist["train_acc"][-1] if hist["train_acc"] else None,
            "n_train": int(n),
            "n_features": int(d),
            "dropout_ignored": False,
            "config": cfg.to_dict(),
        }
        return self.history

    # ------------------------------------------------------------- predict
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.W is None or self.b is None:
            raise RuntimeError("head is not fitted")
        X = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return X @ self.W + self.b

    def predict_proba(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        logits = self.decision_function(X)
        if calibrated and self.temperature != 1.0:
            logits = logits / self.temperature
        return _softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.decision_function(X), axis=1)

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "W": self.W.tolist() if self.W is not None else None,
            "b": self.b.tolist() if self.b is not None else None,
            "scaler": self.scaler.state(),
            "temperature": self.temperature,
            "n_classes": self.n_classes,
            "config": self.config.to_dict(),
            # History is kept with the weights on purpose: a head without its
            # training curve cannot be audited later.
            "history": {
                k: v for k, v in self.history.items() if k != "config"
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> LinearHead:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        head = cls(HeadConfig(**payload["config"]), n_classes=payload["n_classes"])
        head.W = np.asarray(payload["W"], dtype=np.float64) if payload["W"] else None
        head.b = np.asarray(payload["b"], dtype=np.float64) if payload["b"] else None
        head.scaler.load_state(payload.get("scaler") or {})
        head.temperature = payload.get("temperature", 1.0)
        head.history = payload.get("history", {})
        return head
