"""Train one ensemble member of a 3D GNN on one (split, target, seed).

    python scripts/05_train_gnn.py --model schnet --split scaffold --target gap --seed 0

Output (same schema as the GBM baseline, read by 06/07):
  results/preds/<model>__<split>__<target>__seed<k>.parquet
      columns row, part ("val"/"test"), y_true, y_pred (eV), y_std (NaN)
  results/preds/<model>__<split>__<target>__seed<k>.json   (run info, curves)
  results/ckpt/<same tag>.pt                                (best weights)

Choices (stated in the README):
* Target standardised with the TRAIN mean/std only; L1 loss on that scale.
* Checkpoint and early stopping on val MAE; val is on the train side of the
  shift, so model selection never sees the test distribution.
* Mean readout: HOMO/LUMO/gap are intensive (don't grow with size), and a
  sum readout would build in a size dependence that the size split tests.
* Ensemble members differ only in seed (init + data order).
* Fixed budget (max epochs / wall time) identical on every split.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood import TARGETS  # noqa: E402


# ------------------------------------------------------------------ graph
def radius_graph_dense(pos, batch, cutoff):
    """Edges between atoms of the same molecule closer than `cutoff` (Å).

    Pure PyTorch (no torch-cluster). A dense distance matrix per batch is
    cheap for QM9 (<=29 atoms per molecule).
    """
    d = torch.cdist(pos, pos)
    same = batch[:, None] == batch[None, :]
    mask = same & (d < cutoff)
    mask.fill_diagonal_(False)
    src, dst = mask.nonzero(as_tuple=True)
    return torch.stack([src, dst]), d[src, dst]


class DenseRadiusGraph(nn.Module):
    """Drop-in for PyG SchNet's `interaction_graph` argument."""

    def __init__(self, cutoff):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, pos, batch):
        return radius_graph_dense(pos, batch, self.cutoff)


def build_model(name, cutoff):
    if name == "schnet":
        from torch_geometric.nn.models import SchNet

        return SchNet(hidden_channels=128, num_filters=128, num_interactions=6,
                      num_gaussians=50, cutoff=cutoff, readout="mean",
                      interaction_graph=DenseRadiusGraph(cutoff))
    if name == "painn":
        raise NotImplementedError("PaiNN: src/qm9ood/painn.py (to be written)")
    raise ValueError(name)


# ------------------------------------------------------------------- loop
def run_epoch(model, loader, col, mu, sd, device, opt=None):
    """One pass; returns (MAE in eV, predictions in eV)."""
    train = opt is not None
    model.train(train)
    preds, abs_err, n = [], 0.0, 0
    with torch.set_grad_enabled(train):
        for b in loader:
            b = b.to(device, non_blocking=True)
            y = b.y[:, col]
            out = model(b.z, b.pos, b.batch).view(-1)
            if train:
                loss = (out - (y - mu) / sd).abs().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            p = out.detach() * sd + mu
            abs_err += (p - y).abs().sum().item()
            n += y.numel()
            if not train:
                preds.append(p.cpu())
    return abs_err / n, (torch.cat(preds).numpy() if preds else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="schnet", choices=["schnet", "painn"])
    ap.add_argument("--split", required=True)
    ap.add_argument("--target", required=True, choices=list(TARGETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data/qm9_pyg")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/preds")
    ap.add_argument("--ckpt-dir", default="results/ckpt")
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--max-hours", type=float, default=10.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap each part")
    a = ap.parse_args()

    from torch_geometric.datasets import QM9
    from torch_geometric.loader import DataLoader

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    col = TARGETS[a.target]
    tag = f"{a.model}__{a.split}__{a.target}__seed{a.seed}"

    ds = QM9(a.root)
    sp = np.load(Path(a.splits) / f"{a.split}.npz")
    idx = {k: np.sort(sp[k])[: a.limit] for k in ("train", "val", "test")}

    y_all = ds._data.y[:, col]
    mu = y_all[torch.as_tensor(idx["train"])].mean().item()
    sd = y_all[torch.as_tensor(idx["train"])].std().item()

    g = torch.Generator().manual_seed(a.seed)
    kw = dict(batch_size=a.batch_size, num_workers=a.num_workers,
              pin_memory=device.type == "cuda")
    loaders = {
        "train": DataLoader(ds[torch.as_tensor(idx["train"])], shuffle=True,
                            generator=g, drop_last=True, **kw),
        "val": DataLoader(ds[torch.as_tensor(idx["val"])], shuffle=False, **kw),
        "test": DataLoader(ds[torch.as_tensor(idx["test"])], shuffle=False, **kw),
    }

    model = build_model(a.model, a.cutoff).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                       patience=10, min_lr=1e-6)
    ckpt = Path(a.ckpt_dir) / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    print(f"{tag}: train {len(idx['train'])} val {len(idx['val'])} "
          f"test {len(idx['test'])} | target mean {mu:.3f} std {sd:.3f} eV | "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params | {device}",
          flush=True)

    best, best_ep, curve, t0 = float("inf"), -1, [], time.time()
    for ep in range(a.max_epochs):
        tr, _ = run_epoch(model, loaders["train"], col, mu, sd, device, opt)
        va, _ = run_epoch(model, loaders["val"], col, mu, sd, device)
        sched.step(va)
        curve.append(dict(epoch=ep, train_mae=tr, val_mae=va,
                          lr=opt.param_groups[0]["lr"]))
        if va < best:
            best, best_ep = va, ep
            torch.save(model.state_dict(), ckpt)
        hours = (time.time() - t0) / 3600
        print(f"ep {ep:3d}  train {1e3*tr:7.1f}  val {1e3*va:7.1f} meV  "
              f"best {1e3*best:7.1f} @ {best_ep}  {hours:.2f} h", flush=True)
        if ep - best_ep >= a.patience or hours > a.max_hours:
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    rows, parts, preds = [], [], []
    for part in ("val", "test"):
        _, p = run_epoch(model, loaders[part], col, mu, sd, device)
        rows.append(idx[part])
        parts.append(np.full(len(idx[part]), part))
        preds.append(p)
    rows = np.concatenate(rows)
    out = pd.DataFrame(dict(row=rows, part=np.concatenate(parts),
                            y_true=y_all[torch.as_tensor(rows)].numpy().astype(float),
                            y_pred=np.concatenate(preds).astype(float),
                            y_std=np.nan))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.to_parquet(Path(a.out) / f"{tag}.parquet", index=False)

    test = out[out.part == "test"]
    info = dict(tag=tag, best_epoch=best_ep, epochs_run=len(curve),
                hours=round((time.time() - t0) / 3600, 3),
                val_mae=best, test_mae=float((test.y_true - test.y_pred).abs().mean()),
                target_mean=mu, target_std=sd, args=vars(a), curve=curve)
    (Path(a.out) / f"{tag}.json").write_text(json.dumps(info, indent=1))
    print(f"done {tag}: best epoch {best_ep}, val {1e3*best:.1f} meV, "
          f"test {1e3*info['test_mae']:.1f} meV", flush=True)


if __name__ == "__main__":
    main()
