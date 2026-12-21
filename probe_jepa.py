from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.jepa import JEPA, preprocess

@dataclass
class Args:
    checkpoint: str = "checkpoints/jepa.pt"
    data_path: str = "data/random_transitions.npz"
    seed: int = 1                 # must match train_jepa.py so we get the SAME held-out moves
    val_fraction: float = 0.05
    probe_train_size: int = 50_000
    probe_epochs: int = 300
    probe_lr: float = 1e-2
    gate: float = 0.90

@torch.no_grad()
def features(model, obs, action, kind, batch=4096):

    out = []
    for i in range(0, len(obs), batch): #taken in batch sized chunks
        s = model.encoder(preprocess(obs[i:i + batch]))                # s_t
        a = action[i:i + batch]
        if kind == "now":
            out.append(s)
        elif kind == "now + action":
            out.append(torch.cat([s, F.one_hot(a, 7).float()], dim=1))
        elif kind == "predicted next":
            out.append(model.predictor(s, a))                           # s_hat_{t+1}
    return torch.cat(out)

def remap_labels(y_train, y_val):
    classes = y_train.unique()
    remap = {int(c): i for i, c in enumerate(classes)}
    y_tr = torch.tensor([remap[int(v)] for v in y_train])
    y_va = torch.tensor([remap.get(int(v), -1) for v in y_val])   # -1 = never seen in training
    return y_tr, y_va, classes

def linear_probe(x_train, y_train, x_val, y_val, n_classes, epochs, lr):

    mean, std = x_train.mean(0), x_train.std(0) + 1e-6       # standardise each feature
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    probe = nn.Linear(x_train.shape[1], n_classes)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(epochs):                                     # full-batch training, it's tiny
        loss = F.cross_entropy(probe(x_train), y_train)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = probe(x_val).argmax(dim=1)
    acc = (pred == y_val).float().mean().item()
    per_class = {int(c): (pred[y_val == c] == c).float().mean().item()
                 for c in y_val.unique() if c >= 0}
    return acc, per_class

if __name__ == "__main__":
    args = Args()
    torch.manual_seed(args.seed)

    # ---- the same train/val split as train_jepa.py (same seed, same randperm) ----
    d = np.load(args.data_path)
    n = len(d["action"])
    perm = torch.randperm(n)
    n_val = int(n * args.val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_idx = train_idx[:args.probe_train_size]            # 50k is plenty for a linear probe

    obs = torch.tensor(d["obs"])
    next_obs = torch.tensor(d["next_obs"])
    action = torch.tensor(d["action"])
    is_doorkey = torch.tensor(d["env"] == 0)
    labels = {
        "ahead": torch.tensor(d["ahead"]),
        "carrying": torch.tensor(d["carrying"]),
        "direction": torch.tensor(d["dir"]),
        "position": torch.tensor(d["pos"][:, 0] * 10 + d["pos"][:, 1]),   # (x, y) -> one id
        "next_ahead": next_obs[:, 3, 5, 0].long(),                          # cell ahead AFTER the move
    }

    # ---- two JEPAs: the trained one, and an untrained one for comparison ----
    trained = JEPA()
    trained.load_state_dict(torch.load(args.checkpoint)["model"])
    torch.manual_seed(12345)
    untrained = JEPA()
    models = {"trained": trained.eval(), "random": untrained.eval()}

    def run_probe(fact, kind, model, mask_tr=None, mask_va=None):
        x_tr = features(model, obs[train_idx], action[train_idx], kind)
        x_va = features(model, obs[val_idx], action[val_idx], kind)
        y_tr, y_va = labels[fact][train_idx], labels[fact][val_idx]
        if mask_tr is not None:
            x_tr, y_tr, x_va, y_va = x_tr[mask_tr], y_tr[mask_tr], x_va[mask_va], y_va[mask_va]
        y_tr, y_va, classes = remap_labels(y_tr, y_va)
        majority = (y_va == torch.bincount(y_tr).argmax()).float().mean().item()
        acc, per_class = linear_probe(x_tr, y_tr, x_va, y_va, len(classes),
                                      args.probe_epochs, args.probe_lr)
        return acc, per_class, majority, classes

    # ================= Part A: facts about the view now =================
    print("PART A - facts about the view NOW (from the summary s_t)")
    print(f"{'fact':10s} | {'majority':>8s} {'random':>7s} {'TRAINED':>8s}")
    print("-" * 42)
    for fact in ["ahead", "carrying", "direction", "position"]:
        m_tr = m_va = None
        if fact in ("direction", "position"):                 # only knowable in DoorKey
            m_tr, m_va = is_doorkey[train_idx], is_doorkey[val_idx]
        acc_t, per_t, majority, classes = run_probe(fact, "now", models["trained"], m_tr, m_va)
        acc_r, _, _, _ = run_probe(fact, "now", models["random"], m_tr, m_va)
        print(f"{fact:10s} | {majority:8.1%} {acc_r:7.1%} {acc_t:8.1%}")

    # ================= Part B: a fact about the future =================
    print("\nPART B - what will be AHEAD AFTER THE MOVE (the real gate)")
    print(f"{'features':16s} | {'random':>7s} {'TRAINED':>8s}")
    print("-" * 36)
    final = {}
    for kind in ["now + action", "predicted next"]:
        acc_t, per_t, majority, classes = run_probe("next_ahead", kind, models["trained"])
        acc_r, _, _, _ = run_probe("next_ahead", kind, models["random"])
        final[kind] = acc_t
        print(f"{kind:16s} | {acc_r:7.1%} {acc_t:8.1%}")
    print(f"(majority guess: {majority:.1%})")

    names = {1: "empty", 2: "wall", 4: "door", 5: "key", 8: "goal"}
    print("per object (trained, predicted next): " + ", ".join(
        f"{names.get(int(classes[i]), int(classes[i]))} {p:.0%}" for i, p in sorted(per_t.items())))

    ok = final["predicted next"] >= args.gate and final["predicted next"] > final["now + action"] + 0.05
    print(f"\nGATE: predicted-next probe {final['predicted next']:.1%} "
          f"(needs >= {args.gate:.0%} and clearly above 'now + action')  ->  "
          f"{'PASS' if ok else 'FAIL'}")