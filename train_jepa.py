import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from models.jepa import JEPA, preprocess, effective_rank

class Args:
    data_path: str = "data/random_transitions.npz"
    seed: int = 1
    total_steps: int = 5_000
    batch_size: int = 256
    lr: float = 1e-3
    embed_dim: int = 64
    ema_tau: float = 0.99
    var_coef: float = 1.0
    val_fraction: float = 0.05        # 5% of moves held out, never trained on
    log_every: int = 250
    save_path: str = "checkpoints/jepa.pt"

def evaluate(model, obs, action, next_obs, changed):

    s = model.encoder(preprocess(obs))
    guess = model.predictor(s, action)
    answer = model.target_encoder(preprocess(next_obs))
    jepa_err = ((guess - answer) ** 2).mean(dim=-1)                 # per move

    # baseline:  the next summary = this view's summary (nothing changes)
    copy_guess = model.target_encoder(preprocess(obs))
    copy_err = ((copy_guess - answer) ** 2).mean(dim=-1)

    return {
        "val_err": jepa_err.mean().item(),
        "copy_err": copy_err.mean().item(),
        "surprise_changed": jepa_err[changed].mean().item(),
        "surprise_same": jepa_err[~changed].mean().item(),
        "val_eff_rank": effective_rank(s),
        "val_spread": s.std(dim=0).mean().item(),
    }

if __name__ == "__main__":
    args = Args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

#data
    d = np.load(args.data_path)
    obs = torch.tensor(d["obs"])            # (200000, 7, 7, 3) uint8
    action = torch.tensor(d["action"])      # (200000,)
    next_obs = torch.tensor(d["next_obs"])  # (200000, 7, 7, 3) uint8
    n = len(action)

    perm = torch.randperm(n)
    n_val = int(n * args.val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    val_obs, val_action, val_next = obs[val_idx], action[val_idx], next_obs[val_idx]
    val_changed = (val_obs != val_next).flatten(1).any(dim=1)   # did the view change?
    print(f"train moves: {len(train_idx):,}   val moves: {n_val:,}   "
          f"(view changed in {val_changed.float().mean():.1%} of val moves)")

#model
    model = JEPA(embed_dim=args.embed_dim, ema_tau=args.ema_tau, var_coef=args.var_coef)
    trainable = [p for p in model.parameters() if p.requires_grad]   # encoder + predictor only
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    run_name = f"jepa__var{args.var_coef}__tau{args.ema_tau}__seed{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")

#train
    start = time.time()
    for step in range(args.total_steps + 1):
        idx = train_idx[torch.randint(0, len(train_idx), (args.batch_size,))]

        total, stats = model.loss(obs[idx], action[idx], next_obs[idx])
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        model.update_target()                       # EMA: teacher moves 1% toward student

        if step % args.log_every == 0:
            ev = evaluate(model, val_obs, val_action, val_next, val_changed)
            ratio = ev["surprise_changed"] / max(ev["surprise_same"], 1e-8)
            print(f"step {step:5d} | pred {stats['pred_loss']:.4f}  var {stats['var_loss']:.4f} | "
                  f"spread {ev['val_spread']:.2f}  rank {ev['val_eff_rank']:5.1f} | "
                  f"val err {ev['val_err']:.4f} vs copy {ev['copy_err']:.4f} | "
                  f"surprise changed/same {ratio:5.1f}x | {time.time() - start:.0f}s")
            for k, v in {**stats, **ev, "surprise_ratio": ratio}.items():
                writer.add_scalar(f"jepa/{k}", v, step)

#save
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args)}, args.save_path)
    print(f"\nsaved to {args.save_path}")
    writer.close()
