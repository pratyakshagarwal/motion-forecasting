import os, json, math, shutil, time, subprocess, torch, torch.nn as nn, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

from motion_forecasting.helperfn import variety_loss, flip_y, evaluate, report

LOG = ["ep", "train_loss", "val_sel", "val_top1ADE", "val_minADE6", "val_minFDE6", "lr", "grad_norm", "sec"]

def set_seed(s):
    import random, numpy as np
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def save(obj, path):                                       # atomic: a crash mid-write can't corrupt the file
    torch.save(obj, str(path) + ".tmp"); os.replace(str(path) + ".tmp", path)

def plot_run(run_dir, show=False):                         # reads log.csv, so it works mid-training too
    rd = Path(run_dir); h = pd.read_csv(rd / "log.csv"); fig, ax = plt.subplots(1, 4, figsize=(19, 3.6))
    ax[0].plot(h.ep, h.train_loss); ax[0].set_title("train loss")
    for c in ("val_top1ADE", "val_minADE6", "val_minFDE6"): ax[1].plot(h.ep, h[c], label=c)
    ax[1].axvline(h.ep[h.val_sel.idxmin()], ls="--", c="gray"); ax[1].set_title("validation (mean, m)"); ax[1].legend()
    ax[2].plot(h.ep, h.lr); ax[2].set_title("learning rate"); ax[3].plot(h.ep, h.grad_norm); ax[3].set_title("grad norm (before clip)")
    for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
    fig.suptitle(rd.name); fig.tight_layout(); fig.savefig(rd / "curves.png", dpi=110); plt.close(fig)
    if show: from IPython.display import display, Image; display(Image(str(rd / "curves.png")))

def plot_runs(names, root="../runs", col="val_minFDE6"):   # overlay several runs
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in names: h = pd.read_csv(Path(root) / n / "log.csv"); ax.plot(h.ep, h[col], label=n)
    ax.set_xlabel("epoch"); ax.set_ylabel(col); ax.legend(); ax.grid(alpha=.3); return fig

def train(model_cls, model_kw, dls, lr, epochs, name=None, loss_fn=variety_loss, loss_kw=None, flip_aug=False, seed=0,
          wd=1e-2, clip=1.0, pct_start=0.1, sel="minADE@6", patience=None, resume=False, overwrite=False,
          root="../runs", meta=None, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu"); train_dl, val_dl, test_dl = dls; loss_kw = loss_kw or {}
    name = name or f"{model_cls.__name__}_{time.strftime('%m%d_%H%M')}"; rd = Path(root) / name
    if rd.exists() and not (resume or overwrite): raise FileExistsError(f"{rd} exists: new name, resume=True or overwrite=True")
    if rd.exists() and overwrite and not resume: shutil.rmtree(rd)
    rd.mkdir(parents=True, exist_ok=True); set_seed(seed)

    model = model_cls(**model_kw).to(dev); n_par = sum(p.numel() for p in model.parameters()); print(f"{name}: {n_par:,} params")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_dl), pct_start=pct_start)
    try: git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception: git = None
    cfg = dict(name=name, model=model_cls.__name__, model_kw=model_kw, lr=lr, epochs=epochs, loss=loss_fn.__name__, loss_kw=loss_kw,
               flip_aug=flip_aug, seed=seed, wd=wd, clip=clip, sel=sel, params=n_par, git=git, n_train=len(getattr(train_dl.sampler, "rows", ())))
    (rd / "config.json").write_text(json.dumps(cfg, indent=1))

    ep0, best, best_ep, bad = 0, float("inf"), 0, 0
    if resume and (rd / "last.pt").exists():
        ck = torch.load(rd / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ep0, best, best_ep, bad = ck["ep"], ck["best"], ck["best_ep"], ck["bad"]
        if hasattr(train_dl.sampler, "ep"): train_dl.sampler.ep = ep0         # keep the per-epoch shuffle sequence going
        print(f"resumed from epoch {ep0}")
    else:
        r0 = evaluate(model, val_dl, dev)
        assert (r0["top1_ade"] - r0["b_ade"]).abs().max() < 0.1, "untrained model is not within 10 cm of the baseline: pipeline bug"
        report("before training", r0, "validation"); pd.DataFrame(columns=LOG).to_csv(rd / "log.csv", index=False)

    t0 = time.time()
    try:
        for ep in range(ep0 + 1, epochs + 1):
            model.train(); te, run, gn, nb = time.time(), torch.zeros((), device=dev), torch.zeros((), device=dev), 0
            for b in train_dl:
                b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
                if flip_aug: b = flip_y(b)
                trajs, logits, _ = model(b)
                loss = loss_fn(trajs, logits, b["fut"], **loss_kw)
                opt.zero_grad(set_to_none=True); loss.backward()
                gn += nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step(); sched.step(); run += loss.detach(); nb += 1      # no per-step .item(): the GPU is never made to wait
            run, gn = run.item() / nb, gn.item() / nb
            if not math.isfinite(run): raise RuntimeError(f"non-finite loss in epoch {ep}: last.pt holds epoch {ep - 1}")

            v = evaluate(model, val_dl, dev); s = v[sel].mean().item()
            row = dict(ep=ep, train_loss=run, val_sel=s, val_top1ADE=v["top1_ade"].mean().item(), val_minADE6=v["minADE@6"].mean().item(),
                       val_minFDE6=v["minFDE@6"].mean().item(), lr=sched.get_last_lr()[0], grad_norm=gn, sec=time.time() - te)
            pd.DataFrame([row]).to_csv(rd / "log.csv", mode="a", header=False, index=False)
            if s < best: best, best_ep, bad = s, ep, 0; save(model.state_dict(), rd / "best.pt")
            else: bad += 1
            save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep, best=best, best_ep=best_ep, bad=bad), rd / "last.pt")
            if ep == ep0 + 1 or ep % 5 == 0 or ep == epochs:
                print(f"ep {ep:3d}  train loss {run:6.3f}  val top-1 ADE {row['val_top1ADE']:6.3f}  minADE@6 {row['val_minADE6']:6.3f}  "
                      f"minFDE@6 {row['val_minFDE6']:6.3f}  ({time.time() - t0:.0f}s)")
            if ep % 10 == 0: plot_run(rd)
            if patience and bad >= patience: print(f"early stop at epoch {ep} (best epoch {best_ep})"); break
    except KeyboardInterrupt: print(f"interrupted: resume with resume=True (last finished epoch is in last.pt)")

    plot_run(rd)
    if not (rd / "best.pt").exists(): return model, rd
    model.load_state_dict(torch.load(rd / "best.pt", map_location=dev))
    r_val, r_test = evaluate(model, val_dl, dev), evaluate(model, test_dl, dev)
    save({"val": r_val, "test": r_test, "meta": meta, "cfg": cfg, "best_ep": best_ep}, rd / "results.pt")   # per-scene arrays for compare()
    report("best checkpoint", r_val, "validation"); report("TEST", r_test, "test")
    return model, rd