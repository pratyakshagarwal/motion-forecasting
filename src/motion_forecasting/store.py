import json, torch
import numpy as np
from pathlib import Path

class PackedStore:
    def __init__(self, root, hid=None):
        self.root = Path(root); man = json.loads((self.root / "manifest.json").read_text())
        assert man["complete"], "store not fully built"
        assert hid is None or man["hash"] == hid, "tokenizer changed since this store was built"
        sds = sorted(self.root.glob("shard_*")); assert all((s / "DONE").exists() for s in sds), "unfinished shard"
        self.sh = [{k: np.load(sd / f"{k}.npy", mmap_mode="r") for k in
                    ("agents", "agent_m", "agent_t", "lanes", "lane_m", "v49", "fut")} for sd in sds]
        offs = [(np.load(sd / "agent_off.npy"), np.load(sd / "lane_off.npy")) for sd in sds]
        self.ids = np.concatenate([np.load(sd / "ids.npy") for sd in sds])
        self.a0, self.l0 = (np.concatenate([o[j][:-1] for o in offs]) for j in (0, 1))                 # start row inside its shard
        self.a_cnt, self.l_cnt = (np.concatenate([np.diff(o[j]) for o in offs]) for j in (0, 1))       # real agents / chunks per scene
        sizes = [len(o[0]) - 1 for o in offs]
        self.shard_of, self.local = np.repeat(np.arange(len(sds)), sizes), np.concatenate([np.arange(n) for n in sizes])
        self.pos = {s: i for i, s in enumerate(self.ids)}

    def __len__(self): return len(self.ids)
    def rows(self, ids): return np.array([self.pos[s] for s in ids])        # scenario ids -> row numbers (KeyError if missing)

    def get_batch(self, idx, cap_a=48, cap_l=224):
        idx = np.asarray(idx); na, nl = np.minimum(self.a_cnt[idx], cap_a), np.minimum(self.l_cnt[idx], cap_l)
        B, A, L = len(idx), na.max(), nl.max()                                # pad to THIS batch's maximum only
        ag, am, at = np.zeros((B, A, 50, 7), np.float32), np.zeros((B, A, 50), bool), np.zeros((B, A), np.int64)
        ln, lm = np.zeros((B, L, 8, 5), np.float32), np.zeros((B, L, 8), bool)
        v49, fut = [], []
        for r, i in enumerate(idx):
            sh, a0, l0, n, m = self.sh[self.shard_of[i]], self.a0[i], self.l0[i], na[r], nl[r]
            ag[r, :n], am[r, :n], at[r, :n] = sh["agents"][a0:a0 + n], sh["agent_m"][a0:a0 + n], sh["agent_t"][a0:a0 + n]
            ln[r, :m], lm[r, :m] = sh["lanes"][l0:l0 + m], sh["lane_m"][l0:l0 + m]
            v49.append(sh["v49"][self.local[i]]); fut.append(sh["fut"][self.local[i]])
        t = torch.from_numpy
        return {"agents": t(ag), "agent_m": t(am), "agent_t": t(at), "lanes": t(ln), "lane_m": t(lm),
                "agent_tok": t(am.any(-1)), "lane_tok": t(lm.any(-1)), "v49": t(np.stack(v49)), "fut": t(np.stack(fut))}

class BucketSampler:
    def __init__(self, st, rows, bs=32, pool=50, cap_a=48, cap_l=224, shuffle=True, seed=0):
        self.rows, self.bs, self.pool, self.shuffle, self.seed, self.ep = np.asarray(rows), bs, pool, shuffle, seed, 0
        self.size = np.minimum(st.a_cnt, cap_a) + np.minimum(st.l_cnt, cap_l)     # cost proxy: capped agents + chunks
    def __len__(self): return -(-len(self.rows) // self.bs)
    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.ep); self.ep += 1            # new order every epoch, reproducible
        if not self.shuffle:                                                      # val/test: fixed order, so errors line up with ids
            for i in range(0, len(self.rows), self.bs): yield self.rows[i:i + self.bs]
            return
        r, batches = rng.permutation(self.rows), []
        for j in range(0, len(r), self.pool * self.bs):
            p = r[j:j + self.pool * self.bs]; p = p[np.argsort(self.size[p], kind="stable")]    # sort inside the pool only
            batches += [p[i:i + self.bs] for i in range(0, len(p), self.bs)]
        for o in rng.permutation(len(batches)): yield batches[o]                  # shuffle the batches themselves

class Batches(torch.utils.data.Dataset):
    def __init__(self, st, cap_a=48, cap_l=224): self.st, self.ca, self.cl = st, cap_a, cap_l
    def __len__(self): return len(self.st)
    def __getitem__(self, idx): return self.st.get_batch(idx, self.ca, self.cl)   # idx is a whole list of rows, not one row

if __name__ == '__main__':pass