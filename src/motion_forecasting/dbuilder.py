import os, json, shutil, time, hashlib, inspect
import numpy as np
from pathlib import Path

from motion_forecasting.make_tokens import make_tokens, agent_tokens, lane_chunks

SCHEMA = 1
AGENT_COLS = ["x", "y", "vx", "vy", "dx", "dy", "h"]              # names of the 7 agent feature columns
RAG_A, RAG_L, PER = ("agents", "agent_m", "agent_t"), ("lanes", "lane_m"), ("v49", "fut")
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
fingerprint = lambda *fns: sha("".join(inspect.getsource(f) for f in fns))

class DataBuilder:
    def __init__(self, files, fn, hid, outdir, shard_size=2000, max_fail=0.05, **meta):
        self.files, self.fn, self.hid = list(files), fn, hid           # files: pass them sorted by scenario id
        self.out, self.size, self.max_fail, self.meta = Path(outdir), shard_size, max_fail, meta
        self.out.mkdir(parents=True, exist_ok=True)
        self.stub = {"schema": SCHEMA, "hash": hid, "shard_size": shard_size,
                     "files": sha("".join(f.stem for f in self.files))}
        mp = self.out / "manifest.json"
        if mp.exists():                                                # resuming: must be the same code and files
            old = json.loads(mp.read_text())
            assert all(old[k] == v for k, v in self.stub.items()), "built with other code/files: use a new outdir"
        else: mp.write_text(json.dumps({**self.stub, "complete": False}))

    def build(self):
        sds = []
        for s in range(0, len(self.files), self.size):
            sd = self.out / f"shard_{s // self.size:04d}"; sds.append(sd)
            if (sd / "DONE").exists(): continue                        # finished earlier: skip
            shutil.rmtree(sd, ignore_errors=True); sd.mkdir()          # unfinished: start clean
            t0 = time.time(); data, bad = self._make_shard(self.files[s:s + self.size])
            for k, v in data.items(): np.save(sd / f"{k}.npy", v)
            (sd / "failed.txt").write_text("\n".join(bad))
            (sd / "DONE").touch()                                      # written last: only now is the shard complete
            print(f"{sd.name}: {len(data['ids'])} ok, {len(bad)} failed, {time.time() - t0:.0f}s", flush=True)
        ids = [np.load(sd / "ids.npy") for sd in sds]
        man = {**self.stub, "complete": True, "n": int(sum(len(i) for i in ids)), "shards": [len(i) for i in ids],
               "failed": sum(len((sd / "failed.txt").read_text().splitlines()) for sd in sds),
               "ids_hash": sha("".join(np.concatenate(ids))), "agent_cols": AGENT_COLS, **self.meta}
        (self.out / "manifest.json").write_text(json.dumps(man, indent=1))

    def _make_shard(self, files):
        cols, ids, a_cnt, l_cnt, bad = {k: [] for k in RAG_A + RAG_L + PER}, [], [], [], []
        for f in files:
            try:
                with np.load(f) as z: zd = {k: z[k] for k in z.files}
                d = self.fn(zd); self._check(d)
            except Exception as e: bad.append(f"{f.stem}\t{type(e).__name__}: {e}"); continue
            d["agent_t"] = d["agent_t"].astype(np.int8)
            for k in cols: cols[k].append(d[k])
            ids.append(f.stem); a_cnt.append(len(d["agents"])); l_cnt.append(len(d["lanes"]))
        assert len(bad) <= self.max_fail * len(files), f"{len(bad)}/{len(files)} failed, e.g. {bad[:3]}"
        out = {k: (np.stack if k in PER else np.concatenate)(v) for k, v in cols.items()}
        out |= {"agent_off": np.concatenate([[0], np.cumsum(a_cnt)]), "lane_off": np.concatenate([[0], np.cumsum(l_cnt)]),
                "ids": np.array(ids)}
        return out, bad

    def _check(self, d):
        a = d["agents"]
        assert d["agent_m"][0, -1], "focal missing at t=49"
        assert np.abs(a[0, -1, :2]).max() < 1e-5, "focal not at origin"
        # h = a[0, -1, 6]; assert abs(np.arctan2(np.sin(h), np.cos(h))) < 1e-3, f"focal heading {h:.3f} not ~0"

if __name__ == '__main__':
    dirs = ["C:/data/av2/processed_train", "C:/data/av2/processed_train_b"]  
    files = sorted({p.stem: p for d in dirs for p in Path(d).glob("*.npz")}.values(), key=lambda p: p.stem)
    print(len(files), "unique scenarios")
    hid = fingerprint(agent_tokens, lane_chunks, make_tokens)
    DataBuilder(files, make_tokens, hid, "C:/data/av2/packed/v2", max_agents=48, max_chunks=224, chunk=8).build()