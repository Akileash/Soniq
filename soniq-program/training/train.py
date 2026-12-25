"""Train the planner. Warm-up: copy a teacher that knows where the sound is (the policy itself never gets that).
Then PPO: reward for stopping beside the sound with a clear view, minus time spent driving and listening.
  python3 training/train.py --out DIR --minutes 25 [--seed 0] [--init FILE]"""
import argparse, os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_env import FastEnv, build_pool
from net import Net

a = argparse.ArgumentParser()
a.add_argument("--out", required=True); a.add_argument("--minutes", type=float, default=25); a.add_argument("--seed", type=int, default=0)
a.add_argument("--init"); a.add_argument("--envs", type=int, default=256); a.add_argument("--T", type=int, default=40); a.add_argument("--warm", type=int, default=60)
a.add_argument("--lr", type=float, default=6e-4); a.add_argument("--sec_cost", type=float, default=0.008); a.add_argument("--ent", type=float, default=0.01); a.add_argument("--pool", default="training/homes.npz", help="where the training homes are kept after the first start")
a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
env = FastEnv(a.envs, build_pool(range(4000), a.pool), sec_cost=a.sec_cost); o = env.reset()
net = Net()
if a.init:
    sd, now = torch.load(a.init), net.state_dict()
    for k, v in sd.items():  # an older checkpoint with fewer inputs: new ones start at zero
        if v.shape != now[k].shape:
            w = torch.zeros_like(now[k]); extra = now[k].shape[1] - v.shape[1]
            if k == "v1.weight":  # inputs: glob, priv, summary
                g = v.shape[1] - 6 - 64; w[:, :g] = v[:, :g]; w[:, g + extra:] = v[:, g:]
            else:
                w[:, : v.shape[1]] = v
            v = w
        now[k] = v
    net.load_state_dict(now)
opt = torch.optim.Adam(net.parameters(), lr=1.5e-3)
KEYS = ("pair", "cand", "glob", "mask", "priv")
t0 = time.time(); steps = 0; log = open(os.path.join(a.out, "log.jsonl"), "a")


def snap(): return {k: torch.from_numpy(getattr(o, k).copy()) for k in KEYS}


def roll(T, mix=0.0):
    global steps
    B = {k: [] for k in KEYS + ("act", "logp", "val", "rew", "done", "teach")}; eps = []
    for _ in range(T):
        x = snap()
        with torch.no_grad(): lg, v = net(**x)
        d = torch.distributions.Categorical(logits=lg); act = d.sample()
        teach = torch.from_numpy(o.teach.copy())
        if mix: act = torch.where(torch.rand(a.envs) < mix, teach, act)
        for k in KEYS: B[k].append(x[k])
        B["act"].append(act); B["logp"].append(d.log_prob(act)); B["val"].append(v); B["teach"].append(teach)
        _, r, dn, inf = env.step(act.numpy())
        B["rew"].append(torch.from_numpy(r.copy()).float()); B["done"].append(torch.from_numpy(dn.copy())); eps += inf[dn].tolist()
    steps += T * a.envs
    with torch.no_grad(): last = net(**snap())[1]
    return {k: torch.stack(v) for k, v in B.items()}, last, np.array(eps)


def say(tag, it, eps, **kw):
    ok = eps[:, 0] > 0
    row = dict(tag=tag, it=it, min=round((time.time() - t0) / 60, 1), steps=steps, eps=len(eps), found=round(eps[:, 0].mean(), 3), aimed=round(eps[:, 1].mean(), 3),
               stops=round(eps[ok, 2].mean(), 2), metres=round(eps[ok, 3].mean(), 2), gave_up=round(eps[:, 5].mean(), 3), **{k: round(float(v), 4) for k, v in kw.items()})
    print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()


if not a.init:
    for it in range(a.warm):
        B, _, eps = roll(16, mix=max(0.0, 0.8 - it / 30))
        f = {k: B[k].flatten(0, 1) for k in KEYS}; y = B["teach"].flatten(); n = len(y)
        for idx in torch.randperm(n).split(1024):
            lg, _ = net(**{k: f[k][idx] for k in KEYS})
            loss = torch.nn.functional.cross_entropy(lg, y[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if it % 10 == 9: say("warm", it, eps, loss=loss.item())
    torch.save(net.state_dict(), os.path.join(a.out, "warm.pt"))
best, it, recent = -9, 0, []
G, LAM = 0.99, 0.95
while time.time() - t0 < a.minutes * 60:
    left = 1 - (time.time() - t0) / (a.minutes * 60)
    for g in opt.param_groups: g["lr"] = a.lr * max(0.1, left)
    ent_c = 0.001 + a.ent * left
    B, last, eps = roll(a.T)
    adv = torch.zeros_like(B["rew"]); acc = torch.zeros(a.envs); nxt = last
    for t in reversed(range(a.T)):
        nd = (~B["done"][t]).float()
        delta = B["rew"][t] + G * nxt * nd - B["val"][t]; acc = delta + G * LAM * nd * acc; adv[t] = acc; nxt = B["val"][t]
    ret = (adv + B["val"]).flatten(); adv = adv.flatten(); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    f = {k: B[k].flatten(0, 1) for k in KEYS}; act, lp = B["act"].flatten(), B["logp"].flatten()
    kls = []
    for ep in range(3 if it > 4 or a.init else 2):
        for idx in torch.randperm(len(act)).split(1024):
            lg, v = net(**{k: f[k][idx] for k in KEYS}); d = torch.distributions.Categorical(logits=lg)
            r = (d.log_prob(act[idx]) - lp[idx]).exp(); A = adv[idx]
            pi = -torch.min(r * A, r.clamp(0.8, 1.2) * A).mean(); vl = (v - ret[idx]).pow(2).mean()
            loss = (0.0 if (it < 5 and not a.init) else 1.0) * (pi - ent_c * d.entropy().mean()) + 0.5 * vl  # first fit the value estimate
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            kls.append(((r - 1) - r.log()).mean().item())
        if np.mean(kls) > 0.03: break
    recent = (recent + [B["rew"].sum().item() / max(1, len(eps))])[-10:]
    if it % 10 == 0:
        say("ppo", it, eps, ret=np.mean(recent), vl=vl.item(), ent=d.entropy().mean().item(), kl=np.mean(kls))
        torch.save(net.state_dict(), os.path.join(a.out, "last.pt"))
    it += 1
torch.save(net.state_dict(), os.path.join(a.out, "last.pt")); print("done")
