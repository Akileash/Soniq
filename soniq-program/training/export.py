"""python3 training/export.py ckpt.pt soniq/rl/policy.npz : keep only what picks the next stop."""
import sys, numpy as np, torch
sd = torch.load(sys.argv[1]); np.savez(sys.argv[2], **{k: v.numpy() for k, v in sd.items() if not k.startswith("v")})
