#!/usr/bin/env python
"""Give p-salt's flow predictor an absolute (2D sin-cos) position embedding.

Why: with RoPE encoders (V-JEPA) the patch tokens carry NO absolute position.
The decoder pos-embed fix (_init_pair_sincos_) only covers the motion blocks,
whose per-token outputs the DPT head never reads: with the default hooks
(e.g. [11, 19, 27, 35] for ViT-S/12) the head sees img1's last encoder layer
plus the *predictor* outputs, and img2 reaches the predictor only through the
10 global motion tokens. The predictor tokens (lower_x1) are therefore
position-blind, and `--no_pred_pos_embed` is store_true with default=True, so
pred_pos_embed could never be switched on from the CLI. Result: flow stays at
the zero-flow baseline (EPE ~24.1 on Sintel subval).

What it changes in p-salt (each file is backed up to <file>.bak_predpos first):

  app/eval/flow/train_midway.py
    * new flag --pred_pos_embed (sets no_pred_pos_embed=False). Without it the
      behaviour is unchanged.

  app/eval/flow/croco/models/latent_motion.py
    * pred_pos_embed, when enabled, is initialised with a 2D sin-cos grid
      instead of zeros (a zero table barely moves at lr 2e-5).

Usage (on the cluster):
    python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_pred_pos.py
    python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_pred_pos.py --check

Every edit is an exact-match replacement; if any anchor is missing or not
unique, nothing is written and the script exits non-zero.
"""
import argparse
import shutil
import sys
from pathlib import Path

PSALT = Path("/scratch/sd6701/salt/p-salt")
MARKER = "_init_sincos_pred_"


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"[patch] anchor for '{what}' found {n} times (need exactly 1) - nothing written")
    return text.replace(old, new)


HELPER = '''

def _init_sincos_pred_(param, num_pos, dim):
    """Init a [1, num_pos, dim] predictor pos-embed with a 2D sin-cos grid."""
    import math
    g = math.isqrt(num_pos)
    if g * g != num_pos or dim % 4 != 0:
        print(f"[latent_motion] pred sincos init skipped (num_pos={num_pos}, dim={dim})")
        return
    d = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(d, dtype=torch.float32) / d))
    ys, xs = torch.meshgrid(torch.arange(g, dtype=torch.float32),
                            torch.arange(g, dtype=torch.float32), indexing="ij")
    oy, ox = ys.reshape(-1, 1) * omega, xs.reshape(-1, 1) * omega
    pe = torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], dim=1)
    with torch.no_grad():
        param.copy_(pe.unsqueeze(0))
    print(f"[latent_motion] predictor pos_embed: 2D sin-cos init ({g}x{g}, dim={dim})")
'''


def patch_latent(s):
    s = replace_once(
        s,
        "\n\nclass GatingProj(nn.Module):",
        HELPER + "\n\nclass GatingProj(nn.Module):",
        "class GatingProj",
    )
    s = replace_once(
        s,
        "                self.pred_pos_embed = nn.Parameter(\n"
        "                    torch.zeros(1, num_pos, embed_dim))\n",
        "                self.pred_pos_embed = nn.Parameter(\n"
        "                    torch.zeros(1, num_pos, embed_dim))\n"
        "                _init_sincos_pred_(self.pred_pos_embed, num_pos, embed_dim)\n",
        "pred_pos_embed creation",
    )
    return s


def patch_train(s):
    return replace_once(
        s,
        "            help='Disable positional embedding in the predictor branch')\n",
        "            help='Disable positional embedding in the predictor branch')\n"
        "    add_arg('--pred_pos_embed', dest='no_pred_pos_embed', action='store_false',\n"
        "            help='Enable a (sin-cos init) predictor pos-embed; needed for RoPE encoders')\n",
        "--no_pred_pos_embed help line",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report whether p-salt is patched")
    ap.add_argument("--root", default=str(PSALT), help="p-salt repo root")
    args = ap.parse_args()
    root = Path(args.root)
    LATENT = root / "app/eval/flow/croco/models/latent_motion.py"
    TRAIN = root / "app/eval/flow/train_midway.py"

    for f in (LATENT, TRAIN):
        if not f.is_file():
            sys.exit(f"[patch] missing {f}")

    l, t = LATENT.read_text(), TRAIN.read_text()
    done_l, done_t = MARKER in l, "'--pred_pos_embed'" in t
    if args.check:
        print(f"{LATENT}: {'patched' if done_l else 'NOT patched'}")
        print(f"{TRAIN}: {'patched' if done_t else 'NOT patched'}")
        sys.exit(0 if done_l and done_t else 1)
    if done_l and done_t:
        print("[patch] already patched - nothing to do")
        return
    if done_l != done_t:
        sys.exit("[patch] only one of the two files is patched - restore the .bak_predpos files and rerun")

    new_l, new_t = patch_latent(l), patch_train(t)
    for f, new in ((LATENT, new_l), (TRAIN, new_t)):
        shutil.copy(f, str(f) + ".bak_predpos")
        f.write_text(new)
        print(f"[patch] patched {f} (backup: {f}.bak_predpos)")


if __name__ == "__main__":
    main()
