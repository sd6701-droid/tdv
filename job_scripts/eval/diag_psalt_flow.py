#!/usr/bin/env python
"""Diagnose why p-salt's V-JEPA flow model sits at the zero-flow baseline.

Builds the model exactly like flow_salt_finetune.slurm, takes ONE fixed Sintel
batch, prints feature/target stats, then tries to OVERFIT that batch.

  * Does the output depend on img2 at all?   (swap test, before/after)
  * Do weights move / does AMP skip steps?   (grad norms per module, scaler)
  * Can it memorise one batch?                (EPE vs zero-flow EPE)

Run on a GPU node (1 GPU, ~5 min):
  srun --gres=gpu:1 --constraint=l40s --cpus-per-task=8 --mem=64G --time=0:30:00 \
       --account=torch_pr_230_tandon_priority --pty bash
  conda activate salt
  P=/scratch/sd6701/salt/p-salt/results/flow_ckpts/8c89d8e2_last/checkpoint.pth
  python /scratch/sd6701/tdv/job_scripts/eval/diag_psalt_flow.py --pretrained $P --amp 1
  python /scratch/sd6701/tdv/job_scripts/eval/diag_psalt_flow.py --pretrained $P --amp 0
"""
import argparse
import sys

REPO = "/scratch/sd6701/salt/p-salt"
sys.path.insert(0, REPO)
sys.path.insert(0, f"{REPO}/app/eval/flow")

import torch  # noqa: E402

from vjepa_flow_wrapper import build_vjepa_flow_model_from_checkpoint  # noqa: E402
import croco.stereoflow.datasets_flow as dsf  # noqa: E402
from croco.stereoflow.criterion import LaplacianLossBounded  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pretrained", required=True)
ap.add_argument("--encoder_key", default="encoder")
ap.add_argument("--sintel", default="/scratch/sd6701/datasets/MPI-Sintel/")
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--finetune_encoder", type=int, default=1)
ap.add_argument("--pred_pos_embed", type=int, default=1)
ap.add_argument("--fresh", type=int, default=0,
                help="1 = draw a NEW random batch every step instead of overfitting one batch. "
                     "One fixed batch can be memorised from img1 alone, so only --fresh 1 shows "
                     "whether the model actually uses img2 (EPE must drop below zero-flow EPE).")
ap.add_argument("--synth", type=int, default=0,
                help="N>0 = positive control: img2 is img1 shifted by a random (dx,dy) in [-N,N] px "
                     "(wrap-around), gt flow is that constant shift. Solvable ONLY by comparing the two "
                     "images, and far easier than real flow. If EPE stays at zero-flow here, the "
                     "decoder/head cannot read img1-vs-img2 displacement at all.")
ap.add_argument("--hooks_idx", type=int, nargs="+", default=None,
                help="DPT hooks; default = TDV layout (depth+3, +7, +19, +23). "
                     "Pass e.g. 11 19 27 35 to reproduce p-salt's old auto hooks.")
args = ap.parse_args()
torch.manual_seed(0)
dev = "cuda"

if args.hooks_idx is None:
    from app.eval.adapters.vjepa_backbone import _extract_encoder_state, _infer_arch
    _d = _infer_arch(_extract_encoder_state(
        torch.load(args.pretrained, map_location="cpu", weights_only=False), args.encoder_key))["depth"]
    args.hooks_idx = [_d + 3, _d + 7, _d + 19, _d + 23]
print("hooks_idx:", args.hooks_idx)

kw = dict(num_channels=3, hooks_idx=args.hooks_idx, feature_levels=[2, 5, 8, 11], motion_dim=192, motion_depth=4,
          motion_tokens=10, predictor_depth=4, motion_agg_type="add",
          feature_block_type="cross", decoder_feature_mode="motion2-forward",
          gating_type="pred-vector", gating_bias=4.0,
          use_pred_pos_embed=bool(args.pred_pos_embed), num_patches=196,
          img_size=224, encoder_key=args.encoder_key, device=dev)
try:
    model, info = build_vjepa_flow_model_from_checkpoint(
        args.pretrained, finetune_encoder=bool(args.finetune_encoder), **kw)
except TypeError:  # unpatched builder
    model, info = build_vjepa_flow_model_from_checkpoint(args.pretrained, **kw)
model.train()
print("info:", info)

dsf.set_dataset_dirs([f"MPISintel={args.sintel}"])
ds = dsf.get_train_dataset_flow("MPISintel('subtrain_cleanpass')", crop_size=(224, 224))
batch = [ds[i * 37] for i in range(args.bs)]
im1 = torch.stack([b[0] for b in batch]).to(dev)
im2 = torch.stack([b[1] for b in batch]).to(dev)
gt = torch.stack([b[2] for b in batch]).to(dev)
valid = torch.isfinite(gt).all(1)
gtz = torch.nan_to_num(gt)


def epe(pred):
    e = (pred - gtz).norm(dim=1)
    return e[valid].mean().item()


print(f"\n== target: |gt| mean {gtz.norm(dim=1)[valid].mean():.2f}  max {gtz.norm(dim=1)[valid].max():.1f}"
      f"  valid {valid.float().mean():.3f}  zero-flow EPE {epe(torch.zeros_like(gtz)):.2f}")
print(f"== images: im1 mean {im1.mean():.3f} std {im1.std():.3f}  |im1-im2| {(im1 - im2).abs().mean():.3f}")

with torch.no_grad():
    f1 = model.backbone._encode_all_layers(im1)
    f2 = model.backbone._encode_all_layers(im2)
print("\n== encoder layer stats  (img1)                          img1 vs img2")
for i, (a, b) in enumerate(zip(f1, f2)):
    a, b = a.float(), b.float()
    rel = ((a - b).norm() / a.norm()).item()
    cos_tok = torch.nn.functional.cosine_similarity(a[:, :1], a[:, 1:], dim=-1).mean().item()
    print(f"  L{i:2d} shape {tuple(a.shape)} |x| {a.norm(dim=-1).mean():9.2f}  max {a.abs().max():9.1f}"
          f"  tok-tok cos {cos_tok:+.3f}   rel diff {rel:.3f}")


def fwd(a, b):
    with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
        out = model(a, b)
    return out.float()


def swap_test(tag):
    with torch.no_grad():
        p = fwd(im1, im2)[:, :2]
        q = fwd(im1, im1)[:, :2]   # same image twice -> should be ~zero flow
        r = fwd(im1, im2.flip(0))[:, :2]
    print(f"[{tag}] pred |flow| {p.norm(dim=1).mean():.3f}  spatial std {p.std(dim=(2, 3)).mean():.3f}"
          f"  | d(img2->img1) {(p - q).abs().mean():.4f}  d(img2 shuffled) {(p - r).abs().mean():.4f}")


swap_test("init")

groups = {
    "encoder": list(model.backbone.frame_encoder.parameters()),
    "decoder": list(model.backbone.decoder.parameters()),
    "head": list(model.head.parameters()),
}
trainable = [p for p in model.parameters() if p.requires_grad]
print("\n== trainable params per group:",
      {k: sum(p.numel() for p in v if p.requires_grad) for k, v in groups.items()})
snap = {k: [p.detach().clone() for p in v] for k, v in groups.items()}

crit = LaplacianLossBounded().to(dev)
opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp))
skipped = 0
run_e, run_z = [], []
print(f"\n== {'fresh batch every step' if args.fresh else 'overfit 1 batch'}: amp={args.amp} lr={args.lr}"
      f"  (EPE / zero-flow are means over the steps since the last print)")
for step in range(1, args.steps + 1):
    if args.fresh:
        idx = torch.randint(len(ds), (args.bs,)).tolist()
        batch = [ds[i] for i in idx]
        im1 = torch.stack([b[0] for b in batch]).to(dev)
        im2 = torch.stack([b[1] for b in batch]).to(dev)
        gt = torch.stack([b[2] for b in batch]).to(dev)
        valid = torch.isfinite(gt).all(1)
        gtz = torch.nan_to_num(gt)
    if args.synth:
        sh = torch.randint(-args.synth, args.synth + 1, (im1.shape[0], 2))  # (dx, dy) per sample
        im2 = torch.stack([torch.roll(im1[k], (int(sh[k, 1]), int(sh[k, 0])), dims=(1, 2))
                           for k in range(im1.shape[0])])
        gt = sh.to(dev).float()[:, :, None, None].expand(-1, -1, *im1.shape[-2:]).contiguous()
        valid = torch.ones_like(gt[:, 0], dtype=torch.bool)
        gtz = gt
    with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
        out = model(im1, im2)
        pred, conf = out[:, :2], out[:, 2:3]
        loss = crit(pred, gt, conf)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = {k: torch.sqrt(sum((p.grad.float() ** 2).sum() for p in v if p.grad is not None) + 0).item()
          if any(p.grad is not None for p in v) else 0.0 for k, v in groups.items()}
    s0 = scaler.get_scale() if args.amp else 1.0
    scaler.step(opt)
    scaler.update()
    if args.amp and scaler.get_scale() < s0:
        skipped += 1
    run_e.append(epe(pred.detach().float())); run_z.append(epe(torch.zeros_like(gtz)))
    if step == 1 or step % 25 == 0:
        print(f"  step {step:4d} loss {loss.item():8.3f}  EPE {sum(run_e) / len(run_e):6.2f}"
              f" (zero-flow {sum(run_z) / len(run_z):6.2f})"
              f"  grad enc {gn['encoder']:.2e} dec {gn['decoder']:.2e} head {gn['head']:.2e}"
              f"  scale {s0:.0f} skipped {skipped}  conf {conf.float().mean():+.2f}")
        run_e, run_z = [], []

print("\n== relative weight change per group:")
for k, v in groups.items():
    num = sum((p.detach() - s).norm() ** 2 for p, s in zip(v, snap[k])) ** 0.5
    den = sum(s.norm() ** 2 for s in snap[k]) ** 0.5
    print(f"  {k:8s} {(num / (den + 1e-12)).item():.2e}")
swap_test("after")
print("\nReading: EPE should fall far below zero-flow EPE on one batch. If it does not,")
print("check 'skipped' (AMP), grads (dead path), and d(img2->img1) ~ 0 (output ignores img2).")
