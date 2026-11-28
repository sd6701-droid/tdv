"""Dump colourised MPI-Sintel flow predictions of ONE trained flow model
(output of train_midway.py) for a fixed set of validation pairs, so several
models can be tiled into a qualitative figure by
app/eval/figures/make_qual_figure.py.

The SAME file works in both repos -- copy it next to train_midway.py:
  * p-salt / Playground : app/eval/flow/  -> vjepa_flow_wrapper   (SALT, V-JEPA)
  * TDV                 : eval/flow/      -> midway_flow_wrapper  (TDV, DINO, iBOT)
It rebuilds the model from the `args` saved inside the train_midway checkpoint,
then loads the trained weights, and runs the same tiled inference as the
validation loop (so the pictures match the reported EPE).

Colour coding: Middlebury colour wheel (hue = direction, saturation =
magnitude), normalised per pair by the GROUND-TRUTH max flow, so a given colour
means the same motion in every column of a row.

  torchrun is NOT needed; run from the repo root:
  python app/eval/flow/dump_flow_preds.py \
      --flow-ckpt results/flow_eval/student_xyz/checkpoint-best.pth \
      --dataset_dirs MPISintel=/scratch/.../MPI-Sintel/ \
      --out figures/flow/salt_framelocal \
      --indices 0 20 40 60 80

Outputs, per pair index i (zero-padded):
  {i}_img.png   first frame        (identical across models)
  {i}_gt.png    colourised GT flow (identical across models)
  {i}_pred.png  colourised prediction
  {i}_pred.npy  raw prediction [H, W, 2]
  scores.json   per-pair EPE + pair names -- use it to pick examples.
"""

import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
from PIL import Image

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)                                  # *_flow_wrapper, croco
sys.path.append(osp.abspath(osp.join(HERE, '../../')))    # repo root / app parent (as train_midway)
sys.path.append(osp.abspath(osp.join(HERE, '../../..')))

from croco.stereoflow.criterion import *  # noqa: F401,F403  (eval(args.criterion))
from croco.stereoflow.engine import tiled_pred
from croco.stereoflow.datasets_stereo import unnormalize_imagenet
import croco.stereoflow.datasets_flow as ds_flow


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--flow-ckpt', required=True,
                   help='train_midway checkpoint (checkpoint-best.pth / checkpoint-last.pth)')
    p.add_argument('--out', required=True)
    p.add_argument('--dataset', default="MPISintel('subval_finalpass')",
                   help="test dataset string (one dataset), as in train_midway --val_dataset")
    p.add_argument('--dataset_dirs', nargs='*', default=None,
                   help="KEY=PATH root overrides (default: the ones saved in the checkpoint). "
                        "MPISintel needs a trailing slash.")
    p.add_argument('--indices', type=int, nargs='*', default=None,
                   help='dataset indices to dump (default: --num evenly spaced pairs)')
    p.add_argument('--num', type=int, default=8)
    p.add_argument('--pretrained', default=None,
                   help='override the encoder ckpt path saved in args (if it moved); only '
                        'used to rebuild the architecture -- weights come from --flow-ckpt')
    return p.parse_args()


def build_model(train_args, device):
    """Rebuild exactly what train_midway.main built, for whichever repo we are in."""
    criterion = eval(train_args.criterion).to(device)
    num_channels = 2 + int(criterion.with_conf)
    num_patches = (train_args.crop[0] // train_args.patch_size) * \
                  (train_args.crop[1] // train_args.patch_size)
    common = dict(
        num_channels=num_channels,
        feature_levels=train_args.feature_levels,
        motion_dim=train_args.motion_dim,
        motion_depth=train_args.motion_depth,
        motion_tokens=train_args.motion_tokens,
        predictor_depth=train_args.predictor_depth,
        motion_agg_type=train_args.motion_agg_type,
        feature_block_type=train_args.feature_block_type,
        decoder_feature_mode=train_args.decoder_feature_mode,
        gating_type=train_args.gating_type,
        gating_bias=train_args.gating_bias,
        use_pred_pos_embed=not train_args.no_pred_pos_embed,
        num_patches=num_patches,
        hooks_idx=train_args.hooks_idx,
        layer_dims=train_args.layer_dims,
        device=device.type,
    )
    if osp.isfile(osp.join(HERE, 'vjepa_flow_wrapper.py')):
        # p-salt / Playground: SALT + V-JEPA encoders
        from vjepa_flow_wrapper import build_vjepa_flow_model_from_checkpoint
        model, _ = build_vjepa_flow_model_from_checkpoint(
            train_args.pretrained,
            img_size=min(train_args.crop),
            encoder_key=getattr(train_args, 'encoder_key', 'encoder'),
            **common,
        )
    else:
        # TDV repo: TDV / DINO / iBOT encoders
        from model.model_utils import create_image_encoder
        from midway_flow_wrapper import build_midway_flow_model_from_checkpoint
        model, _ = build_midway_flow_model_from_checkpoint(
            train_args.pretrained,
            num_cls_tokens=train_args.num_cls_tokens,
            patch_size=train_args.patch_size,
            strict=False,
            pretrained_encoder=train_args.pretrained_encoder,
            create_image_encoder_fn=create_image_encoder,
            **common,
        )
    return model, criterion


def to_uint8_rgb(img_chw):
    return (unnormalize_imagenet(img_chw.cpu()).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.flow_ckpt, map_location='cpu', weights_only=False)
    train_args = ckpt['args']
    if args.pretrained:
        train_args.pretrained = args.pretrained
    print(f'flow ckpt : {args.flow_ckpt} (epoch {ckpt.get("epoch")})\nencoder   : {train_args.pretrained}')

    model, criterion = build_model(train_args, device)
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    # refinenet4.resConfUnit1 is deleted in the wrappers; anything else missing is a real error
    missing = [k for k in missing if 'refinenet4.resConfUnit1' not in k]
    if missing or unexpected:
        raise RuntimeError(f'state dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}')
    model.to(device).eval()

    ds_flow.set_dataset_dirs(args.dataset_dirs if args.dataset_dirs is not None
                             else getattr(train_args, 'dataset_dirs', []))
    datasets = ds_flow.get_test_datasets_flow(args.dataset)
    assert len(datasets) == 1, 'pass a single dataset to --dataset'
    dataset = datasets[0]
    indices = args.indices if args.indices else \
        np.linspace(0, len(dataset) - 1, args.num).round().astype(int).tolist()

    os.makedirs(args.out, exist_ok=True)
    scores = {}
    for i in indices:
        img1, img2, gt, pairname = dataset[i]
        img1, img2, gt = img1[None].to(device), img2[None].to(device), gt[None].to(device)
        pred, _, _ = tiled_pred(model, criterion, img1, img2, gt,
                                conf_mode=train_args.tile_conf_mode,
                                overlap=train_args.val_overlap,
                                crop=train_args.crop,
                                with_conf=criterion.with_conf)
        pred_np = pred[0].permute(1, 2, 0).float().cpu().numpy()   # [H, W, 2]
        gt_np = gt[0].permute(1, 2, 0).float().cpu().numpy()

        valid = np.isfinite(gt_np).all(axis=2)
        gt_for_norm = np.where(valid[..., None], gt_np, 0.0)
        maxflow = float(ds_flow.flowMaxNorm(gt_for_norm)) or None   # GT-normalised colours
        epe = np.linalg.norm(pred_np - gt_np, axis=2)[valid].mean()

        tag = f'{i:04d}'
        Image.fromarray(to_uint8_rgb(img1[0])).save(osp.join(args.out, f'{tag}_img.png'))
        Image.fromarray(ds_flow.flowToColor(gt_for_norm.copy(), maxflow=maxflow)).save(
            osp.join(args.out, f'{tag}_gt.png'))
        Image.fromarray(ds_flow.flowToColor(pred_np.copy(), maxflow=maxflow)).save(
            osp.join(args.out, f'{tag}_pred.png'))
        np.save(osp.join(args.out, f'{tag}_pred.npy'), pred_np.astype(np.float16))
        scores[tag] = {'pair': str(pairname), 'epe': float(epe)}
        print(f'{tag} {pairname}: EPE={epe:.3f}')

    with open(osp.join(args.out, 'scores.json'), 'w') as f:
        json.dump({'flow_ckpt': args.flow_ckpt, 'dataset': args.dataset, 'pairs': scores}, f, indent=2)
    print(f'wrote {len(indices)} pairs to {args.out}')


if __name__ == '__main__':
    main()
