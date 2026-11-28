"""Dump colourised ADE20K predictions of ONE trained mmseg model for a fixed
list of validation images, so several models can be tiled into a qualitative
figure (Image | Ground Truth | model A | model B | ...) by
app/eval/figures/make_qual_figure.py.

Works for every backbone registered in this fork (VJEPABackbone for SALT /
V-JEPA, TDVBackbone for TDV / DINO / iBOT): the model is rebuilt from the
config mmengine dumped into the training work dir, then the trained weights
(neck + heads, and the frozen backbone) are loaded from the iter checkpoint.

Run ONCE PER MODEL with the SAME --images (or the same --num/--stride) so the
rows line up:

  PYTHONPATH=$MMSEG_DIR:$REPO python tools/dump_seg_preds.py \
      --work-dir results/seg_eval/student_ssv2_framelocal_xyz \
      --ade-root /scratch/.../ADEChallengeData2016 \
      --out figures/seg/salt_framelocal \
      --images ADE_val_00000001 ADE_val_00000123 ADE_val_00001500

Outputs, per image <name>:
  <name>_img.png    resized RGB input       (identical across models)
  <name>_gt.png     colourised ground truth (identical across models)
  <name>_pred.png   colourised prediction
  <name>_label.png  raw predicted class ids (uint8, 0..149)
  scores.json       per-image mIoU / pixel acc -- use it to pick examples
                    where the models actually differ.
"""

import argparse
import glob
import json
import os
import os.path as osp

import numpy as np
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work-dir', required=True,
                   help='mmseg training work dir (holds the dumped config + iter_*.pth)')
    p.add_argument('--config', default=None,
                   help='config to rebuild the model from (default: the .py in --work-dir)')
    p.add_argument('--checkpoint', default=None,
                   help='trained seg checkpoint (default: last_checkpoint / newest iter_*.pth)')
    p.add_argument('--ade-root', required=True, help='ADEChallengeData2016 root')
    p.add_argument('--out', required=True, help='output directory for this model')
    p.add_argument('--images', nargs='*', default=None,
                   help='validation image stems, e.g. ADE_val_00000001')
    p.add_argument('--num', type=int, default=16,
                   help='if --images is not given: take this many val images ...')
    p.add_argument('--stride', type=int, default=125,
                   help='... every --stride-th one (deterministic, same for all models)')
    p.add_argument('--short-side', type=int, default=512,
                   help='resize saved panels to this short side (display only)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cfg-options', nargs='*', default=[],
                   help='key=value overrides, e.g. model.backbone.checkpoint_path=/new/path.pth '
                        '(needed if the encoder ckpt moved since training)')
    return p.parse_args()


def find_config(work_dir):
    cfgs = sorted(glob.glob(osp.join(work_dir, '*.py')))
    if len(cfgs) != 1:
        raise FileNotFoundError(
            f'expected exactly one dumped config in {work_dir}, found {cfgs}; pass --config')
    return cfgs[0]


def find_checkpoint(work_dir):
    last = osp.join(work_dir, 'last_checkpoint')
    if osp.isfile(last):
        with open(last) as f:
            path = f.read().strip()
        if osp.isfile(path):
            return path
        # work dir may have been moved since training: resolve by basename
        cand = osp.join(work_dir, osp.basename(path))
        if osp.isfile(cand):
            return cand
    iters = glob.glob(osp.join(work_dir, 'iter_*.pth'))
    if not iters:
        raise FileNotFoundError(f'no iter_*.pth in {work_dir}; pass --checkpoint')
    return max(iters, key=lambda p: int(osp.basename(p)[5:-4]))


def parse_cfg_options(opts):
    out = {}
    for kv in opts:
        k, v = kv.split('=', 1)
        if v.lower() in ('true', 'false'):
            v = v.lower() == 'true'
        out[k] = v
    return out


def colourise(label, palette, ignore_index=255):
    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    valid = label != ignore_index
    rgb[valid] = palette[label[valid]]
    return rgb  # ignored pixels stay black


def resize_short(img, short, resample):
    w, h = img.size
    s = short / min(w, h)
    return img.resize((round(w * s), round(h * s)), resample)


def main():
    args = parse_args()

    from mmengine.config import Config
    from mmseg.apis import init_model, inference_model
    from mmseg.datasets import ADE20KDataset
    from mmseg.utils import register_all_modules

    register_all_modules()

    cfg = Config.fromfile(args.config or find_config(args.work_dir))
    if args.cfg_options:
        cfg.merge_from_dict(parse_cfg_options(args.cfg_options))
    # inference only: drop the W&B backend so no run gets created
    if 'visualizer' in cfg:
        cfg.visualizer.vis_backends = [dict(type='LocalVisBackend')]
    ckpt = args.checkpoint or find_checkpoint(args.work_dir)
    print(f'config     : {cfg.filename}\ncheckpoint : {ckpt}')
    model = init_model(cfg, ckpt, device=args.device)

    palette = np.array(ADE20KDataset.METAINFO['palette'], dtype=np.uint8)
    num_classes = len(palette)

    img_dir = osp.join(args.ade_root, 'images', 'validation')
    ann_dir = osp.join(args.ade_root, 'annotations', 'validation')
    if args.images:
        stems = list(args.images)
    else:
        all_stems = sorted(osp.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        stems = all_stems[::args.stride][:args.num]

    os.makedirs(args.out, exist_ok=True)
    scores = {}
    for stem in stems:
        img_path = osp.join(img_dir, stem + '.jpg')
        result = inference_model(model, img_path)
        pred = result.pred_sem_seg.data[0].cpu().numpy().astype(np.uint8)  # (H, W), 0..149

        # ADE20K + reduce_zero_label: 0 = "other" -> ignore, k -> k-1
        gt = np.array(Image.open(osp.join(ann_dir, stem + '.png'))).astype(np.int64)
        gt = np.where(gt == 0, 255, gt - 1).astype(np.uint8)
        assert pred.shape == gt.shape, (stem, pred.shape, gt.shape)

        valid = gt != 255
        ious = []
        for c in np.unique(np.concatenate([gt[valid], pred[valid]])):
            inter = np.sum((gt == c) & (pred == c) & valid)
            union = np.sum(((gt == c) | (pred == c)) & valid)
            if union > 0 and c < num_classes:
                ious.append(inter / union)
        scores[stem] = {
            'miou': float(np.mean(ious)) if ious else float('nan'),
            'acc': float(np.mean(pred[valid] == gt[valid])) if valid.any() else float('nan'),
        }

        img = Image.open(img_path).convert('RGB')
        panels = {
            'img': img,
            'gt': Image.fromarray(colourise(gt, palette)),
            'pred': Image.fromarray(colourise(pred, palette)),
        }
        for k, im in panels.items():
            rs = Image.BILINEAR if k == 'img' else Image.NEAREST
            resize_short(im, args.short_side, rs).save(osp.join(args.out, f'{stem}_{k}.png'))
        Image.fromarray(pred).save(osp.join(args.out, f'{stem}_label.png'))
        print(f'{stem}: mIoU={scores[stem]["miou"]:.3f} acc={scores[stem]["acc"]:.3f}')

    with open(osp.join(args.out, 'scores.json'), 'w') as f:
        json.dump({'checkpoint': ckpt, 'images': scores}, f, indent=2)
    print(f'wrote {len(stems)} images to {args.out}')


if __name__ == '__main__':
    main()
