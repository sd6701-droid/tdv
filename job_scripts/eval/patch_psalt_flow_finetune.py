#!/usr/bin/env python
"""Add an opt-in --finetune_encoder flag to p-salt's V-JEPA optical-flow eval.

p-salt's flow eval always freezes the V-JEPA encoder (frozen probe). TDV's
flow eval fine-tunes its encoder, so the two protocols are not comparable.
This patch lets p-salt fine-tune the encoder too, OFF by default, so existing
frozen runs behave exactly as before.

What it changes in p-salt (each file is backed up to <file>.bak first):

  app/eval/flow/vjepa_flow_wrapper.py
    * VJEPAPairBackbone gets `finetune_encoder` (default False). When True the
      encoder forward is no longer wrapped in torch.no_grad(), so gradients
      reach the encoder.
    * build_vjepa_flow_model_from_checkpoint(..., finetune_encoder=False):
      when True, re-enables requires_grad on every encoder parameter
      (create_video_encoder freezes them).

  app/eval/flow/train_midway.py
    * new CLI flag --finetune_encoder, passed to the builder.

Usage (on the cluster):
    python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_finetune.py
    python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_finetune.py --check

Every edit is an exact-match replacement; if any anchor is missing or not
unique, nothing is written and the script exits non-zero.
"""
import argparse
import shutil
import sys
from pathlib import Path

PSALT = Path("/scratch/sd6701/salt/p-salt")
MARKER = "finetune_encoder"


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"[patch] anchor for '{what}' found {n} times (need exactly 1) - nothing written")
    return text.replace(old, new)


def patch_wrapper(s):
    # 1. contextlib import (needed for the conditional no_grad)
    if "import contextlib" not in s:
        s = replace_once(s, "import torch\n", "import contextlib\nimport torch\n", "import torch")

    # 2. backbone flag, default False
    s = replace_once(
        s,
        "        self.tubelet_size = tubelet_size\n",
        "        self.tubelet_size = tubelet_size\n"
        "        # False -> frozen probe (encoder under no_grad); True -> fine-tune.\n"
        "        self.finetune_encoder = False\n",
        "VJEPAPairBackbone.__init__ tubelet_size",
    )

    # 3. only block gradients through the encoder when it is frozen
    s = replace_once(
        s,
        "            with torch.no_grad():\n"
        "                outs = self.frame_encoder(clip)  # list of [B, HW, D]\n",
        "            grad_ctx = contextlib.nullcontext() if self.finetune_encoder else torch.no_grad()\n"
        "            with grad_ctx:\n"
        "                outs = self.frame_encoder(clip)  # list of [B, HW, D]\n",
        "_encode_all_layers no_grad",
    )

    # 4. builder argument
    s = replace_once(
        s,
        '    # device\n    device: str = "cuda",\n):',
        '    # device\n    device: str = "cuda",\n'
        "    # True -> fine-tune the V-JEPA encoder with the decoder (TDV protocol);\n"
        "    # False (default) -> frozen-encoder probe.\n"
        "    finetune_encoder: bool = False,\n):",
        "builder signature",
    )

    # 5. unfreeze right before the parameter-count print
    s = replace_once(
        s,
        "    n_total = sum(p.numel() for p in model.parameters())\n",
        "    if finetune_encoder:\n"
        "        for p in model.backbone.frame_encoder.parameters():\n"
        "            p.requires_grad = True\n"
        "        model.backbone.finetune_encoder = True\n"
        '        print("[vjepa_flow] finetune_encoder=True: encoder is TRAINABLE")\n'
        "    else:\n"
        '        print("[vjepa_flow] finetune_encoder=False: encoder is FROZEN")\n'
        "    n_total = sum(p.numel() for p in model.parameters())\n",
        "n_total print",
    )
    return s


def patch_train(s):
    # 1. CLI flag: clone the call style of the --log_flow_stack_every line
    lines = s.splitlines(keepends=True)
    hits = [i for i, l in enumerate(lines) if "'--log_flow_stack_every'" in l]
    if len(hits) != 1:
        sys.exit(f"[patch] '--log_flow_stack_every' arg line found {len(hits)} times - nothing written")
    line = lines[hits[0]]
    if not line.rstrip().endswith(")"):
        sys.exit("[patch] '--log_flow_stack_every' arg spans several lines - add --finetune_encoder by hand")
    prefix = line[: line.index("'--log_flow_stack_every'")]
    lines.insert(
        hits[0] + 1,
        f"{prefix}'--finetune_encoder', action='store_true', default=False,\n"
        f"{' ' * len(prefix)}help='Fine-tune the V-JEPA encoder with the flow decoder (default: frozen)')\n",
    )
    s = "".join(lines)

    # 2. pass it to the builder (the num_patches kwarg inside the builder call)
    s = replace_once(
        s,
        "        num_patches=num_patches,\n",
        "        num_patches=num_patches,\n"
        "        finetune_encoder=args.finetune_encoder,\n",
        "builder call num_patches kwarg",
    )
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report whether p-salt is patched")
    ap.add_argument("--root", default=str(PSALT), help="p-salt repo root")
    args = ap.parse_args()
    root = Path(args.root)
    WRAPPER = root / "app/eval/flow/vjepa_flow_wrapper.py"
    TRAIN = root / "app/eval/flow/train_midway.py"

    for f in (WRAPPER, TRAIN):
        if not f.is_file():
            sys.exit(f"[patch] missing {f}")

    w, t = WRAPPER.read_text(), TRAIN.read_text()
    done_w, done_t = MARKER in w, MARKER in t
    if args.check:
        print(f"{WRAPPER}: {'patched' if done_w else 'NOT patched'}")
        print(f"{TRAIN}: {'patched' if done_t else 'NOT patched'}")
        sys.exit(0 if done_w and done_t else 1)
    if done_w and done_t:
        print("[patch] already patched - nothing to do")
        return
    if done_w != done_t:
        sys.exit("[patch] only one of the two files is patched - restore the .bak files and rerun")

    # Build both new texts first so a failure in either writes nothing.
    new_w, new_t = patch_wrapper(w), patch_train(t)
    for f, new in ((WRAPPER, new_w), (TRAIN, new_t)):
        shutil.copy(f, str(f) + ".bak")
        f.write_text(new)
        print(f"[patch] patched {f} (backup: {f}.bak)")


if __name__ == "__main__":
    main()
