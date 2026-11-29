#!/usr/bin/env python
"""Add an --encoder_key option to p-salt's V-JEPA optical-flow eval.

Which top-level checkpoint entry holds the ViT to evaluate:
  * "encoder"        (default) - SALT checkpoints (the trained model), or the
                     ONLINE encoder of an upstream V-JEPA 2 checkpoint
  * "target_encoder" - the EMA teacher of an upstream V-JEPA 2 checkpoint,
                     which is what V-JEPA 2 normally evaluates

create_video_encoder() already accepts encoder_key; the flow builder just
never passed it, so it always loaded "encoder". Default stays "encoder", so
existing SALT runs are unchanged.

Apply AFTER patch_psalt_flow_finetune.py (it anchors on that patch's lines).
Each file is backed up to <file>.bak2 first; any anchor that is missing or
not unique aborts with nothing written.

    python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_encoder_key.py
    python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_encoder_key.py --check
"""
import argparse
import shutil
import sys
from pathlib import Path

PSALT = Path("/scratch/sd6701/salt/p-salt")
W_MARK = 'encoder_key: str = "encoder"'
T_MARK = "'--encoder_key'"


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"[patch] anchor for '{what}' found {n} times (need exactly 1) - nothing written")
    return text.replace(old, new)


def patch_wrapper(s):
    # 1. builder argument (right after the finetune_encoder one)
    s = replace_once(
        s,
        "    finetune_encoder: bool = False,\n):",
        "    finetune_encoder: bool = False,\n"
        '    # checkpoint entry holding the ViT: "encoder" (SALT / V-JEPA 2 online)\n'
        '    # or "target_encoder" (V-JEPA 2 EMA teacher).\n'
        '    encoder_key: str = "encoder",\n):',
        "builder signature (finetune_encoder)",
    )
    # 2. the tubelet peek must read the same entry
    s = replace_once(
        s,
        "    peek = _infer_arch(_extract_encoder_state(ckpt))\n",
        "    peek = _infer_arch(_extract_encoder_state(ckpt, encoder_key))\n",
        "tubelet peek",
    )
    # 3. pass it to create_video_encoder
    s = replace_once(
        s,
        '        device="cpu",  # moved to device with the full model below\n    )\n',
        '        device="cpu",  # moved to device with the full model below\n'
        "        encoder_key=encoder_key,\n    )\n",
        "create_video_encoder call",
    )
    # 4. say which entry was loaded (after the finetune if/else block)
    s = replace_once(
        s,
        "    n_total = sum(p.numel() for p in model.parameters())\n",
        '    print(f"[vjepa_flow] encoder weights from checkpoint[\'{encoder_key}\']")\n'
        "    n_total = sum(p.numel() for p in model.parameters())\n",
        "n_total print",
    )
    return s


def patch_train(s):
    # 1. CLI flag, right after the --finetune_encoder help line
    s = replace_once(
        s,
        "help='Fine-tune the V-JEPA encoder with the flow decoder (default: frozen)')\n",
        "help='Fine-tune the V-JEPA encoder with the flow decoder (default: frozen)')\n"
        "    add_arg('--encoder_key', type=str, default='encoder',\n"
        "            choices=['encoder', 'target_encoder'],\n"
        "            help=\"checkpoint entry with the ViT: 'encoder' (SALT / V-JEPA 2 online) \"\n"
        "                 \"or 'target_encoder' (V-JEPA 2 EMA teacher)\")\n",
        "--finetune_encoder help line",
    )
    # 2. pass it to the builder
    s = replace_once(
        s,
        "        finetune_encoder=args.finetune_encoder,\n",
        "        finetune_encoder=args.finetune_encoder,\n"
        "        encoder_key=args.encoder_key,\n",
        "builder call finetune_encoder kwarg",
    )
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report whether p-salt is patched")
    ap.add_argument("--root", default=str(PSALT), help="p-salt repo root")
    args = ap.parse_args()
    root = Path(args.root)
    wrapper = root / "app/eval/flow/vjepa_flow_wrapper.py"
    train = root / "app/eval/flow/train_midway.py"

    for f in (wrapper, train):
        if not f.is_file():
            sys.exit(f"[patch] missing {f}")
    w, t = wrapper.read_text(), train.read_text()
    done_w, done_t = W_MARK in w, T_MARK in t

    if args.check:
        print(f"{wrapper}: {'patched' if done_w else 'NOT patched'}")
        print(f"{train}: {'patched' if done_t else 'NOT patched'}")
        sys.exit(0 if done_w and done_t else 1)
    if done_w and done_t:
        print("[patch] already patched - nothing to do")
        return
    if done_w != done_t:
        sys.exit("[patch] only one of the two files is patched - restore the .bak2 files and rerun")
    if "finetune_encoder" not in w or "finetune_encoder" not in t:
        sys.exit("[patch] apply patch_psalt_flow_finetune.py first")

    # Flow/stereo options are registered on the subcommands via add_arg().
    if "def add_arg(" not in t:
        sys.exit("[patch] train_midway.py has no add_arg() helper - add --encoder_key by hand")

    new_w, new_t = patch_wrapper(w), patch_train(t)
    for f, new in ((wrapper, new_w), (train, new_t)):
        shutil.copy(f, str(f) + ".bak2")
        f.write_text(new)
        print(f"[patch] patched {f} (backup: {f}.bak2)")


if __name__ == "__main__":
    main()
