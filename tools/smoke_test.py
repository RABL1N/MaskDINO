#!/usr/bin/env python3
# ------------------------------------------------------------------------
# rerun-matched validation staircase.
#
# ONE entry point, two modes (the same code path, two scales):
#
#   --mode local : 10 GB-friendly CORRECTNESS gate. batch 1, 256 px, a few iters.
#                  Verifies: config resolves & prints; matched augmentation has H+V
#                  flips and NO rotation (+ flip geometry); model builds with 900
#                  queries; one forward+backward completes; a checkpoint writes; the
#                  BestCheckpointer hook is registered. Makes NO GPU-scale memory claim.
#
#   --mode probe : CLUSTER MEMORY PROBE. real config (1024 px, real batch, 900
#                  queries), ~100 iters, then exit. Logs peak VRAM via
#                  torch.cuda.max_memory_allocated() and reports whether box AP is
#                  climbing (box-init not saturating). This is the gate before the
#                  full run. Launch it via scripts/submit_fungi_r50_memprobe.sh —
#                  do NOT confuse it with the full training run.
#
# This script NEVER launches the full training run.
# ------------------------------------------------------------------------
import os
import sys

# Run from anywhere: put the MaskDINO repo root (parent of tools/) on sys.path so
# `maskdino` and `train_net` import, mirroring `python train_net.py` from the root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Disable wandb network/logging during the smoke test (WandbWriter.init becomes a no-op).
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import argparse
import tempfile

import numpy as np
import torch

from detectron2.config import get_cfg
from detectron2.data import transforms as T
from detectron2.engine import hooks as d2hooks
from detectron2.projects.deeplab import add_deeplab_config

from maskdino import add_maskdino_config, COCOInstanceHVFlipDatasetMapper

DEFAULT_CONFIG = "configs/fungi/maskdino_R50_finetune_fungi_matched.yaml"
DEFAULT_WEIGHTS = (
    "checkpoints/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth"
)


def _rss_gb():
    """Resident host RAM of this process, in GB (Linux /proc)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 ** 2)  # kB -> GB
    except Exception:
        pass
    return float("nan")


def mem(label):
    rss = _rss_gb()
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / 1e9
        r = torch.cuda.memory_reserved() / 1e9
        print(f"  [mem] {label:<22} host RSS {rss:5.2f} GB | CUDA alloc {a:5.2f} GB / reserved {r:5.2f} GB")
    else:
        print(f"  [mem] {label:<22} host RSS {rss:5.2f} GB | CUDA n/a")
    return rss


def start_rss_watchdog(cap_gb):
    """Self-terminate if host RSS exceeds cap_gb, so a runaway allocation kills only
    THIS process instead of OOM-ing the machine. cap_gb<=0 disables."""
    if cap_gb is None or cap_gb <= 0:
        return
    import threading
    import time

    def _watch():
        while True:
            rss = _rss_gb()
            if rss == rss and rss > cap_gb:  # not NaN and over cap
                print(f"\n[WATCHDOG] host RSS {rss:.2f} GB exceeded cap {cap_gb:.2f} GB — aborting "
                      f"this process to protect the machine. Lower --image-size/--batch or raise "
                      f"--max-rss-gb if you have headroom.", flush=True)
                os._exit(137)
            time.sleep(0.3)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    print(f"[watchdog] active: will abort if host RSS exceeds {cap_gb:.1f} GB")


class CrashSafeLossLogger(d2hooks.HookBase):
    """Append per-iter losses + peak VRAM to a CSV, flushed AND fsync'd every step, so
    the box-init answer (does loss_bbox descend?) survives even a hard crash / OOM kill.
    """
    KEYS = ["total_loss", "loss_bbox", "loss_giou", "loss_ce", "loss_mask", "loss_dice"]

    def __init__(self, path):
        self.path = path
        self.f = open(path, "w", buffering=1)  # line-buffered
        self.f.write("iter," + ",".join(self.KEYS) + ",lr,max_mem_gb\n")
        self.f.flush()

    def after_step(self):
        st = self.trainer.storage
        latest = st.latest()
        vals = []
        for k in self.KEYS:
            v = latest.get(k, (None,))[0]
            vals.append(f"{v:.4f}" if isinstance(v, (int, float)) else "")
        lr = latest.get("lr", (None,))[0]
        memg = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else float("nan")
        self.f.write(f"{st.iter}," + ",".join(vals) + f",{lr if lr is not None else ''},{memg:.2f}\n")
        self.f.flush()
        try:
            os.fsync(self.f.fileno())  # guarantee it hits disk before a possible OOM kill
        except OSError:
            pass

    def after_train(self):
        try:
            self.f.close()
        except Exception:
            pass


def summarize_box_init(csv_path):
    """Read the crash-safe trace and give the box-init verdict from the loss_bbox trend."""
    import csv as _csv
    try:
        rows = list(_csv.DictReader(open(csv_path)))
    except Exception as e:
        print("  (no trace CSV to summarize)", e)
        return
    lb = [(int(r["iter"]), float(r["loss_bbox"])) for r in rows if r.get("loss_bbox")]
    peakmem = max((float(r["max_mem_gb"]) for r in rows if r.get("max_mem_gb")), default=float("nan"))
    last_iter = lb[-1][0] if lb else -1
    if len(lb) < 5 or last_iter < 80:
        print(f"\n[BOX-INIT] INCONCLUSIVE — only reached iter {last_iter} ({len(lb)} pts, peak VRAM "
              f"{peakmem:.2f} GB). Too early to judge box-init: even a healthy run's loss_bbox is still "
              f"~2.9 at iter 19 and only falls to ~1.6 by iter 100. Re-run far enough to pass ~iter 200.")
        return
    n = max(5, min(20, len(lb) // 4))
    first = sum(v for _, v in lb[:n]) / n
    last = sum(v for _, v in lb[-n:]) / n
    print(f"\n[BOX-INIT] loss_bbox: first~{first:.2f} -> last~{last:.2f} over {lb[-1][0]} iters "
          f"(peak VRAM {peakmem:.2f} GB)  | trace: {csv_path}")
    if last < first * 0.8:
        print("  VERDICT: loss_bbox DESCENDING -> mask-enhanced box init IS learning (not saturating).")
    elif last > first * 0.95:
        print("  VERDICT: loss_bbox FLAT/HIGH -> possible bitmask saturation. Run longer, or use the "
              "INITIALIZE_BOX_TYPE='no' fallback.")
    else:
        print("  VERDICT: loss_bbox moving slowly — inconclusive; inspect the CSV or run more iters.")
    print("  (reference: the baseline healthy run fell loss_bbox ~2.99 -> ~1.6 over its first ~100 iters)")


def build_cfg(config_file, overrides):
    cfg = get_cfg()
    add_deeplab_config(cfg)      # poly lr schedule (matches train_net.setup)
    add_maskdino_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.merge_from_list(overrides)
    cfg.freeze()
    return cfg


def check_config(cfg):
    print("\n[CHECK] config resolves")
    print(f"  NUM_OBJECT_QUERIES   = {cfg.MODEL.MaskDINO.NUM_OBJECT_QUERIES}")
    print(f"  DETECTIONS_PER_IMAGE = {cfg.TEST.DETECTIONS_PER_IMAGE}")
    print(f"  INITIALIZE_BOX_TYPE  = {cfg.MODEL.MaskDINO.INITIALIZE_BOX_TYPE}")
    print(f"  SEED                 = {cfg.SEED}")
    print(f"  WEIGHT_DECAY         = {cfg.SOLVER.WEIGHT_DECAY}")
    print(f"  DATASET_MAPPER_NAME  = {cfg.INPUT.DATASET_MAPPER_NAME}")
    print(f"  EVAL_PERIOD          = {cfg.TEST.EVAL_PERIOD}")
    print(f"  AMP.ENABLED          = {cfg.SOLVER.AMP.ENABLED}")
    print("  OK")


def check_augmentation(cfg):
    print("\n[CHECK] matched augmentation (H+V flips, NO rotation)")
    mapper = COCOInstanceHVFlipDatasetMapper(cfg, True)
    names = [type(g).__name__ for g in mapper.tfm_gens]
    print("  tfm_gens:", names)
    n_flip = sum(n == "RandomFlip" for n in names)
    n_rot = sum("Rotation" in n for n in names)
    assert n_rot == 0, f"FAIL: rotation still present ({n_rot} found)"
    assert n_flip == 2, f"FAIL: expected 2 RandomFlip, got {n_flip}"
    # Deterministic geometry on the flip transforms the mapper uses.
    box = np.array([[2.0, 5.0, 7.0, 10.0]], dtype="float32")  # x0,y0,x1,y1
    fb = T.HFlipTransform(width=60).apply_box(box)[0]
    assert abs(fb[0] - (60 - 7)) < 1e-3 and abs(fb[2] - (60 - 2)) < 1e-3, "FAIL: hflip geometry"
    vb = T.VFlipTransform(height=40).apply_box(box)[0]
    assert abs(vb[1] - (40 - 10)) < 1e-3 and abs(vb[3] - (40 - 5)) < 1e-3, "FAIL: vflip geometry"
    print("  OK: 2 flips, 0 rotation; H/V flip box geometry verified.")


def run_local(cfg, iters, build_only):
    """10 GB-friendly correctness gate. Builds the trainer (model with N queries,
    optimizer, loader, hooks incl. BestCheckpointer) then runs a few REAL AMP train
    steps manually via the trainer's run_step — NO evaluation hook fires, so host RAM
    stays bounded. Memory is printed at every stage and bounded by the watchdog."""
    from train_net import Trainer

    mem("before build")
    print(f"\n[CHECK] build model ({cfg.MODEL.MaskDINO.NUM_OBJECT_QUERIES} queries) + trainer hooks")
    trainer = Trainer(cfg)
    mem("after build")
    hook_names = [type(h).__name__ for h in trainer._hooks]
    print("  hooks:", hook_names)
    assert any(isinstance(h, d2hooks.BestCheckpointer) for h in trainer._hooks), \
        "FAIL: BestCheckpointer not registered"
    print("  OK: BestCheckpointer present.")

    trainer.resume_or_load(resume=False)  # loads MODEL.WEIGHTS (head/query shape mismatch -> skip-load, expected)
    mem("after weights load")

    if build_only:
        print("\n[build-only] skipping train steps. Saving one checkpoint to verify write path.")
        trainer.checkpointer.save("smoke_build_only")
        mem("after ckpt save")
        if torch.cuda.is_available():
            print(f"\n[RESULT] peak VRAM so far: {torch.cuda.max_memory_allocated()/1e9:.2f} GB (build + load only)")
        return

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Drive the real AMP/Simple train step directly: forward + backward + optimizer
    # step, exactly as training does, but without the eval/writer hooks. run_step
    # writes metrics into the event storage, so wrap it in an EventStorage context.
    from detectron2.utils.events import EventStorage

    inner = trainer._trainer  # SimpleTrainer or AMPTrainer
    trainer.model.train()
    print(f"\n[RUN] {iters} real train steps (batch={cfg.SOLVER.IMS_PER_BATCH}, "
          f"img={cfg.INPUT.IMAGE_SIZE}px) — NOT the full run, NO eval")
    with EventStorage(0):
        inner.iter = 0
        for i in range(iters):
            inner.run_step()
            inner.iter += 1
            mem(f"after step {i+1}")
    trainer.checkpointer.save("smoke_ckpt")
    print("  OK: forward+backward completed; checkpoint written to", cfg.OUTPUT_DIR)
    if torch.cuda.is_available():
        print(f"\n[RESULT] peak VRAM (max_memory_allocated): {torch.cuda.max_memory_allocated()/1e9:.2f} GB"
              f"  @ {cfg.INPUT.IMAGE_SIZE}px batch {cfg.SOLVER.IMS_PER_BATCH}")


def run_probe(cfg, iters):
    """Full-res cluster memory probe. Runs the REAL training path (with eval at
    EVAL_PERIOD) for `iters` iters, logging per-iter losses + VRAM to a crash-safe CSV
    so the box-init verdict survives even an OOM at eval. Reports peak VRAM, the
    loss_bbox trend (the early box-init signal), and the bbox/AP trajectory.
    Intended for the cluster via submit_fungi_r50_memprobe.sh — not the local box."""
    from train_net import Trainer

    mem("before build")
    trainer = Trainer(cfg)
    mem("after build")
    assert any(isinstance(h, d2hooks.BestCheckpointer) for h in trainer._hooks), \
        "FAIL: BestCheckpointer not registered"
    csv_path = os.path.join(cfg.OUTPUT_DIR, "probe_trace.csv")
    trainer.register_hooks([CrashSafeLossLogger(csv_path)])
    trainer.resume_or_load(resume=False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"\n[RUN] {iters} iters full-res (batch={cfg.SOLVER.IMS_PER_BATCH}, "
          f"img={cfg.INPUT.IMAGE_SIZE}px, eval every {cfg.TEST.EVAL_PERIOD}) — NOT the full run")
    print(f"  crash-safe trace -> {csv_path}")
    crashed = None
    try:
        trainer.train()
    except Exception as e:  # OOM at eval, NaN, etc. — the CSV already holds the answer
        crashed = e
        print(f"\n[CRASH] {type(e).__name__}: {str(e)[:300]}")
        print("  -> the trace CSV was fsync'd every step; box-init verdict below is from data up to the crash.")

    mem("after run")
    if torch.cuda.is_available():
        print(f"[RESULT] peak VRAM (max_memory_allocated): {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    summarize_box_init(csv_path)
    try:
        aps = [(it, v) for v, it in trainer.storage.history("bbox/AP").values()]
        if aps:
            print("  bbox/AP at evals:", ", ".join(f"iter{it}={v:.2f}" for it, v in aps))
    except Exception:
        pass
    if crashed is not None:
        print("\n[NOTE] re-raising the crash so the failure is visible; the answer above is still valid.")
        raise crashed


def main():
    ap = argparse.ArgumentParser(description="rerun-matched smoke test (local correctness / cluster memory probe)")
    ap.add_argument("--mode", choices=["local", "probe"], required=True)
    ap.add_argument("--config-file", default=DEFAULT_CONFIG)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--iters", type=int, default=None, help="iters (default: local=3, probe=2000)")
    ap.add_argument("--eval-period", type=int, default=500, help="probe: eval every N iters (default 500)")
    ap.add_argument("--queries", type=int, default=None, help="override NUM_OBJECT_QUERIES (e.g. 500 fallback)")
    ap.add_argument("--image-size", type=int, default=None, help="INPUT.IMAGE_SIZE (default: local=128, probe=1024)")
    ap.add_argument("--batch", type=int, default=None, help="IMS_PER_BATCH (default: local=1, probe=4)")
    ap.add_argument("--build-only", action="store_true", help="local: build+load only, no train steps")
    ap.add_argument("--max-rss-gb", type=float, default=8.0, help="abort if host RSS exceeds this (0=off)")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    start_rss_watchdog(args.max_rss_gb)

    iters = args.iters if args.iters is not None else (3 if args.mode == "local" else 2000)

    if args.mode == "local":
        img = args.image_size if args.image_size is not None else 128
        batch = args.batch if args.batch is not None else 1
        out = args.output_dir or tempfile.mkdtemp(prefix="smoke_local_")
        overrides = [
            "MODEL.WEIGHTS", args.weights,
            "SOLVER.IMS_PER_BATCH", str(batch),
            "INPUT.IMAGE_SIZE", str(img),
            "SOLVER.MAX_ITER", str(iters),
            "DATALOADER.NUM_WORKERS", "0",
            "OUTPUT_DIR", out,
        ]
    else:  # probe
        img = args.image_size if args.image_size is not None else 1024
        batch = args.batch if args.batch is not None else 4
        out = args.output_dir or "runs/_memprobe_matched"
        overrides = [
            "MODEL.WEIGHTS", args.weights,
            "SOLVER.IMS_PER_BATCH", str(batch),
            "INPUT.IMAGE_SIZE", str(img),
            "SOLVER.MAX_ITER", str(iters),
            "TEST.EVAL_PERIOD", str(args.eval_period),
            "SOLVER.CHECKPOINT_PERIOD", str(10 ** 9),  # no periodic checkpoints during the probe
            "OUTPUT_DIR", out,
        ]

    if args.queries is not None:
        overrides += ["MODEL.MaskDINO.NUM_OBJECT_QUERIES", str(args.queries)]

    cfg = build_cfg(args.config_file, overrides)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    print("=" * 72)
    print(f"rerun-matched smoke test — mode={args.mode}, iters={iters}, img={img}px, "
          f"batch={batch}, rss_cap={args.max_rss_gb}GB")
    print(f"out={cfg.OUTPUT_DIR}")
    print("=" * 72)

    check_config(cfg)
    check_augmentation(cfg)
    if args.mode == "local":
        run_local(cfg, iters, args.build_only)
    else:
        run_probe(cfg, iters)

    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
