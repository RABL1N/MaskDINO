# rerun-matched — controlled Mask DINO rerun

Branch `rerun-matched` off `main` (commit 207c3df). **Mask DINO only.** The DINO
repo is untouched. Baseline being matched: `runs/maskdino_r50_75img_lr1e6_rot`,
dataset `fungi_31_05_26` (75 train / 19 val).

Nothing here launches the full training run. Validate with the staircase below,
then launch the full run yourself.

## Changes (config key vs code edit, old → new)

| # | Change | Where | old → new | file:line |
|---|--------|-------|-----------|-----------|
| 1a | Object queries | config | 300 → **900** | `configs/fungi/maskdino_R50_finetune_fungi_matched.yaml` `MODEL.MaskDINO.NUM_OBJECT_QUERIES` |
| 1b | Max detections / image | config | 300 → **500** | same file, `TEST.DETECTIONS_PER_IMAGE` |
| 2 | Augmentation: drop ±180° rotation, use H+V flips | **code** | H-flip+rotation → H+V flips | new `maskdino/data/dataset_mappers/coco_instance_hvflip_dataset_mapper.py`; selected by `INPUT.DATASET_MAPPER_NAME="coco_instance_hvflip"`; wired in `train_net.py:248-251` |
| 3 | Random seed | config | -1 (unseeded) → **42** | matched config `SEED: 42` |
| 4 | Mask-enhanced box init | config | "no" → **"bitmask"** | matched config `MODEL.MaskDINO.INITIALIZE_BOX_TYPE` |
| 5a | BestCheckpointer on `bbox/AP` | **code** | (none) → hook | `train_net.py` `Trainer.build_hooks()` |
| 5b | Eval period | config | 375 → **150** | matched config `TEST.EVAL_PERIOD` |
| 6 | Weight decay | config | 0.05 → **1e-4** | matched config `SOLVER.WEIGHT_DECAY` (norm/bias/embed exclusions unchanged) |

**Left UNCHANGED on purpose** (matching them would mean dropping the pretrained
decoder / deviating further — out of scope):
- Decoder depth **9** (DINO uses 6) — inherited from base config `DEC_LAYERS: 9`.
- Class-loss weight **4.0** (DINO 1.0) — `CLASS_WEIGHT: 4.0`.
- Mixed precision (AMP) stays **ON** (`SOLVER.AMP.ENABLED: True`) — disclosed difference vs DINO's fp32, kept for the 40 GB memory budget.

## Validation staircase

**(a) Local correctness gate (fits 10 GB; no eval):**
```bash
source .venv/bin/activate
python tools/smoke_test.py --mode local --iters 3 --image-size 256 --batch 1
# build-only variant (no train steps):
python tools/smoke_test.py --mode local --build-only --image-size 256
```
Verifies: config resolves; matched augmentation has H+V flips and **no** rotation
(+ flip geometry); model builds with 900 queries; real AMP forward+backward runs;
checkpoint writes; BestCheckpointer is registered. A host-RSS watchdog
(`--max-rss-gb`, default 8) aborts the process before it can OOM the machine.

> **Image size floor:** with 900 queries the two-stage query selection needs ≥ 900
> encoder tokens = (S/8)²+(S/16)²+(S/32)². 256 px → 1344 ✓; 128 px → 336 ✗ (errors
> `selected index k out of range`). **Use ≥ 256 px locally.** Local mode runs no
> eval, so it stays ~2.2 GB host / ~1.9 GB VRAM at 256 px.

**(b) Cluster memory probe (full res; the gate before the full run):**
```bash
bsub < scripts/submit_fungi_r50_memprobe.sh   # 2000 iters, 1024 px, batch 4, 900 q, eval every 500
```
Reports peak VRAM (`torch.cuda.max_memory_allocated`) and the **box-init verdict**.
Per-iter losses + VRAM are written to `<OUTPUT_DIR>/probe_trace.csv`, `fsync`'d every
step, so the answer **survives an OOM-at-eval crash** (the script catches the crash,
prints the verdict from the CSV, then re-raises). Run on a **40 GB** card — a pass on
80 GB does not prove a 40 GB fit.

> **Read box-init from `loss_bbox`, not AP.** At these iteration counts box AP is near
> zero even in a healthy run (the baseline was only 1.26 at iter 374), so the AP points
> can't distinguish "cold start" from "saturated". The reliable early signal is the
> **`loss_bbox` trend**: the baseline fell ~2.99 → ~1.6 over its first ~100 iters.
> Descending = box init learning; flat/high = bitmask saturation → use the `"no"`
> fallback. 2000 iters is chosen so the trend is unambiguous and to give the
> unfrozen encoder time to adapt (the mechanism that could rescue bitmask) — a short
> 100-iter probe could read as saturated before that adaptation happens.

## Launch the full run (only after the probe passes)
```bash
# edit scripts/submit_fungi_r50.sh to point at the matched config, or:
python train_net.py --num-gpus 1 \
  --config-file configs/fungi/maskdino_R50_finetune_fungi_matched.yaml \
  MODEL.WEIGHTS checkpoints/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth
```

## Fallback one-liners (in the matched config)
- **900 queries don't fit 40 GB** → comment `NUM_OBJECT_QUERIES: 900`, uncomment
  `NUM_OBJECT_QUERIES: 500` (cap already 500). Use **500, not 400**: 500 equals DINO's
  `num_select=500` (its real detection-output budget) and leaves headroom for the
  densest plate (~350 detections); 400 saves almost no memory and cuts that close.
- **`loss_bbox` flat/high (box init saturating)** → set `INITIALIZE_BOX_TYPE: "no"`.
- **AMP** stays ON regardless (do not switch to fp32 on 40 GB).

## Checkpointing (vs DINO)
- **Best checkpoint:** `BestCheckpointer` saves `model_best.pth` on each `bbox/AP`
  improvement — a single file, **overwritten** (old best replaced), mirroring DINO's
  single `checkpoint_best_regular.pth`. Same selection metric (box AP).
- **Periodic:** `CHECKPOINT_PERIOD: 750` → same cadence as DINO (~25 over the full run).
  But the periodic checkpointer is **capped to the last 5** (`build_hooks`,
  `max_to_keep=5`) so disk stays ~2.6 GB + `model_best` + `model_final` (~3.7 GB total),
  vs DINO keeping all ~25 (~14 GB). Safer than DINO; only the intermediate safety
  copies are dropped, never the best/final used for results.
- **Probe** writes no periodic checkpoints (`CHECKPOINT_PERIOD` set huge), only
  `model_best`/`model_final` — negligible disk.

## Risk note
- **Memory:** the 300-q baseline logged a **26.1 GB** peak (1024 px, batch 4, AMP) on
  the A100. The matched run's memory-relevant change is queries 300→900; estimate
  **~31–38 GB** — probably fits 40 GB but with thin margin, so the probe is mandatory.
  The riskier moment is the **eval step** (full-res, 900 q × 500 dets, unbatched), not
  the train steps — if anything OOMs it'll be the first eval. The 500-q fallback lands
  ~28–31 GB.
- **Box init (change 4) is the highest-risk change.** It was disabled originally after a
  documented box-AP failure attributed to bitmask anchor saturation (commit `c2f0cdb`) —
  **but** that was confounded with a *fully frozen backbone* (`BACKBONE_MULTIPLIER 0.0`)
  and was never retested after the backbone was unfrozen. The current full-fine-tune
  setup is exactly the untested case, and a fine-tuning encoder could plausibly produce
  tighter masks → less saturation. So this could now work. **Judge it from the
  `loss_bbox` trend in `probe_trace.csv`, not from AP** (too cold at these iters): the
  CSV is crash-safe, so even an OOM-at-eval still yields the verdict. If `loss_bbox`
  stays flat/high, use `INITIALIZE_BOX_TYPE: "no"`.
- **Local OOM cause (resolved):** the earlier 33 GB crash was the end-of-training *eval*
  (val images resize to ~800–1333 px, not 256), not training. Local mode now runs no
  eval; eval is exercised only by the cluster probe.
