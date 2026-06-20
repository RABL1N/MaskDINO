#!/bin/bash
# ------------------------------------------------------------------------
# rerun-matched CLUSTER MEMORY PROBE (NOT the full run).
#
# Runs tools/smoke_test.py --mode probe: full-res (1024), real batch (4), 900
# object queries, mask-enhanced box init, ~100 iters with one eval, then exits.
# Prints peak VRAM (torch.cuda.max_memory_allocated) and whether box AP is climbing.
#
# This is the GATE before launching the full 18,750-iter run. If peak VRAM fits the
# allocation and box AP is climbing (box-init not saturating), proceed to the full
# run with scripts/submit_fungi_r50.sh pointed at the matched config.
#
# NOTE: to actually test the 40 GB constraint, run this on a 40 GB A100. The gpua100
# queue can return either 40 GB or 80 GB cards; if you must pin 40 GB, use the
# appropriate -gpu/-R resource for your cluster. A pass on 80 GB does NOT prove a
# 40 GB fit.
# ------------------------------------------------------------------------
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00
#BSUB -J fungi_r50_memprobe
#BSUB -o logs/fungi_r50_memprobe_%J.out
#BSUB -e logs/fungi_r50_memprobe_%J.err
#BSUB -u s234806@dtu.dk
#BSUB -B
#BSUB -N

set -e

PROJECT_DIR=/dtu/3d-imaging-center/projects/2026_QIM_MoldColonies_DTI/analysis/MaskDINO
cd $PROJECT_DIR

module load cuda/12.4
source .venv/bin/activate

# Reduce fragmentation. The first 40 GB probe OOM'd at only ~31 GB *allocated* but
# ~37 GB *reserved* (≈15 GB reserved-but-unallocated = fragmentation); expandable
# segments lets the allocator reclaim that instead of OOM-ing.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -z "$(find maskdino/modeling/pixel_decoder/ops/build -name 'MultiScaleDeformableAttention*.so' 2>/dev/null)" ]; then
    echo "Compiling CUDA ops..."
    export CUDA_HOME=/appl/cuda/12.4.0
    cd maskdino/modeling/pixel_decoder/ops
    sh make.sh
    cd $PROJECT_DIR
else
    echo "CUDA ops already compiled, skipping."
fi

mkdir -p logs

# 2000 iters, full config, eval every 500. Per-iter losses + VRAM are written to
# <OUTPUT_DIR>/probe_trace.csv (fsync'd every step) so the box-init verdict survives
# an OOM-at-eval crash. Does NOT start the full run.
#
# 500 queries (= DINO's num_select=500). The 900-q run peaked at 31 GB live on a 40 GB
# card and OOM'd via fragmentation; 500 q is est. ~28 GB live (~11 GB headroom), which
# fits 40 GB comfortably incl. the eval spike — no 80 GB card needed. expandable_segments
# stays on as extra insurance. To try 900 q again, change --queries 900 (needs 80 GB).
python tools/smoke_test.py --mode probe --iters 2000 --eval-period 500 --queries 500 \
    --config-file configs/fungi/maskdino_R50_finetune_fungi_matched.yaml \
    --weights checkpoints/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth
