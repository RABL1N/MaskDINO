#!/usr/bin/env python3
# ------------------------------------------------------------------------
# rerun-matched: SEE the matched augmentation for yourself.
#
# Renders one fungi val image with its GT boxes + masks under the matched
# geometry — original, horizontal flip, vertical flip, H+V flip — applied with
# detectron2's own transform utilities (the exact path the mapper uses), so you can
# eyeball that boxes/masks track the flip and that there is NO rotation. Two extra
# panels run the REAL COCOInstanceHVFlipDatasetMapper and print which transforms it
# sampled, proving the live pipeline.
#
# CPU only, no model, no GPU. Saves a PNG you open.
#
# Run with the MaskDINO venv:
#   .venv/bin/python tools/visualize_matched_aug.py
#   .venv/bin/python tools/visualize_matched_aug.py --image-id 59 --out aug_check.png
# ------------------------------------------------------------------------
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from detectron2.config import get_cfg
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.structures import BoxMode

from maskdino import add_maskdino_config, COCOInstanceHVFlipDatasetMapper

CONFIG = "configs/fungi/maskdino_R50_finetune_fungi_matched.yaml"
VAL_JSON = "datasets/fungi_31_05_26/annotations/instances_val.json"
VAL_DIR = "datasets/fungi_31_05_26/val"


def load_one(image_id=None):
    coco = json.load(open(VAL_JSON))
    by_id = {im["id"]: im for im in coco["images"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    if image_id is None:
        # pick an image with a moderate, clearly visible number of colonies
        cand = sorted(anns_by_img.items(), key=lambda kv: abs(len(kv[1]) - 20))
        image_id = cand[0][0]
    im = by_id[image_id]
    path = os.path.join(VAL_DIR, im["file_name"])
    image = utils.read_image(path, format="RGB")
    annos = [
        {"bbox": a["bbox"], "bbox_mode": BoxMode.XYWH_ABS,
         "segmentation": a["segmentation"], "category_id": 0, "iscrowd": a.get("iscrowd", 0)}
        for a in anns_by_img[image_id] if a.get("iscrowd", 0) == 0
    ]
    print(f"image_id={image_id}  file={im['file_name']}  {image.shape[1]}x{image.shape[0]}  {len(annos)} colonies")
    dd = {"file_name": path, "image_id": image_id, "height": im["height"], "width": im["width"],
          "annotations": annos}
    return image, annos, dd


def apply(image, annos, tfm):
    """Apply a (deterministic) TransformList to image + annotations, mirroring the mapper."""
    img = tfm.apply_image(image)
    h, w = img.shape[:2]
    out = []
    for a in annos:
        ta = utils.transform_instance_annotations(dict(a), tfm, (h, w))
        out.append(ta)
    inst = utils.annotations_to_instances(out, (h, w), mask_format="bitmask")
    return img, inst


def draw(ax, img, inst, title):
    ax.imshow(img)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    # mask overlay (semi-transparent) + boxes
    if inst.has("gt_masks"):
        masks = inst.gt_masks.tensor.numpy() if hasattr(inst.gt_masks, "tensor") else np.array(inst.gt_masks)
        overlay = np.zeros((*img.shape[:2], 4))
        rng = np.random.default_rng(0)
        for m in masks:
            c = np.concatenate([rng.random(3), [0.35]])
            overlay[m.astype(bool)] = c
        ax.imshow(overlay)
    for b in inst.gt_boxes.tensor.numpy():
        x0, y0, x1, y1 = b
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="yellow", linewidth=1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--out", default="matched_aug_check.png")
    args = ap.parse_args()

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskdino_config(cfg)
    cfg.merge_from_file(CONFIG)
    cfg.freeze()

    image, annos, dd = load_one(args.image_id)
    H, W = image.shape[:2]

    # Deterministic geometry panels (the exact transforms the mapper composes).
    variants = [
        ("original", T.TransformList([T.NoOpTransform()])),
        ("horizontal flip", T.TransformList([T.HFlipTransform(W)])),
        ("vertical flip", T.TransformList([T.VFlipTransform(H)])),
        ("H + V flip", T.TransformList([T.HFlipTransform(W), T.VFlipTransform(H)])),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    for ax, (name, tfm) in zip(axes[:4], variants):
        img, inst = apply(image, annos, tfm)
        draw(ax, img, inst, name)

    # Two REAL mapper samples (stochastic flips + resize to IMAGE_SIZE), with the
    # transforms it actually sampled printed to the console.
    mapper = COCOInstanceHVFlipDatasetMapper(cfg, True)
    print("\nLive mapper transform list:", [type(g).__name__ for g in mapper.tfm_gens])
    assert all("Rotation" not in type(g).__name__ for g in mapper.tfm_gens), "rotation present!"
    for k, ax in enumerate(axes[4:6]):
        # mapper mutates its input (pops 'annotations'); hand it a fresh deep-ish copy
        sample = {**dd, "annotations": [dict(a) for a in dd["annotations"]]}
        out = mapper(sample)
        img = out["image"].permute(1, 2, 0).numpy()
        draw(ax, img, out["instances"], f"live mapper sample {k+1}\n(stochastic flips + {cfg.INPUT.IMAGE_SIZE}px resize)")

    fig.suptitle("Matched augmentation: H+V flips, NO rotation — boxes (yellow) + masks track the image",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.out, dpi=110)
    print(f"\nSaved -> {os.path.abspath(args.out)}  (open it to eyeball the flips)")


if __name__ == "__main__":
    main()
