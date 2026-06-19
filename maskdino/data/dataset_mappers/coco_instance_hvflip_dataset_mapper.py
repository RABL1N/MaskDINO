# ------------------------------------------------------------------------
# rerun-matched: matched-to-DINO augmentation mapper.
#
# Identical to COCOInstanceNewBaselineDatasetMapper EXCEPT for the training
# augmentation pipeline. The canonical mapper does:
#     RandomFlip(horizontal) -> ResizeShortestEdge(1024) -> RandomRotation(+/-180)
# This mapper instead does:
#     RandomFlip(horizontal) -> RandomFlip(vertical) -> ResizeShortestEdge(1024)
# i.e. horizontal + vertical flips and NO rotation, mirroring the DINO reference
# pipeline (DINO is box-only and cannot recompute exact rotated boxes, so it uses
# H+V flips; we drop rotation here to make the augmentation policy match).
#
# Implemented as a subclass so the canonical mapper is left byte-identical and the
# choice is made purely by config (INPUT.DATASET_MAPPER_NAME = "coco_instance_hvflip").
# ------------------------------------------------------------------------
from detectron2.data import transforms as T

from .coco_instance_new_baseline_dataset_mapper import (
    COCOInstanceNewBaselineDatasetMapper,
)

__all__ = ["COCOInstanceHVFlipDatasetMapper"]


def build_hvflip_transform_gen(cfg, is_train):
    """Matched augmentation: horizontal + vertical flips, shortest-edge resize to
    IMAGE_SIZE, NO rotation. Each RandomFlip is independent (default prob 0.5)."""
    assert is_train, "Only support training augmentation"
    image_size = cfg.INPUT.IMAGE_SIZE  # 1024
    return [
        T.RandomFlip(horizontal=True, vertical=False),
        T.RandomFlip(horizontal=False, vertical=True),
        T.ResizeShortestEdge([image_size], max_size=image_size, sample_style="choice"),
    ]


class COCOInstanceHVFlipDatasetMapper(COCOInstanceNewBaselineDatasetMapper):
    """COCOInstanceNewBaselineDatasetMapper with H+V flips and no rotation.

    Reuses the parent ``__call__`` (image/mask/box transform application,
    box-from-mask recomputation, instance filtering) unchanged; only the
    transform-generator list differs, swapped in via ``from_config``.
    """

    @classmethod
    def from_config(cls, cfg, is_train=True):
        tfm_gens = build_hvflip_transform_gen(cfg, is_train)
        return {
            "is_train": is_train,
            "tfm_gens": tfm_gens,
            "image_format": cfg.INPUT.FORMAT,
        }
