# Standalone Mask2Former implementation for inference.
# No mmcv/mmdet/mmengine dependencies required.
#
# Rewritten from OpenMMLab's mmdetection and mmcv, Copyright (c) OpenMMLab,
# both under the Apache License 2.0; each file names its upstream sources.
#   https://github.com/open-mmlab/mmdetection
#   https://github.com/open-mmlab/mmcv

from .detector import (
    COCO_THING_CLASSES,
    Mask2FormerDetector,
    load_mask2former_swin_s,
)
from .postprocess import InstanceResult

__all__ = [
    "Mask2FormerDetector",
    "load_mask2former_swin_s",
    "InstanceResult",
    "COCO_THING_CLASSES",
]
