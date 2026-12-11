"""Pothole detector used by the Milestone 6 app.

It rebuilds the model chosen in Milestone 5 (05b_test_evaluation.ipynb) and runs it exactly as it was evaluated:
the same weights, input size and NMS IoU, the same clean-up of the raw boxes, and the same counting rule
(a pothole is counted when its confidence is at or above the threshold chosen on the validation split).
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

SAVE_CONF = 0.001   # as in Milestones 4-5: keep every box down to confidence 0.001, apply the threshold afterwards
MAX_DET = 100       # as in Milestones 4-5: at most 100 boxes per image


def tidy(boxes, scores, width, height):
    # Identical to tidy() in the shared evaluation code of Milestones 4-5: clip the boxes to the image, drop empty
    # boxes and confidences below SAVE_CONF, sort by confidence and keep at most MAX_DET
    b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    s = np.asarray(scores, dtype=float).ravel()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, width)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, height)
    ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]) & np.isfinite(s) & (s >= SAVE_CONF)
    b, s = b[ok], s[ok]
    order = np.argsort(-s, kind="stable")[:MAX_DET]
    return b[order], s[order]


def read_image(path):
    # Decode an image file to a BGR array the way the evaluation did: cv2.imread, which also applies the
    # EXIF rotation of phone photos. Formats OpenCV cannot open (for example GIF) are decoded with Pillow.
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        except Exception as error:
            raise ValueError(f"{Path(path).name} could not be read as an image.") from error
    return img


class PotholeDetector:
    """Loads model/config.json and the weights next to it; predict() returns boxes (x1, y1, x2, y2) and confidences."""

    def __init__(self, model_dir, device=None):
        self.model_dir = Path(model_dir)
        self.info = json.loads((self.model_dir / "config.json").read_text())
        self.cfg = self.info["cfg"]
        self.family = self.cfg["family"]
        self.conf_threshold = float(self.info["conf_threshold"])   # chosen on the validation split (best F1)
        self.nms_iou = self.info["nms_iou"]                         # None for RT-DETR, which needs no NMS
        self.input_size = self.cfg.get("imgsz", self.cfg.get("size"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()                               # one prediction at a time per model
        weights = self.model_dir / self.info["weights_file"]
        if self.family == "torchvision":
            self._load_faster_rcnn(weights)
        elif self.family == "ultralytics":
            self._load_ultralytics(weights)
        else:
            raise ValueError(f"The app supports the deep pipelines only, not {self.info.get('pipeline')}.")
        self.parameters = sum(p.numel() for p in self.torch_model.parameters())

    @property
    def uses_nms(self):
        return self.nms_iou is not None

    # ----- Faster R-CNN (torchvision), rebuilt exactly as in 04b_faster_rcnn -----
    def _load_faster_rcnn(self, weights):
        from torchvision.models import resnet50
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.models.detection.rpn import AnchorGenerator
        from torchvision.ops import misc as misc_nn_ops

        cfg = self.cfg
        # The same network as fasterrcnn_resnet50_fpn(weights=COCO): ResNet-50 with frozen batch norm + FPN, 2 classes
        # (background, pothole) and the wide anchors of 04b. All weights then come from best.pth, so nothing is
        # downloaded.
        backbone = _resnet_fpn_extractor(resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d),
                                         cfg["trainable_backbone_layers"])
        anchors = AnchorGenerator(sizes=tuple((s,) for s in cfg["anchor_sizes"]),
                                  aspect_ratios=(tuple(cfg["anchor_ratios"]),) * len(cfg["anchor_sizes"]))
        model = FasterRCNN(backbone, num_classes=2, rpn_anchor_generator=anchors, min_size=cfg["size"],
                           max_size=cfg["size"], box_score_thresh=SAVE_CONF, box_nms_thresh=self.nms_iou,
                           box_detections_per_img=MAX_DET)
        model.load_state_dict(torch.load(weights, map_location=self.device))
        self.torch_model = model.to(self.device).eval()

        @torch.no_grad()
        def run(img_bgr, nms_iou):
            model.roi_heads.nms_thresh = nms_iou
            x = torch.from_numpy(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).to(self.device).float().div(255)
            out = model([x])[0]
            return out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()

        self._run = run

    # ----- YOLOv8 / RT-DETR (Ultralytics), run with the standard Ultralytics prediction as in 04c / 04d -----
    def _load_ultralytics(self, weights):
        from ultralytics import RTDETR, YOLO

        is_detr = self.cfg["model_file"].startswith("rtdetr")
        model = (RTDETR if is_detr else YOLO)(str(weights))
        self.torch_model = model.model
        device = 0 if self.device == "cuda" else "cpu"

        def run(img_bgr, nms_iou):
            # RT-DETR: keep all 300 query boxes, tidy() keeps the best 100 (as in Milestone 5)
            extra = {"max_det": 300} if is_detr else {"iou": nms_iou, "max_det": MAX_DET}
            r = model.predict(img_bgr, imgsz=self.cfg["imgsz"], conf=SAVE_CONF, device=device, verbose=False, **extra)[0]
            return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

        self._run = run

    def predict(self, img_bgr, nms_iou=None):
        # Every box with confidence >= 0.001, sorted by confidence (what Milestone 5 saved and scored), and the
        # model time in ms. Counting is done afterwards with count().
        nms_iou = self.nms_iou if nms_iou is None else float(nms_iou)
        with self._lock:
            start = time.perf_counter()
            boxes, scores = self._run(img_bgr, nms_iou)
            ms = (time.perf_counter() - start) * 1000
        height, width = img_bgr.shape[:2]
        boxes, scores = tidy(boxes, scores, width, height)
        return boxes, scores, ms

    def count(self, scores, conf=None):
        # The counting rule of Milestones 4-5: potholes with confidence >= the threshold
        conf = self.conf_threshold if conf is None else float(conf)
        return int((np.asarray(scores) >= conf).sum())
