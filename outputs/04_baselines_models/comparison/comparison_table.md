| Pipeline | Family | Epochs (run / planned) | Training time | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Conf. threshold | Count MAE | Count RMSE | ms / image | Speed measured on | Parameters | Weights file (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HOG + Linear SVM | Classical (no deep learning) | 2 SVM rounds (no epochs) | 4 min 10 s | 0.008 | 0.002 | 0.041 | 0.088 | 0.055 | 0.716 | 4.87 | 8.42 | 419.5 | CPU, 1 thread | 757 | 0.01 |
| Faster R-CNN R50-FPN | Two-stage CNN detector | 20 / 20 | 15 min 34 s | 0.807 | 0.514 | 0.816 | 0.727 | 0.769 | 0.857 | 0.69 | 1.61 | 61.0 | Tesla T4 | 41.3 M | 165.7 |
| YOLOv8n | One-stage CNN detector | 97 / 100 (early stop) | 12 min 39 s | 0.753 | 0.487 | 0.833 | 0.648 | 0.729 | 0.646 | 0.89 | 1.83 | 10.6 | Tesla T4 | 3.1 M | 6.5 |
| RT-DETR-L | Transformer detector | 50 / 50 | 35 min 58 s | 0.213 | 0.135 | 0.244 | 0.436 | 0.313 | 0.46 | 3.38 | 5.88 | 48.8 | Tesla T4 | 32.8 M | 66.2 |
