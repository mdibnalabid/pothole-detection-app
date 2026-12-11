| Model | Version | Threshold (val) | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | AP small | AP medium | AP large | Count MAE | Count RMSE | ms / image | FPS | Speed measured on | Parameters | Weights (MB) | val F1 | test F1 − val F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HOG + Linear SVM | Milestone 4 | 0.716 | 0.02 | 0.059 | 0.03 | 0.008 | 0.002 | 0.001 | 0.001 | 0.048 | 5.88 | 9.48 | 374.9 | 2.7 | CPU, 1 thread | 757 | 0.01 | 0.055 | -0.026 |
| Faster R-CNN R50-FPN (M4) | Milestone 4 | 0.857 | 0.824 | 0.797 | 0.811 | 0.832 | 0.528 | 0.391 | 0.45 | 0.647 | 0.46 | 0.95 | 3089.3 | 0.3 | CPU (2 cores) | 41.3 M | 165.7 | 0.769 | 0.041 |
| YOLOv8n (M4) | Milestone 4 | 0.646 | 0.788 | 0.706 | 0.745 | 0.772 | 0.495 | 0.41 | 0.44 | 0.591 | 0.57 | 1.08 | 155.8 | 6.4 | CPU (2 cores) | 3.1 M | 6.5 | 0.729 | 0.016 |
| RT-DETR-L | Milestone 4 | 0.46 | 0.224 | 0.386 | 0.284 | 0.235 | 0.145 | 0.206 | 0.136 | 0.196 | 2.96 | 4.43 | 2020.4 | 0.5 | CPU (2 cores) | 32.8 M | 66.2 | 0.313 | -0.03 |
| Faster R-CNN R50-FPN tuned | tuned: learning rate 0.005 -> 0.01, NMS IoU 0.6 | 0.842 | 0.742 | 0.791 | 0.766 | 0.837 | 0.545 | 0.389 | 0.471 | 0.656 | 0.57 | 0.98 | 3226.6 | 0.3 | CPU (2 cores) | 41.3 M | 165.7 | 0.766 | 0.0 |
| YOLOv8n tuned | tuned: Milestone 4 recipe, NMS IoU 0.4 | 0.564 | 0.769 | 0.739 | 0.753 | 0.759 | 0.486 | 0.402 | 0.44 | 0.567 | 0.57 | 1.01 | 173.2 | 5.8 | CPU (2 cores) | 3.1 M | 6.5 | 0.74 | 0.014 |
