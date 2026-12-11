**Milestone 5: Optimization & evaluation**

- Tuned the best Milestone 4 models on validation, one setting per run (image size, augmentation, epochs/variant, NMS IoU, confidence): Faster R-CNN R50-FPN: kept lr_0.01 (NMS 0.6), val mAP@0.5:0.95 0.514 -> 0.522; YOLOv8n: kept baseline (NMS 0.4), val mAP@0.5:0.95 0.487 -> 0.482.
- Scored all 6 models once on the untouched test set (67 images) with thresholds fixed on validation: P/R/F1, mAP@0.5, mAP@0.5:0.95, count MAE/RMSE, ms/image and FPS on the T4, model size.
- Recommended: **Faster R-CNN R50-FPN (M4)**, test F1 0.811, mAP@0.5 0.832, mAP@0.5:0.95 0.528, count MAE 0.46 (RMSE 0.95), 0 FPS on GPU.
- Explained with EigenCAM, a TP/FP/FN gallery and an error analysis (recall by size, shape, brightness, sharpness, crowding).
- Next: Milestone 6 app with the deployment settings saved in configs/deployment_model.json.
