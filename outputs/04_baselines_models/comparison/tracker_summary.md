**Milestone 4: Vision baselines & models**

- Trained/evaluated 4 pipelines (classical HOG+SVM, Faster R-CNN, YOLOv8n, RT-DETR-L) on the same Milestone 2 split with seed 42 and one shared evaluation code (pycocotools mAP, P/R/F1 and count MAE/RMSE at the best-F1 threshold) on the valid set (133 images); test set kept for Milestone 5.
- **HOG + Linear SVM** (2 SVM rounds (no epochs), 4 min 10 s training): mAP@0.5 0.008, mAP@0.5:0.95 0.002, F1 0.055, count MAE 4.87, 419.5 ms/image.
- **Faster R-CNN R50-FPN** (20 / 20, 15 min 34 s training): mAP@0.5 0.807, mAP@0.5:0.95 0.514, F1 0.769, count MAE 0.69, 61.0 ms/image.
- **YOLOv8n** (97 / 100 (early stop), 12 min 39 s training): mAP@0.5 0.753, mAP@0.5:0.95 0.487, F1 0.729, count MAE 0.89, 10.6 ms/image.
- **RT-DETR-L** (50 / 50, 35 min 58 s training): mAP@0.5 0.213, mAP@0.5:0.95 0.135, F1 0.313, count MAE 3.38, 48.8 ms/image.
- Best: Faster R-CNN R50-FPN (mAP@0.5:0.95 0.514); best counter: Faster R-CNN R50-FPN (MAE 0.69); fastest deep model: YOLOv8n. Milestone 5 tunes the best one or two models and reports the test set.
