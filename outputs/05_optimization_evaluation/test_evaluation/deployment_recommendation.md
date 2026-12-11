**Recommended model: Faster R-CNN R50-FPN (M4)** (Milestone 4), chosen on validation by the rule in Step 5.
- **Test accuracy** (67 unseen images): precision 0.824, recall 0.797, F1 0.811, mAP@0.5 0.832, mAP@0.5:0.95 0.528.
- **Counting**: off by 0.46 potholes per image on average (RMSE 0.95); exact on 67% of images, within ±1 on 91%.
- **Speed**: 3089.3 ms per image (0 FPS) on CPU (2 cores); 3530 ms (0.3 FPS) on the CPU. Size: 41.3 M parameters, 165.7 MB.
- **Settings to deploy**: input size 640 px, confidence threshold 0.857 and NMS IoU 0.5 (all fixed on validation).
- **Runner-up**: YOLOv8n (M4): test F1 0.745, mAP@0.5:0.95 0.495, count MAE 0.57, 155.8 ms/image on GPU, 252 ms on CPU.
- **Classical baseline**: HOG + SVM reaches test F1 0.030 and count MAE 5.88: deep learning is required for this task.
- **Known weaknesses** (Step 8): lowest recall for crowding = 7 or more (0.54) and size = small (0.58); the TP/FP/FN gallery shows typical false alarms.
- **Limits of this evaluation**: one public dataset of 665 photos, all containing potholes (no pothole-free images were labelled), so false alarms on empty roads are not measured; the test set is small, so differences of a few points between models are within noise.
