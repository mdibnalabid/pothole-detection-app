**Milestone 2: Image dataset & labels**

- **Dataset:** Roboflow public Pothole dataset (brad-dwyer/pothole-voxrl, version 1), https://universe.roboflow.com/brad-dwyer/pothole-voxrl/dataset/1; licence: ODbL v1.0.
- **Size:** 665 images (train 465, valid 133, test 67), 1 class (pothole), 1739 bounding boxes; 2.62 potholes per image on average (max 19); 0 images with no potholes.
- **Labels:** labels were already in YOLO txt format; they were validated and rewritten cleanly; problems found and handled: boxes with zero size (1); every case is listed in label_issues.csv.
- **Split:** kept the original train/valid/test split, which passed the leakage and balance checks. Clean dataset and `data.yaml` saved in `pothole_yolo_clean/`.
- **Evidence:** `annotation_examples_grid.png` with 16 labelled examples (4 easy, 4 crowded, 4 small, 4 random), each titled with its pothole count.
