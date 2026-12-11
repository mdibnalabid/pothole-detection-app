**Milestone 3: Visual EDA & preprocessing**

- **Instances:** 1,739 potholes in 665 images (median 2, max 19 per image; 0 images without potholes); splits alike in potholes per image (Kruskal–Wallis p = 0.48).
- **Boxes:** 22.7% COCO-small as stored (13.3% at 640 px input; unevenly split: train 12.7%, valid 18.2%, test 7.2%, p = 0.004); 93% wider than tall (median w/h 2.07); centred framing (58.4% of centres in the middle third).
- **Images:** 117 sizes (300–720 px wide); daytime lighting (mean brightness 131/255, 7 dark, 22 blurry); 0 near-duplicates by pHash (0 across splits).
- **Preprocessing:** letterbox to 640×640 with grey padding (stretching would distort 63.1% of boxes); each pretrained model keeps its own normalisation (/255 or ImageNet mean/std).
- **Augmentation:** box-aware Albumentations pipeline (flip, scale/shift, safe crop, brightness/contrast, HSV, blur/noise, rain/shadow/haze); checked on 1,395 augmented images: 0 errors, 0 invalid boxes, 97.8% of potholes kept.
