<h1 align="center">🚧 Pothole Detection & Counting</h1>

<p align="center">
  Upload a road photo and the app draws a box around every pothole, counts them and estimates how much of the road
  they cover.<br/>Computer Vision course project, Daffodil International University.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Faster%20R--CNN-R50--FPN-6A1B9A?style=for-the-badge" alt="Faster R-CNN" />
  <img src="https://img.shields.io/badge/YOLOv8-n-00A3E0?style=for-the-badge" alt="YOLOv8" />
  <img src="https://img.shields.io/badge/RT--DETR-L-2E7D32?style=for-the-badge" alt="RT-DETR" />
</p>

<p align="center">
  <a href="https://pothole-detection-app-as79zpnjzewhnfhpjhhmq8.streamlit.app/"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" height="36" alt="Open the live app on Streamlit" /></a>
</p>
<p align="center"><b>🔗 Live demo:</b> <a href="https://pothole-detection-app-as79zpnjzewhnfhpjhhmq8.streamlit.app/">pothole-detection-app.streamlit.app</a></p>

<p align="center">
  <img src="outputs/06_working_app/check3_example_outputs.png" width="900" alt="What the app shows for its six example photos from the test split" />
</p>

---

## 📌 Overview

This project builds a complete pothole detection pipeline, from a cleaned public dataset to a deployed web app.
**Four detectors** were trained and compared on the same splits with the same evaluation code: a classical
**HOG + linear SVM** baseline, **Faster R-CNN (ResNet-50 FPN)**, **YOLOv8n** and the transformer-based **RT-DETR-L**.
The two strongest were tuned, the deployed model was chosen on the validation split, and it was then scored **once**
on the untouched test split.

The winner, **Faster R-CNN R50-FPN**, reaches **mAP@0.5 = 0.832** and **F1 = 0.811** on the test split, and its
pothole count is off by only **0.46 per image** on average.

## ✨ Key features

- **Detect and count**: draws a box around every pothole with its confidence and shows the total count on the photo.
- **Road coverage estimate**: reports the share of the photo inside at least one pothole box (overlaps counted once),
  plus each pothole's box area as a percentage of the photo.
- **Interactive tuning**: sliders for the **confidence threshold** and the **NMS IoU**, starting from the values chosen
  on validation (0.857 and 0.50).
- **Batch mode**: upload up to **50 photos** at once and download every count as a **CSV**.
- **Example photos**: six test-split photos to try without uploading anything.
- **About the model tab**: shows the deployed model's real test results inside the app.
- **CPU inference pipeline**: CPU-only PyTorch and the server build of OpenCV, so it runs on free hosting with no GPU.
  The model always sees the full-resolution photo.

## 📊 Model benchmarking and evaluation results

### Test split (67 unseen photos, 153 potholes)

Thresholds were fixed on validation before testing. Speed is per image on a 2-core CPU at batch size 1, including
pre-processing, the model and post-processing with NMS.

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Count MAE ↓ | CPU ms / image | Parameters |
|---|---|---|---|---|---|---|---|---|
| **Faster R-CNN R50-FPN (M4)** ✅ deployed | **0.832** | 0.528 | **0.824** | **0.797** | **0.811** | **0.46** | 3,089 | 41.3 M |
| Faster R-CNN R50-FPN (tuned) | **0.837** | **0.545** | 0.742 | 0.791 | 0.766 | 0.57 | 3,227 | 41.3 M |
| YOLOv8n (M4) | 0.772 | 0.495 | 0.788 | 0.706 | 0.745 | 0.57 | **156** | 3.1 M |
| YOLOv8n (tuned) | 0.759 | 0.486 | 0.769 | 0.739 | 0.753 | 0.57 | 173 | 3.1 M |
| RT-DETR-L | 0.235 | 0.145 | 0.224 | 0.386 | 0.284 | 2.96 | 2,020 | 32.8 M |
| HOG + Linear SVM (baseline) | 0.008 | 0.002 | 0.020 | 0.059 | 0.030 | 5.88 | 375 ¹ | 757 |

¹ Measured on 1 CPU thread. Source: `outputs/05_optimization_evaluation/test_evaluation/test_results.csv`.

**Deployed model details (Faster R-CNN R50-FPN):** AP small / medium / large 0.391 / 0.450 / 0.647, count RMSE 0.95,
the count is **exactly right on 67%** of photos and **within ±1 on 91%**, input size 640 px, 165.7 MB of weights.

### Validation split (Milestone 4 baselines, Tesla T4 GPU)

| Pipeline | Family | Training time | mAP@0.5 | F1 | Count MAE | GPU ms / image |
|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN | Two-stage CNN | 15 min 34 s | 0.807 | 0.769 | 0.69 | 61.0 |
| YOLOv8n | One-stage CNN | 12 min 39 s | 0.753 | 0.729 | 0.89 | 10.6 |
| RT-DETR-L | Transformer | 35 min 58 s | 0.213 | 0.313 | 3.38 | 48.8 |
| HOG + Linear SVM | Classical | 4 min 10 s | 0.008 | 0.055 | 4.87 | 419.5 (CPU) |

### Why Faster R-CNN was deployed

On validation, the Milestone 4 model (mAP@0.5:0.95 0.514) and the tuned version (0.522) fell within the 0.01 tie margin,
and the Milestone 4 model was kept; it is also slightly faster. On test it has the highest F1 and the lowest counting
error. **YOLOv8n is the runner-up**: about 20× faster on CPU with 25× smaller weights, for roughly 0.07 lower F1. **RT-DETR-L** did not converge well on
465 training photos, and the **HOG + SVM** baseline shows that deep learning is needed for this task.

## 🖼️ Visual results

<p align="center">
  <img src="outputs/05_optimization_evaluation/test_evaluation/test_comparison_bars.png" width="900" alt="All pipelines on the test split: mAP@0.5, mAP@0.5:0.95, F1 and count MAE" />
  <br/><sub>All pipelines on the test split.</sub>
</p>

<table>
  <tr>
    <td align="center"><img src="outputs/05_optimization_evaluation/test_evaluation/test_pr_and_f1_curves.png" alt="Precision-recall and F1 curves on the test split" /><br/><sub>Precision–recall and F1 curves (test)</sub></td>
    <td align="center"><img src="outputs/05_optimization_evaluation/test_evaluation/test_count_scatter.png" alt="Predicted vs true pothole counts on the test split" /><br/><sub>Predicted vs true counts (test)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="outputs/04_baselines_models/comparison/comparison_side_by_side.png" alt="The four pipelines side by side on the same validation photos" /><br/><sub>The four pipelines on the same photos</sub></td>
    <td align="center"><img src="outputs/05_optimization_evaluation/test_evaluation/tp_fp_fn_gallery.png" alt="True positives, false positives and false negatives of the deployed model" /><br/><sub>Hits, false alarms and misses</sub></td>
  </tr>
</table>

More figures, one folder per milestone, are in [`outputs/`](outputs/): EDA, training curves, tuning, error analysis
and EigenCAM explanations.

## 🧭 Pipeline

```text
Roboflow dataset (665 photos, 1,739 potholes)
   │  02 Dataset & labels: format checks, YOLO labels, train 465 / valid 133 / test 67
   ▼
03 EDA & preprocessing: image quality, box sizes, near-duplicates, letterbox to 640 px, augmentation
   │
   ▼
04 Four pipelines: HOG + SVM · Faster R-CNN R50-FPN · YOLOv8n · RT-DETR-L  → comparison on validation
   │
   ▼
05 Tuning (learning rate, image size, augmentation, NMS IoU) → model choice on validation → one test evaluation
   │
   ▼
06 Working app: detector.py + Streamlit (streamlit_app.py), same settings as the test evaluation
```

## 📁 Project structure

```text
pothole-detection-app/
├── streamlit_app.py        # Web app: one photo, many photos + CSV, sliders, model results
├── detector.py             # Loads the deployed model and runs it exactly as it was evaluated
├── requirements.txt        # CPU-only PyTorch, server build of OpenCV, Streamlit
├── model/
│   ├── config.json         # Deployed model, thresholds and test metrics
│   └── best.pth            # Weights (165.7 MB): not in git, see "Model weights"
├── examples/               # 6 test-split photos used by the app
├── notebooks/              # Milestone notebooks 02–06 (Google Colab, T4 GPU)
├── configs/                # Preprocessing, augmentation, final and deployed model settings
├── outputs/                # Every figure and table the notebooks produced, per milestone
│   ├── 02_dataset_and_labels/
│   ├── 03_eda_preprocessing/
│   ├── 04_baselines_models/
│   ├── 05_optimization_evaluation/
│   └── 06_working_app/
├── .streamlit/config.toml  # Upload limit and theme
└── .devcontainer/          # Ready-to-use dev container (GitHub Codespaces / VS Code)
```

## 🚀 Run it locally

> **Just want to try it?** Open the **[live app](https://pothole-detection-app-as79zpnjzewhnfhpjhhmq8.streamlit.app/)**: no installation needed. On a phone you can take a road photo straight from the upload button.

```bash
git clone https://github.com/mdibnalabid/pothole-detection-app.git
cd pothole-detection-app
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open http://localhost:8501. On first start the app downloads the model weights (see below), which takes a minute.

### Model weights

`model/best.pth` (165.7 MB) is larger than GitHub's 100 MB file limit, so it is **not committed** (it is listed in
`.gitignore`). It is published as a GitHub release asset instead. The app finds the weights in this order:

1. **Local file**: if `model/best.pth` exists, it is used directly.
2. **`WEIGHTS_URL`**: otherwise the app downloads the file once from the link in the `WEIGHTS_URL` Streamlit secret
   or environment variable, and saves it as `model/best.pth`.

The release link is:

```text
https://github.com/mdibnalabid/pothole-detection-app/releases/download/v1.0/best.pth
```

Set it before starting the app:

```bash
# macOS / Linux
export WEIGHTS_URL=https://github.com/mdibnalabid/pothole-detection-app/releases/download/v1.0/best.pth
# Windows (PowerShell)
$env:WEIGHTS_URL = "https://github.com/mdibnalabid/pothole-detection-app/releases/download/v1.0/best.pth"
```

You can also download `best.pth` from the [v1.0 release](https://github.com/mdibnalabid/pothole-detection-app/releases/tag/v1.0)
and put it in `model/` yourself.

### Deploying on Streamlit Community Cloud

- Entrypoint `streamlit_app.py`, Python 3.12 (*Advanced settings*). No `packages.txt` is needed.
- In *Secrets*, add: `WEIGHTS_URL = "https://github.com/mdibnalabid/pothole-detection-app/releases/download/v1.0/best.pth"`
- Ultralytics asks for the desktop build of OpenCV, which fails on the server (`libGL.so.1`), so `requirements.txt`
  installs the server build and the app installs Ultralytics itself without dependencies.

## 📚 Dataset and limitations

- **Data:** [Roboflow public Pothole dataset](https://universe.roboflow.com/brad-dwyer/pothole-voxrl) (665 photos,
  1,739 boxes, one class), original split kept. Photos range from 300 to 720 px wide.
- **Limits:** every photo contains potholes, so false alarms on pothole-free roads were not measured. The test set is
  small, so differences of a few points between models are within noise. Recall is lowest for crowded scenes
  (7 or more potholes, 0.54) and small potholes (0.58).

## 👥 Team

- Raiyan Jahan
- Md. Shihab Ar Rafi
- Mahmudul Hasan
- Md. Ibna Labid
- Md. Riad Hasan

## 🙏 Credits

Data: Roboflow public Pothole dataset by Atikur Rahman Chitholian, licence ODbL v1.0.
Models: [torchvision](https://github.com/pytorch/vision) (Faster R-CNN) and [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8, RT-DETR; AGPL-3.0).
