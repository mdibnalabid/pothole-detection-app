# 🚧 Pothole Detection & Counting

**Live app:** https://YOUR-SUBDOMAIN.streamlit.app  <!-- replace with your app link after deploying -->

Upload a road photo and the app draws a box around every pothole and counts them. You can also upload up to 50
photos at once and download the counts as CSV. Computer Vision course project, Daffodil International University.

| Team member |
|---|
| Raiyan Jahan |
| Md. Shihab Ar Rafi |
| Mahmudul Hasan |
| Md. Ibna Labid |
| Md. Riad Hasan |

## What is in this repository

| Path | What it is |
|---|---|
| `streamlit_app.py` | The web app (Streamlit): one photo, many photos + CSV, confidence / NMS IoU sliders, model results |
| `detector.py` | Loads the model chosen in Milestone 5 and runs it exactly as it was evaluated (written by `06_working_app.ipynb`) |
| `model/` | The deployed weights and `config.json` (settings chosen on validation, test-split results from 05b) |
| `examples/` | Example photos from the test split |
| `notebooks/` | The milestone notebooks (Google Colab, T4 GPU): scope, data, EDA, four pipelines, tuning and test evaluation, app |
| `configs/` | Preprocessing, augmentation, tuned and deployed model settings |
| `outputs/` | Every figure (PNG) and table (CSV) the notebooks produced, one folder per milestone |
| `requirements.txt` | Packages for Streamlit Community Cloud (CPU-only PyTorch, server build of OpenCV) |

The dataset and the training weights of the other models are not in the repository (see `.gitignore`); they stay in
Google Drive. The dataset is public: https://universe.roboflow.com/brad-dwyer/pothole-voxrl

## Pipeline

Four detectors were trained and compared on the same splits with the same evaluation code: HOG + linear SVM,
Faster R-CNN (ResNet-50 FPN), YOLOv8n and RT-DETR-L. The best ones were tuned, the deployed model was chosen on the
validation split and evaluated once on the untouched test split. The app shows those test results in its
*About the model* tab; the full tables are in `outputs/05_optimization_evaluation/`.

## Run the app on your own computer

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deployment (Streamlit Community Cloud)

- Entrypoint `streamlit_app.py`, Python 3.12 (*Advanced settings*). No `packages.txt` is needed.
- Ultralytics asks for the desktop build of OpenCV, which fails on the server (`libGL.so.1`). So `requirements.txt`
  installs the server build plus the other dependencies, and the app installs Ultralytics itself without dependencies.
- Weights larger than GitHub's 100 MB file limit (Faster R-CNN): attach the file to a GitHub release and add its link as
  the secret `WEIGHTS_URL` in the app settings. The app downloads it once at start-up.

## Credits

Data: Roboflow public Pothole dataset by Atikur Rahman Chitholian, licence ODbL v1.0.
Models: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and torchvision.
