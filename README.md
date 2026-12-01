# 🩻 COVID-19 Chest X-Ray Classifier

A deep learning project that classifies chest X-rays into **COVID-19**, **Normal** and **Viral Pneumonia** with a convolutional neural network (CNN), and an interactive **Streamlit dashboard** that explains each prediction with a **Grad-CAM heatmap**.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

> ⚠️ **Disclaimer:** this is an educational project. The model is not a medical device and must not be used for diagnosis.

![COVID-19 prediction with Grad-CAM](screenshots/dashboard.png)

## Results

Evaluated on a held-out test set that the model never saw during training.

| Metric | Value |
|---|---|
| **Accuracy** | **94.2%** |
| Macro F1-score | 0.94 |
| COVID-19 recall | 90% |

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| COVID-19 | 0.98 | 0.90 | 0.94 |
| Normal | 0.96 | 0.96 | 0.96 |
| Viral Pneumonia | 0.90 | 0.95 | 0.92 |

**What the results show:**
- All three classes reach an F1-score above 0.90.
- When the model predicts COVID-19 it is almost always right (precision 0.98). It detects 90% of COVID-19 cases; most of the missed ones are classified as viral pneumonia, the most similar class.
- Compared with a first version of this project (a plain CNN with a Flatten layer and no augmentation, 87.7% accuracy), data augmentation, global average pooling, and dropout improved test accuracy by about 6.5 percentage points while making the model about 20 times smaller.
- Training and validation curves stay close together, so the model does not overfit noticeably.

![Model performance dashboard](screenshots/performance.png)

![Training curves](reports/figures/training_curves.png)

![Confusion matrix](reports/figures/confusion_matrix.png)

## Features

**Model**
- Custom CNN with four convolutional blocks and global average pooling (about 1.2 million parameters, ~5 MB)
- Data augmentation (small rotations, zooms and shifts), dropout, class weights, early stopping and learning-rate reduction to limit overfitting
- Stratified 70 / 15 / 15 train / validation / test split with a fixed seed, so results are reproducible

**Dashboard**
- 🔬 **Analyse X-Ray** — upload an image or pick a random test image; see the predicted class, confidence, probabilities for all classes and a **Grad-CAM heatmap** of the regions that drove the prediction
- 📊 **Model Performance** — accuracy, macro F1, COVID-19 recall, interactive confusion matrix, per-class results and training curves
- 🗂️ **Data & Model** — class distribution in each split, example images and the model architecture

## Dataset

[COVID CXR Image Dataset (Research)](https://www.kaggle.com/datasets/sid321axn/covid-cxr-image-dataset-research) on Kaggle: chest X-rays in three folders (`covid`, `normal`, `virus`). The images are not stored in this repository; `src/download_data.py` downloads them.

## Project structure

```text
covid19-xray-classification/
├── src/
│   ├── config.py          # Paths, class names and training settings
│   ├── download_data.py   # Downloads the dataset from Kaggle into data/raw/
│   ├── data.py            # Finds images, stratified split, tf.data pipelines
│   ├── model.py           # CNN architecture
│   ├── train.py           # Training, evaluation and saving of all results
│   └── gradcam.py         # Grad-CAM heatmaps for the dashboard
├── dashboard/
│   └── app.py             # Streamlit dashboard
├── models/
│   └── covid_cnn.keras    # Trained model (created by train.py)
├── reports/               # Metrics, history, confusion matrix, predictions, figures
├── data/raw/              # Dataset (downloaded, not in Git)
├── .streamlit/config.toml # Dashboard theme
├── requirements.txt
└── README.md
```

## Getting started

**Requirements:** Python 3.11 or 3.12.

```bash
git clone https://github.com/benhassinehabib/covid19-xray-classification.git
cd covid19-xray-classification

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Run the dashboard** with the trained model included in the repository:

```bash
streamlit run dashboard/app.py
```

**Retrain the model from scratch** (about 20–30 minutes on a laptop CPU):

```bash
python src/download_data.py
python src/train.py
```

If Kaggle asks for credentials, create an API token (Kaggle → **Settings → API → Create New Token**) and place `kaggle.json` in `C:\Users\<you>\.kaggle\` (Windows) or `~/.kaggle/` (macOS/Linux). Never commit this file.

## How Grad-CAM works

Grad-CAM looks at the last convolutional layer and measures how much each feature map increases the score of the predicted class. Weighting the feature maps by these gradients gives a heatmap of the regions that influenced the decision. It is a quick way to check whether the model looks at the lungs rather than at text labels or image borders.

## Limitations

- **Dataset bias:** most COVID-19 images come from adult patients and other hospitals, while almost all Normal and Viral Pneumonia images are paediatric X-rays from a single source. The model may therefore partly learn differences between image sources (age, equipment, labels) rather than the disease itself, which is a known problem with public COVID-19 datasets. The Grad-CAM heatmaps, which sometimes highlight areas outside the lungs, are a useful way to check this.
- The dataset is small and comes from public sources, so the model may not generalise to X-rays from other hospitals or machines.
- Grad-CAM gives a coarse explanation; it shows where the model looked, not why.
- The model has not been validated clinically.

## Possible improvements

- Training for more epochs: validation accuracy was still improving slightly after the 30th epoch
- Transfer learning with a pretrained network (for example DenseNet or EfficientNet)
- Cross-validation and a larger, multi-source dataset
- Deploying the dashboard on Streamlit Community Cloud

## Tech stack

Python · TensorFlow / Keras · scikit-learn · NumPy · pandas · Pillow · Matplotlib · Altair · Streamlit · kagglehub