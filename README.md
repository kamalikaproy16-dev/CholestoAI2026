
# CholestoAI

AI-Assisted Otoscopic Image Analysis using MobileNetV2.

## Features

- Three-class otoscopic image classification
- Model probability visualization
- Grad-CAM heatmap and overlay
- Model performance dashboard
- Confusion matrix
- Downloadable PDF analysis report

## Classification categories

1. Central Perforation
2. Cholesteatoma
3. Normal Tympanic Membrane

## Model

MobileNetV2 transfer learning.

Input image resolution: 224 x 224 RGB.

## Run locally

Install dependencies:

pip install -r requirements.txt

Run:

streamlit run app.py

## Disclaimer

This is an academic research prototype. It is not clinically
validated and must not be used as a substitute for professional
medical examination or diagnosis.

## Author

CholestoAI Research Project
