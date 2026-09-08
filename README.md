# Deepfake Detection with Xception

An experimental computer-vision pipeline for classifying real and manipulated face frames using transfer learning with Xception.

## Why this project matters

Deepfake detection is difficult because models can learn dataset shortcuts instead of manipulation artifacts. This project therefore splits data by video identity, balances real and fake frames, fixes random seeds, and includes error analysis and visual explanations.

## Highlights

- Xception backbone initialized with ImageNet weights.
- Two-stage training: frozen feature extractor followed by fine-tuning.
- Identity-level train/test split to reduce frame leakage.
- Confusion matrix and classification report.
- Grad-CAM, feature-map inspection, and occlusion-sensitivity analysis.
- Mixed-precision training for GPU environments.

## Repository structure

```text
.
├── notebooks/
│   └── deepfake_detection_xception.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## Run the experiment

The notebook was designed for a GPU-backed Kaggle environment and expects extracted FaceForensics++ frames arranged into `real/` and `fake/` directories.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Update `DATASET_ROOT` in the notebook before running it.

## Evaluation note

The recorded experiment reported approximately 88% precision. This result should be interpreted only for the documented split and preprocessing pipeline; it is not evidence of general performance on unseen generators, compression levels, or real-world media.

## Responsible use

This repository is an educational prototype, not a forensic product. Predictions should not be used as the sole basis for moderation, attribution, or legal decisions.

## Next steps

- Export a reproducible metrics report and confusion matrix.
- Add dataset checksums and experiment tracking.
- Evaluate cross-dataset generalization.
- Package inference as a small API or demo.

## License and data

No license is granted for the dataset or third-party media. Verify the original dataset terms before reproducing or redistributing the experiment.
