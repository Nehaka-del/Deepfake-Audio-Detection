# Member 2 - Deepfake Audio Detection using CNN

## 1. Project Overview
Two CNN models were developed for detecting real
and spoof audio recordings using MFCC and Log-Mel
spectrogram features.

## 2. Evaluation Dataset
- Total recordings: 7322
- Bonafide recordings: 1000
- Spoof recordings: 6322
- Training audio ID overlap: 0
- Development audio ID overlap: 0
- Normalization: Training-only statistics

## 3. Finalized Thresholds
- MFCC: 0.9268825054168701
- Log-Mel: 0.8134583234786987

## 4. Final Evaluation Results

| Metric | MFCC CNN | Log-Mel CNN |
|---|---:|---:|
| Accuracy | 62.44% | 62.95% |
| Balanced Accuracy | 77.91% | 78.29% |
| Precision | 99.78% | 99.83% |
| Recall | 56.63% | 57.18% |
| F1-score | 72.25% | 72.71% |
| EER | 14.79% | 18.46% |
| ROC-AUC | 0.9299 | 0.8820 |

Precision, recall and F1-score use spoof as
the positive class.

## 5. Model Selection
Log-Mel CNN was selected using development
dataset performance before final evaluation.

Although MFCC achieved better evaluation EER
and ROC-AUC, the original model selection
was retained to avoid evaluation-based selection.

No retraining or threshold retuning was performed.

## 6. Frontend Integration
Selected model:
models/logmel/logmel_cnn.keras

Input shape: (128, 251, 1)
Threshold: 0.8134583234786987

Label mapping:
- 0: Bonafide (Real)
- 1: Spoof (Fake)

Decision rule:
Score >= threshold: Spoof
Score < threshold: Bonafide

Required files:
- inference_config.json
- preprocessing.py
- preprocessing_config.json
- normalization.npz
- handover_config.json

## 7. Limitations
Both models showed reduced performance on the
evaluation dataset compared to development.

The selected Log-Mel model missed 2707 spoof
recordings at the finalized threshold.

The system is intended for research and academic
demonstration, not production-level authentication.

## 8. Deliverables
- Trained MFCC and Log-Mel CNN models
- Development and evaluation metrics
- Confusion matrices
- ROC curves
- Precision-recall curves
- Model comparison graphs
- Inference configuration
- Preprocessing files
- CNN implementation notebook
## 9. Additional Final Analysis

- Both trained models passed reload and prediction
  consistency tests on 32 evaluation recordings.
- MFCC inference time: 16.53 ms per sample.
- Log-Mel inference time: 21.10 ms per sample.
- Both models contain 110,209 parameters.
- Attack-wise recall was calculated for A07–A19.
- Both models struggled with several unseen attacks.
- EER values are approximate equal-error operating points.
- Log-Mel remains the development-selected model.
- Evaluation results were not used to change thresholds
  or model selection.
- Training scheduler and recovery settings differed
  slightly between the two runs.
- Sigmoid scores are not necessarily calibrated probabilities.
- This system is an academic research prototype.
