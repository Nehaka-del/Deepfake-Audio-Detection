# AI-Based Deepfake Audio Detection Using Deep Neural Networks

## Member 1 - Dataset Preparation and Audio Preprocessing

## Dataset

ASVspoof 2019 Logical Access (LA)

A custom subset containing 17,482 audio recordings.

Training: 5,160
Development: 5,000
Evaluation: 7,322

Bonafide recordings: 4,080
Spoof recordings: 13,402

## Label Mapping

0 = Bonafide (Real)
1 = Spoof (Fake)

## Audio Preprocessing

- Audio loading using Librosa
- Mono channel conversion
- Resampling to 16,000 Hz
- Fixed duration of 4 seconds
- Zero padding for short recordings
- Truncation for long recordings

## Feature Extraction

### MFCC

Number of coefficients: 40
Time frames: 251
CNN input shape: (40, 251, 1)

### Log-Mel Spectrogram

Mel frequency bands: 128
Time frames: 251
CNN input shape: (128, 251, 1)

## Signal Processing Parameters

FFT size: 512
Window length: 400
Hop length: 256

## Normalization

Per-frequency-band Z-score normalization.

Mean and standard deviation were calculated using
training recordings only.

The same statistics are applied to development,
evaluation and newly uploaded audio.

## Quality Assurance

- Feature dimension verification
- Numerical validity verification
- Audio ID and label alignment
- Audio ID overlap verification
- Speaker overlap verification
- Google Drive persistence verification
- Normalization quality verification
- SHA-256 verification during feature export

## Instructions for Member 2

Use the normalized NumPy arrays for CNN training.

Do not repeat feature extraction or normalization.

Use TRAIN for model training.
Use DEV for validation and threshold selection.
Use EVAL only for final evaluation.

Train separate MFCC-CNN and Log-Mel-CNN models
using comparable experimental settings.

## Instructions for Member 3

Use preprocessing.py and preprocessing_config.json
for uploaded audio preprocessing.

Use normalization.npz to apply the original
training normalization statistics.

Add the batch and channel dimensions before inference.

Use the trained models and decision thresholds
provided by Member 2.

## Limitations

- This dataset is a custom subset of ASVspoof 2019 LA.
- The complete official benchmark was not used.
- Development and evaluation sets are imbalanced.
- Audio is restricted to a four-second input.
- The dataset primarily represents logical-access attacks.
- Generalization to unseen real-world audio requires testing.
- Model accuracy has not yet been established.

## Implementation Tools

Python
Google Colab
Google Drive
NumPy
Pandas
Librosa
SoundFile
Matplotlib

## Status

Dataset preparation and preprocessing completed.
CNN training and frontend integration are subsequent stages.