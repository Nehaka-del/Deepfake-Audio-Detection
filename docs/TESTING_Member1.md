# Member 1 - Preprocessing Testing Report

## Project
AI-Based Deepfake Audio Detection Using Deep Neural Networks

## Testing Environment

- Operating System: Windows
- Python: 3.13.12
- Environment: Python virtual environment
- Testing Framework: Pytest 9.2.0
- NumPy: 2.5.5
- Librosa: 1.1.0
- SoundFile: 0.14.0
- SciPy: 1.18.1

## Test Results

Total Tests: 12
Passed: 12
Failed: 0
Pass Rate: 100%
Execution Time: 14.42 seconds

| Test | Result |
|---|---|
| Audio loading | PASSED |
| Short audio padding | PASSED |
| Long audio truncation | PASSED |
| Stereo-to-mono conversion | PASSED |
| Audio resampling | PASSED |
| MFCC dimensions and datatype | PASSED |
| Log-Mel dimensions and datatype | PASSED |
| Combined feature extraction | PASSED |
| Numerical validity | PASSED |
| Normalization statistics | PASSED |
| Normalized CNN input | PASSED |
| Invalid audio handling | PASSED |

## Reproduce the Tests

Run the following commands from the repository root:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-preprocessing.txt
    python -m pytest tests/test_preprocessing.py -v

## Verified CNN Input Dimensions

- MFCC: (1, 40, 251, 1)
- Log-Mel: (1, 128, 251, 1)

## Testing Methodology

Synthetic audio recordings were generated during testing.
The original dataset is not required to execute these tests.
Saved training normalization statistics were used to verify
normalized CNN input dimensions and numerical validity.

## Limitations

- These tests verify preprocessing functionality.
- Synthetic audio does not represent all real-world recordings.
- CNN classification accuracy is not measured by these tests.
- Local dependency versions differ from the original Colab environment.
- Exact numerical equivalence with Colab has not been established.
- The dependency snapshot is specific to the tested Windows environment.

## Conclusion

All 12 automated preprocessing tests passed successfully.
The preprocessing pipeline passed the local functional checks
and is ready for subsequent model and frontend integration testing.
