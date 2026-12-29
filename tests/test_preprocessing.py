from pathlib import Path

import numpy as np
import soundfile as sf
import pytest

from src.preprocessing import (
    preprocess_audio,
    extract_mfcc,
    extract_mel,
    extract_both_features,
)

ROOT = Path(__file__).resolve().parents[1]


def create_audio(path, duration=4, sr=16000, stereo=False):
    t = np.arange(int(duration * sr)) / sr

    audio = (
        0.5 * np.sin(2 * np.pi * 440 * t)
    ).astype(np.float32)

    if stereo:
        audio = np.column_stack((audio, audio))

    sf.write(str(path), audio, sr)
    return path


@pytest.fixture(scope="module")
def sample_audio(tmp_path_factory):
    folder = tmp_path_factory.mktemp("audio")
    path = create_audio(folder / "sample.wav")
    return preprocess_audio(path)


def test_audio_loading(tmp_path):
    path = create_audio(tmp_path / "sample.wav")
    audio = preprocess_audio(path)

    assert audio.shape == (64000,)
    assert audio.dtype == np.float32


def test_short_audio_padding(tmp_path):
    path = create_audio(
        tmp_path / "short.wav", duration=1
    )

    audio = preprocess_audio(path)

    assert len(audio) == 64000
    assert np.all(audio[16000:] == 0)


def test_long_audio_truncation(tmp_path):
    path = create_audio(
        tmp_path / "long.wav", duration=6
    )

    audio = preprocess_audio(path)

    assert len(audio) == 64000


def test_stereo_to_mono(tmp_path):
    path = create_audio(
        tmp_path / "stereo.wav", stereo=True
    )

    audio = preprocess_audio(path)

    assert audio.ndim == 1
    assert audio.shape == (64000,)


def test_audio_resampling(tmp_path):
    path = create_audio(
        tmp_path / "resample.wav", sr=22050
    )

    audio = preprocess_audio(path)

    assert audio.shape == (64000,)
    assert np.isfinite(audio).all()

    frequency = np.argmax(
        np.abs(np.fft.rfft(audio))
    ) * 16000 / len(audio)

    assert abs(frequency - 440) < 2


def test_mfcc_shape(sample_audio):
    mfcc = extract_mfcc(sample_audio)

    assert mfcc.shape == (40, 251)
    assert mfcc.dtype == np.float32


def test_logmel_shape(sample_audio):
    mel = extract_mel(sample_audio)

    assert mel.shape == (128, 251)
    assert mel.dtype == np.float32


def test_combined_feature_extraction(sample_audio):
    mfcc, mel = extract_both_features(sample_audio)

    np.testing.assert_allclose(
        mfcc, extract_mfcc(sample_audio)
    )

    np.testing.assert_allclose(
        mel, extract_mel(sample_audio)
    )


def test_feature_numerical_validity(sample_audio):
    mfcc, mel = extract_both_features(sample_audio)

    assert np.isfinite(mfcc).all()
    assert np.isfinite(mel).all()


def test_normalization_statistics():
    path = ROOT / "features" / "normalization.npz"

    with np.load(path, allow_pickle=False) as data:
        for name, size in [("mfcc", 40), ("mel", 128)]:
            mean = data[f"{name}_mean"]
            std = data[f"{name}_std"]

            assert mean.shape == (size,)
            assert std.shape == (size,)
            assert np.isfinite(mean).all()
            assert np.isfinite(std).all()
            assert np.all(std > 0)


def test_normalized_cnn_input(sample_audio):
    mfcc, mel = extract_both_features(sample_audio)

    path = ROOT / "features" / "normalization.npz"

    with np.load(path, allow_pickle=False) as data:
        mfcc = (
            mfcc - data["mfcc_mean"][:, None]
        ) / data["mfcc_std"][:, None]

        mel = (
            mel - data["mel_mean"][:, None]
        ) / data["mel_std"][:, None]

    mfcc = mfcc.astype(np.float32)[None, :, :, None]
    mel = mel.astype(np.float32)[None, :, :, None]

    assert mfcc.shape == (1, 40, 251, 1)
    assert mel.shape == (1, 128, 251, 1)

    assert np.isfinite(mfcc).all()
    assert np.isfinite(mel).all()


def test_invalid_audio_file(tmp_path):
    path = tmp_path / "invalid.wav"
    path.write_text("This is not valid audio")

    with pytest.raises(Exception):
        preprocess_audio(path)
