
import numpy as np
import librosa

SAMPLE_RATE = 16000
DURATION = 4
NUM_SAMPLES = 64000

N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 256

N_MFCC = 40
N_MELS = 128
N_FRAMES = 251

def preprocess_audio(audio_path):

    audio, sr = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Empty audio recording")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio values")

    if len(audio) < NUM_SAMPLES:

        audio = np.pad(
            audio,
            (0, NUM_SAMPLES - len(audio)),
            mode="constant"
        )

    elif len(audio) > NUM_SAMPLES:

        audio = audio[:NUM_SAMPLES]

    return audio.astype(np.float32)


def extract_mel(audio):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
        center=True
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=1.0,
        top_db=80.0
    )

    return log_mel.astype(np.float32)


def extract_mfcc(audio):

    log_mel = extract_mel(audio)

    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=N_MFCC
    )

    return mfcc.astype(np.float32)


def extract_both_features(audio):

    log_mel = extract_mel(audio)

    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=N_MFCC
    ).astype(np.float32)

    return mfcc, log_mel
