import librosa
import numpy as np
from scipy.fft import fft


class AudioProcessor:

    def __init__(self, sample_rate=44100, energy_threshold=0.1):
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold

    def detect_sound(self, data):
        print("Detecting sound...")
        energy = np.sum(data ** 2) / len(data)
        return energy > self.energy_threshold

    def extract_features(self, data):
        print("Extracting features...")

        if not self.detect_sound(data):
            return None

        # Convert to mono if stereo
        if len(data.shape) > 1:
            print("Converting to mono...")
            data = np.mean(data, axis=1)

        # FFT: Finding the patterns in sound.
        fft_features = np.abs(fft(data))

        # MFCCs
        mfcc = librosa.feature.mfcc(y=data, sr=self.sample_rate)

        # Energy
        energy = np.sum(data ** 2)

        return {
            'fft': fft_features,
            'mfcc': mfcc,
            'energy': energy
        }
