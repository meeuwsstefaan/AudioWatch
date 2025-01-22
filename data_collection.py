import json
import os
from datetime import datetime

import sounddevice as sd

from audio.processor import AudioProcessor


def record_sample(self, duration, label):
    print(f"Recording {label}...")
    data = sd.rec(int(duration * 44100), 44100, 2)
    sd.wait()

    features = self.processor.extract_features(data)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    sample_data = {
        'label': label,
        'timestamp': timestamp,
        'features': {
            'fft': features['fft'].tolist(),
            'mfcc': features['mfcc'].tolist(),
            'energy': float(features['energy'])
        }
    }

    filename = f"{label}_{timestamp}.json"
    with open(os.path.join(self.save_dir, filename), 'w') as f:
        json.dump(sample_data, f)


class DataCollector:

    def __init__(self, save_dir='collected_data'):
        self.save_dir = save_dir
        self.processor = AudioProcessor()
        os.makedirs(save_dir, exist_ok=True)

    def record_sample(self, duration, label):
        print(f"Recording {label}...")
        data = sd.rec(int(duration * 44100), 44100, 2)
        sd.wait()

        features = self.processor.extract_features(data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        sample_data = {
            'label': label,
            'timestamp': timestamp,
            'features': features
        }

        filename = f"{label}_{timestamp}.json"
        with open(os.path.join(self.save_dir, filename), 'w') as f:
            json.dump(sample_data, f)
