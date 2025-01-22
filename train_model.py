import json
import os

import numpy as np

from ml.classifier import SoundClassifier


def load_training_data(data_dir):
    print("Loading training data...")
    features = []
    labels = []
    for file in os.listdir(data_dir):
        with open(os.path.join(data_dir, file)) as f:
            data = json.load(f)
            features.append(data['features']['mfcc'].flatten())
            labels.append(data['label'])
    return np.array(features), np.array(labels)


def train():
    print("Training model...")
    features, labels = load_training_data('collected_data')
    classifier = SoundClassifier()
    classifier.train(features, labels)
    classifier.save('model.joblib')


if __name__ == "__main__":
    train()
