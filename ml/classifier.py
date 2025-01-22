import joblib
from sklearn.ensemble import RandomForestClassifier


class SoundClassifier:

    def __init__(self):
        self.model = RandomForestClassifier()
        self.classes = []

    def train(self, features, labels):
        print("Training model...")
        self.classes = list(set(labels))
        self.model.fit(features, labels)

    def predict(self, features):
        print("Predicting...")
        return self.model.predict([features])[0]

    def save(self, filename):
        print("Saving model...")
        joblib.dump(self.model, filename)

    def load(self, filename):
        print("Loading model...")
        self.model = joblib.load(filename)
