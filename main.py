import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from audio.capture import AudioCapture
from data_collection import DataCollector
from ml.classifier import SoundClassifier


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


def main():
    print("Loading model...")
    classifier = SoundClassifier()
    classifier.load('model.joblib')
    capture = AudioCapture(sample_rate=44100, channels=2)
    capture.classifier = classifier
    collector = DataCollector()

    print("AudioWatch starting...")
    print("1. Monitor and classify audio")
    print("2. Record sample")

    choice = input("Choose: ")

    if choice == '1':
        capture.start_stream()
        # input("Press Enter to stop...")
    elif choice == '2':
        label = input("Sound label: ")
        DataCollector().record_sample(5, label)

    capture = AudioCapture()
    capture.start_stream()

    input("Press Enter to stop...")


def demonstrate_fft():
    print("Demonstrating FFT")
    # Generate sample sounds
    t = np.linspace(0, 1, 1000)
    bird_chirp = signal.chirp(t, f0=2000, f1=4000, t1=1)
    gunshot = np.exp(-10 * t) * np.random.randn(1000)

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 8))

    # Plot bird chirp
    ax1.plot(t[:100], bird_chirp[:100])
    ax1.set_title('Bird Chirp Waveform')
    ax2.plot(np.abs(np.fft.fft(bird_chirp))[:100])
    ax2.set_title('Bird Chirp FFT')

    # Plot gunshot
    ax3.plot(t[:100], gunshot[:100])
    ax3.set_title('Gunshot Waveform')
    ax4.plot(np.abs(np.fft.fft(gunshot))[:100])
    ax4.set_title('Gunshot FFT')

    plt.tight_layout()
    plt.show()


def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')
    demonstrate_fft()
    input("Press Enter to continue...")


if __name__ == "__main__":
    clear_console()
    print_hi('AudioWatch user')
    main()
