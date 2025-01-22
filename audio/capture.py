import matplotlib.pyplot as plt
import sounddevice as sd


class AudioCapture:
    def __init__(self, sample_rate=44100, channels=2):
        self.sample_rate = sample_rate
        self.channels = channels
        plt.ion()  # Enable interactive mode
        self.fig, self.ax = plt.subplots()
        self.line, = self.ax.plot([], [])
        self.ax.set_ylim(-1, 1)
        self.ax.set_xlim(0, 1000)
        self.ax.grid(True)
        self.ax.set_title('Audio Waveform')
        self.ax.set_xlabel('Sample')
        self.ax.set_ylabel('Amplitude')

    def process_audio(self, indata, frames, time, status):
        if status:
            print(f"Stream callback error: {status}")
        self.line.set_data(range(len(indata)), indata[:, 0])
        self.fig.canvas.draw()
        plt.pause(0.001)

    def start_stream(self):
        try:
            self.stream = sd.InputStream(
                channels=self.channels,
                samplerate=self.sample_rate,
                callback=self.process_audio  # Direct callback to process_audio
            )
            self.stream.start()
            plt.show()
        except Exception as e:
            print(f"Error starting stream: {e}")
        finally:
            if hasattr(self, 'stream'):
                self.stream.stop()
                self.stream.close()
