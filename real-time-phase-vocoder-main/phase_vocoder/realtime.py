
import numpy as np
import sounddevice as sd
import time
from scipy.signal import get_window
from phase_vocoder.filters import FIRFilterBank

class RealTimePhaseVocoder:
    """Real-time Phase Vocoder for mic input to speaker output."""

    def __init__(self, frame_len=1024, hop_len=256, sample_rate=44100, pitch_shift=1.0, channels=1):

        self.channels = channels
        self.buffer_pos = 0
        self.frame_len = frame_len
        self.hop_len = hop_len
        self.pitch_shift = pitch_shift
        self.sample_rate = sample_rate
        self.stream = None
        self.running = False
        
        self.rate = pitch_shift  # Use this for phase time-stretching
        self.filters = FIRFilterBank(sample_rate=self.sample_rate)

        self.buffer = np.zeros(frame_len, dtype=np.float32)


        self.window = np.sqrt(get_window('hann', frame_len))
        self.synthesis_window = self.window.copy()

        self.prev_phase = np.zeros(frame_len // 2 + 1)
        self.phase_acc = np.zeros(frame_len // 2 + 1)
        self.output_buffer = np.zeros(frame_len * 2)
        self.time_pos = 0.0

    def _callback(self, indata, outdata, frames, time_info, status):
        if status:
            print(f"[Status] {status}")

        in_chunk = indata[:, 0]
        self.buffer[self.buffer_pos:self.buffer_pos + frames] = in_chunk
        self.buffer_pos += frames

        if self.buffer_pos >= self.frame_len:
            print(f"[INFO] Buffer size: {self.buffer_pos}, Max amplitude: {np.max(np.abs(self.buffer)):.3f}")
            processed = self.process(self.buffer)

            if processed.size == 0 or np.max(np.abs(processed)) == 0:
                print("[Vocoder] Silent or empty output — returning zeros")
                outdata[:, 0] = np.zeros(frames)
            else:
                if len(processed) < frames:
                    print("[Warning] Output too short — padding with zeros")
                    processed = np.pad(processed, (0, frames - len(processed)))

                outdata[:, 0] = processed[:frames].astype(np.float32)

            self.buffer[:-frames] = self.buffer[frames:]
            self.buffer_pos -= frames

        else:
            print("[Debug] Buffer underrun — waiting for more input")
            outdata[:, 0] = np.zeros(frames)
            
    def process(self, samples):
        if len(samples) < self.frame_len:
            return np.zeros(self.hop_len, dtype=np.float32)

        # Apply analysis window
        frame = samples[:self.frame_len] * self.window

        # 🔇 Silence detection: skip frame if input is very quiet
        if np.max(np.abs(frame)) < 1e-3:
            self.prev_phase[:] = 0.0
            self.phase_acc[:] = 0.0
            return np.zeros(self.hop_len, dtype=np.float32)

        # FFT
        spectrum = np.fft.rfft(frame)
        mag = np.abs(spectrum)
        phase = np.angle(spectrum)

        # 🚫 Skip resynthesis for frames with no energy
        if np.mean(mag) < 1e-3:
            return np.zeros(self.hop_len, dtype=np.float32)

        # Phase difference
        delta_phase = phase - self.prev_phase
        self.prev_phase = phase

        # Expected phase advance
        omega = 2 * np.pi * np.arange(len(phase)) / self.frame_len
        delta_phase -= omega * self.hop_len
        delta_phase = np.mod(delta_phase + np.pi, 2 * np.pi) - np.pi

        # Accumulate phase
        self.phase_acc += omega * self.hop_len * self.rate + delta_phase * self.rate

        # Resynthesis
        spectrum = mag * np.exp(1j * self.phase_acc)
        output_frame = np.fft.irfft(spectrum, n=self.frame_len)
        output_frame *= self.synthesis_window

        # Overlap-add
        self.output_buffer[:self.frame_len] += output_frame
        output = self.output_buffer[:self.hop_len].copy()
        self.output_buffer[:-self.hop_len] = self.output_buffer[self.hop_len:]
        self.output_buffer[-self.hop_len:] = 0

        return output.astype(np.float32)
    
    def start(self):
        self.stream = sd.Stream(
            samplerate=self.sample_rate,
            blocksize=self.hop_len,
            dtype='float32',
            channels=self.channels,
            callback=self._callback,
            latency='low'
        )
        self.stream.start()
        self.running = True
        print("🎤 Real-time phase vocoder started. Press Ctrl+C or call stop() to stop.")

        try:
            while self.running:
                time.sleep(0.01)
        except KeyboardInterrupt:
            print("🛑 Stopped by user")
            self.stop()

            
    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.running = False
        print("✅ Vocoder stopped.")

        
if __name__ == "__main__":
    rtpv = RealTimePhaseVocoder(
        frame_len=1024,
        hop_len=256,
        # pitch_shift=2 ** (-4 / 12)
        pitch_shift= 0.8
    )
    rtpv.start()
# before sliding buffer processing