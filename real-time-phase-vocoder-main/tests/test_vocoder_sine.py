import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from phase_vocoder.core import PhaseVocoder
from scipy.signal import spectrogram

def generate_test_sine(freq=440, duration=2.0, sr=44100):
    """Generate a clean sine wave test signal"""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.5 * np.sin(2 * np.pi * freq * t)

def analyze_signal(signal, sr, title):
    """Analyze and plot signal characteristics"""

    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(signal[:2000])
    plt.title(f"{title} - Waveform")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    

    plt.subplot(2, 1, 2)
    f, t, Sxx = spectrogram(signal, fs=sr, nperseg=1024)
    plt.pcolormesh(t, f, 10*np.log10(Sxx), shading='auto')
    plt.title(f"{title} - Spectrogram")
    plt.ylabel("Frequency [Hz]")
    plt.xlabel("Time [sec]")
    plt.ylim(0, 2000)
    plt.colorbar(label="Intensity [dB]")
    
    plt.tight_layout()
    plt.savefig(f"{title.lower().replace(' ', '_')}_analysis.png")
    plt.show()

def main():
    # Test configuration
    sr = 44100
    duration = 2.0
    freq = 440  
    semitones = 4  # Shift up by 4 semitones
    
    x = generate_test_sine(freq, duration, sr)
    sf.write("sine_original.wav", x, sr)
    
    shift_factor = 2 ** (semitones / 12)
    print(f"Shifting up by {semitones} semitones (factor: {shift_factor:.3f})")

    pv = PhaseVocoder(
        frame_len=1024,  # Smaller frame for pure tones
        hop_len=256,
        sample_rate=sr,
        pitch_shift=shift_factor 
    )
    stretched = pv.process(x)

    y = resample(stretched, num=int(len(stretched) / shift_factor))

    y = y / np.max(np.abs(y)) * 0.8
    sf.write("sine_shifted.wav", y, sr)
    
    expected_freq = freq * shift_factor
    print(f"Expected frequency: {expected_freq:.1f} Hz")
    
    analyze_signal(x, sr, "Original Sine")
    analyze_signal(y, sr, "Shifted Sine")
    
    spectrum = np.abs(np.fft.rfft(y[:sr]))
    freqs = np.fft.rfftfreq(len(y[:sr]), 1/sr)
    measured_freq = freqs[np.argmax(spectrum)]
    print(f"Measured frequency: {measured_freq:.1f} Hz")
    print(f"Error: {abs(measured_freq - expected_freq):.1f} Hz")
    
    print("\nDone. Saved:")
    print("- sine_original.wav (440 Hz)")
    print("- sine_shifted.wav (~554 Hz)")
    print("- Analysis plots")

if __name__ == "__main__":
    from scipy.signal import resample
    main()