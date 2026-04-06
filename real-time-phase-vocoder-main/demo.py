import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from phase_vocoder.core import PhaseVocoder
from scipy.signal import resample

def main():
    input_file = "examples/original.wav"
    output_file = "examples/pitch_shifted.wav"
    semitones = 4  # Positive = pitch up

    # Load input
    audio, sr = sf.read(input_file)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)  # Convert to mono

    print(f"Input loaded: {len(audio)/sr:.2f}s, max amplitude = {np.max(audio):.3f}")

    shift_factor = 2 ** (semitones / 12)
    print(f"Shifting up by {semitones} semitones (factor = {shift_factor:.3f})")

 
    pv = PhaseVocoder(
        frame_len=1024,
        hop_len=256,
        pitch_shift=shift_factor  
    )
    stretched = pv.process(audio)
    print(f"Stretched duration: {len(stretched)/sr:.2f}s")

    # Resample back to original duration (pitch shift)
    shifted = resample(stretched, num=int(len(stretched) / shift_factor))
    shifted = shifted / np.max(np.abs(shifted)) * 0.8  # Normalize
    print(f"Shifted final duration: {len(shifted)/sr:.2f}s")

    # Save output
    sf.write(output_file, shifted, sr)
    print(f"💾 Saved pitch-shifted output to {output_file}")

    plt.figure(figsize=(12, 8))

    # Time-domain comparison
    plt.subplot(2, 1, 1)
    plt.title("Waveform Comparison")
    plt.plot(audio[:2000], label="Original")
    plt.plot(shifted[:2000], label="Shifted", alpha=0.7)
    plt.legend()
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")

    # Spectrogram of shifted signal
    plt.subplot(2, 1, 2)
    plt.specgram(shifted[:sr], Fs=sr, NFFT=512, noverlap=256)
    plt.title("Pitch-Shifted Spectrogram")
    plt.ylim(0, 5000)
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")

    plt.tight_layout()
    plt.savefig("examples/diagnostics.png")
    print("📊 Saved plot to examples/diagnostics.png")
    plt.show()

if __name__ == "__main__":
    main()
