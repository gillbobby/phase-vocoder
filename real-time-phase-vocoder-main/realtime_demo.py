import time
import argparse
import sounddevice as sd
from phase_vocoder.realtime import RealTimePhaseVocoder

def main():
    parser = argparse.ArgumentParser(description="Real-time pitch shifting")
    parser.add_argument("--semitones", type=int, default=0, help="Pitch shift in semitones (e.g., -4 = deeper voice, +4 = higher voice)")
    args = parser.parse_args()

    # Convert semitones to linear pitch shift factor
    pitch_shift = 2 ** (args.semitones / 12)

    pv = RealTimePhaseVocoder(
        frame_len=1024,
        hop_len=256,
        sample_rate=44100,
        pitch_shift=pitch_shift,
        channels=1
    )

    print(f"🎧 Starting real-time pitch shifting (semitones = {args.semitones}, factor = {pitch_shift:.3f})")
    print("🎤 Speak into the mic. Press Ctrl+C to stop.")

    try:
        pv.start()
        while True:
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n🛑 Stopped")

if __name__ == "__main__":
    main()