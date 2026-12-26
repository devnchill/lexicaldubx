from faster_whisper import WhisperModel
import json


def translate(segments_file, source_language, target_language):
    pass


def transcript(input_file, output_file):
    model_size = "tiny.en"
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(input_file, beam_size=5)
    print(
        "Detected language '%s' with probability %f"
        % (info.language, info.language_probability)
    )
    data = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)


def main():
    transcript("input.m4a", "segments.json")
    translate("segments.json", "en", "kn")


if __name__ == "__main__":
    main()
