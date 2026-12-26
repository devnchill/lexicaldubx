import json
from IndicTransToolkit.processor import IndicProcessor


def translate(segments_file, source_language, target_language):
    with open(segments_file, encoding="utf-8") as f:
        data = json.load(f)

    processor = IndicProcessor(inference=True)
    batch = processor.preprocess_batch(
        [d["text"] for d in data],
        src_lang=source_language,
        tgt_lang=target_language,
    )
    print("1. text prepared", flush=True)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    name = "ai4bharat/indictrans2-en-indic-dist-200M"
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True)
    print("2. model loaded", flush=True)

    inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
    output = model.generate(**inputs, num_beams=5, max_length=256, use_cache=False)
    decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
    print("3. translated", flush=True)

    results = processor.postprocess_batch(decoded, lang=target_language)
    for d, translated in zip(data, results):
        d["translated"] = translated
        print(translated)

    with open(segments_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def transcript(input_file, output_file):
    from faster_whisper import WhisperModel

    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(input_file, beam_size=5)
    data = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)


def main():
    # transcript("input.m4a", "segments.json")
    translate("segments.json", "eng_Latn", "kan_Knda")


if __name__ == "__main__":
    main()
