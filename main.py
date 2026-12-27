import json
import sys


def save(data):
    with open("segments.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def transcribe():
    from faster_whisper import WhisperModel

    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe("input.m4a")
    save([{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments])


def translate():
    from IndicTransToolkit.processor import IndicProcessor

    with open("segments.json", encoding="utf-8") as f:
        data = json.load(f)

    processor = IndicProcessor(inference=True)
    batch = processor.preprocess_batch(
        [d["text"] for d in data], src_lang="eng_Latn", tgt_lang="kan_Knda"
    )

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    name = "ai4bharat/indictrans2-en-indic-dist-200M"
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True)

    inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
    output = model.generate(**inputs, num_beams=5, max_length=256, use_cache=False)
    decoded = tokenizer.batch_decode(output, skip_special_tokens=True)

    for d, text in zip(data, processor.postprocess_batch(decoded, lang="kan_Knda")):
        d["translated"] = text
        print(text)
    save(data)


if __name__ == "__main__":
    {"transcribe": transcribe, "translate": translate}[sys.argv[1]]()
