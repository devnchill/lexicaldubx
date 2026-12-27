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


def generate_voice():
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    import soundfile as sf
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        "ai4bharat/indic-parler-tts"
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
    description_tokenizer = AutoTokenizer.from_pretrained(
        model.config.text_encoder._name_or_path
    )

    prompt = "ನೀವು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಎಂಬ ಪದವನ್ನು ಕೇಳಿದಾಗ, ಮನಸ್ಸಿಗೆ ಏನು ಬರುತ್ತದೆ?"
    description = "A kannadiga female speaker with a South Indian accent delivers a slightly expressive and animated speech with a moderate speed and pitch. The recording is of very high quality, with the speaker's voice sounding clear and very close up."

    description_input_ids = description_tokenizer(description, return_tensors="pt").to(
        device
    )
    prompt_input_ids = tokenizer(prompt, return_tensors="pt").to(device)

    generation = model.generate(
        input_ids=description_input_ids.input_ids,
        attention_mask=description_input_ids.attention_mask,
        prompt_input_ids=prompt_input_ids.input_ids,
        prompt_attention_mask=prompt_input_ids.attention_mask,
    )
    audio_arr = generation.cpu().numpy().squeeze()
    sf.write("indic_tts_out.wav", audio_arr, model.config.sampling_rate)


if __name__ == "__main__":
    {
        "transcribe": transcribe,
        "translate": translate,
        "generate_voice": generate_voice,
    }[sys.argv[1]]()
