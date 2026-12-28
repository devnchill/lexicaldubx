https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M
https://github.com/SYSTRAN/faster-whisper
https://github.com/ai4bharat/IndicTrans2

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
python main.py transcribe --input input.m4a --output segments.json
python main.py translate --segments segments.json --source-lang eng_Latn --target-lang kan_Knda
python main.py generate-voice --segments segments.json --output indic_tts_out.wav
```

Run `python main.py <command> --help` to see all available options (models, devices,
generation settings, custom prompt, and voice description).
