"""Audio dubbing pipeline utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_CUDA_DEVICE = "cuda:0"
DEFAULT_DESCRIPTION = (
    "A clear, neutral speaker delivers the speech at a moderate speed and pitch "
    "with a slightly expressive tone. The recording is of very high quality, "
    "with the speaker's voice sounding clear and very close up."
)
DEFAULT_DEVICE = "cpu"
DEFAULT_INPUT_PATH = Path("input.m4a")
DEFAULT_MAX_LENGTH = 256
DEFAULT_NUM_BEAMS = 5
DEFAULT_SEGMENTS_PATH = Path("segments.json")
DEFAULT_SOURCE_LANG = "eng_Latn"
DEFAULT_TARGET_LANG = "kan_Knda"
DEFAULT_TRANSCRIBE_MODEL = "small.en"
DEFAULT_TRANSLATION_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
DEFAULT_TTS_MODEL = "ai4bharat/indic-parler-tts"
DEFAULT_TTS_OUTPUT_PATH = Path("indic_tts_out.wav")
DEFAULT_WHISPER_DEVICE = "cpu"


class PipelineError(RuntimeError):
    """Error raised by the dubbing pipeline."""


@dataclass(slots=True)
class TranscribeConfig:
    """Configuration for audio transcription.

    Args:
        compute_type (str): Compute type used by the Whisper model.
        device (str): Device used for transcription.
        input_path (Path): Path to the input audio file.
        model_name (str): Whisper model name or path.
        output_path (Path): Path where transcribed segments are written.

    """

    compute_type: str = DEFAULT_COMPUTE_TYPE
    device: str = DEFAULT_WHISPER_DEVICE
    input_path: Path = DEFAULT_INPUT_PATH
    model_name: str = DEFAULT_TRANSCRIBE_MODEL
    output_path: Path = DEFAULT_SEGMENTS_PATH


@dataclass(slots=True)
class TranslateConfig:
    """Configuration for segment translation.

    Args:
        max_length (int): Maximum generation length for translated tokens.
        model_name (str): Translation model name or path.
        num_beams (int): Number of beams used during generation.
        segments_path (Path): Path to the JSON segments file.
        source_lang (str): Source language code.
        target_lang (str): Target language code.

    """

    max_length: int = DEFAULT_MAX_LENGTH
    model_name: str = DEFAULT_TRANSLATION_MODEL
    num_beams: int = DEFAULT_NUM_BEAMS
    segments_path: Path = DEFAULT_SEGMENTS_PATH
    source_lang: str = DEFAULT_SOURCE_LANG
    target_lang: str = DEFAULT_TARGET_LANG


@dataclass(slots=True)
class VoiceGenerationConfig:
    """Configuration for speech synthesis.

    Args:
        description (str): Voice description used to condition the TTS model.
        device (str, optional): Device used for inference. Defaults to CUDA
            when available, otherwise CPU.
        model_name (str): TTS model name or path.
        output_path (Path): Path where generated audio is written.
        prompt (str, optional): Text to synthesize. Defaults to the translated
            text from the segments file when not provided.
        segments_path (Path): Path to the JSON segments file.

    """

    description: str = DEFAULT_DESCRIPTION
    device: str | None = None
    model_name: str = DEFAULT_TTS_MODEL
    output_path: Path = DEFAULT_TTS_OUTPUT_PATH
    prompt: str | None = None
    segments_path: Path = DEFAULT_SEGMENTS_PATH


def load_segments(path: Path) -> list[dict[str, Any]]:
    """Load segment records from a JSON file.

    Args:
        path (Path): Path to the JSON segments file.

    Returns:
        list[dict[str, Any]]: The parsed segment records.

    Raises:
        PipelineError: If the file cannot be read or contains invalid data.

    """
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as error:
        raise PipelineError(f"Segments file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise PipelineError(f"Segments file is not valid JSON: {path}") from error
    except OSError as error:
        raise PipelineError(f"Could not read segments file: {path}") from error

    if not isinstance(data, list):
        raise PipelineError(f"Segments file must contain a JSON list: {path}")

    return data


def save_segments(path: Path, segments: list[dict[str, Any]]) -> None:
    """Save segment records to a JSON file.

    Args:
        path (Path): Path where the JSON data should be written.
        segments (list[dict[str, Any]]): Segment records to serialize.

    Raises:
        PipelineError: If the file cannot be written.

    """
    try:
        with path.open("w", encoding="utf-8") as file:
            json.dump(segments, file, ensure_ascii=False, indent=2)
    except OSError as error:
        raise PipelineError(f"Could not write segments file: {path}") from error


def transcribe(config: TranscribeConfig) -> list[dict[str, Any]]:
    """Transcribe an audio file into timed text segments.

    Args:
        config (TranscribeConfig): Transcription settings.

    Returns:
        list[dict[str, Any]]: The transcribed segment records.

    Raises:
        PipelineError: If the input file is missing, transcription fails, or
            results cannot be saved.

    """
    if not config.input_path.exists():
        raise PipelineError(f"Input audio file not found: {config.input_path}")

    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise PipelineError(
            "Missing dependency 'faster-whisper'. Install project requirements first."
        ) from error

    try:
        model = WhisperModel(
            config.model_name,
            compute_type=config.compute_type,
            device=config.device,
        )
        segments, _ = model.transcribe(str(config.input_path))
    except Exception as error:  # noqa: BLE001
        raise PipelineError(f"Transcription failed: {error}") from error

    data = [
        {"start": segment.start, "end": segment.end, "text": segment.text.strip()}
        for segment in segments
    ]
    save_segments(config.output_path, data)
    return data


def translate(config: TranslateConfig) -> list[dict[str, Any]]:
    """Translate segment text using the configured translation model.

    Args:
        config (TranslateConfig): Translation settings.

    Returns:
        list[dict[str, Any]]: The updated segment records.

    Raises:
        PipelineError: If segments are invalid, translation fails, or results
            cannot be saved.

    """
    segments = load_segments(config.segments_path)
    if not segments:
        raise PipelineError(f"No segments found in {config.segments_path}")

    texts = _extract_texts(segments)

    try:
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as error:
        raise PipelineError(
            "Missing translation dependencies. Install project requirements first."
        ) from error

    try:
        processor = IndicProcessor(inference=True)
        batch = processor.preprocess_batch(
            texts,
            src_lang=config.source_lang,
            tgt_lang=config.target_lang,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=True,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
        )
        inputs = tokenizer(
            batch,
            padding=True,
            return_tensors="pt",
            truncation=True,
        )
        output = model.generate(
            **inputs,
            max_length=config.max_length,
            num_beams=config.num_beams,
            use_cache=False,
        )
        decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
        translated = processor.postprocess_batch(decoded, lang=config.target_lang)
    except Exception as error:  # noqa: BLE001
        raise PipelineError(f"Translation failed: {error}") from error

    if len(translated) != len(segments):
        raise PipelineError(
            "Translation output count does not match the number of segments."
        )

    for segment, text in zip(segments, translated):
        segment["translated"] = text
        print(text)

    save_segments(config.segments_path, segments)
    return segments


def generate_voice(config: VoiceGenerationConfig) -> Path:
    """Generate speech audio from translated text or an explicit prompt.

    Args:
        config (VoiceGenerationConfig): Speech synthesis settings.

    Returns:
        Path: The path to the generated audio file.

    Raises:
        PipelineError: If required input is missing or synthesis fails.

    """
    prompt = _resolve_prompt(config)

    try:
        import soundfile as sf
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
    except ImportError as error:
        raise PipelineError(
            "Missing TTS dependencies. Install project requirements first."
        ) from error

    device = config.device or (
        DEFAULT_CUDA_DEVICE if torch.cuda.is_available() else DEFAULT_DEVICE
    )

    try:
        model = ParlerTTSForConditionalGeneration.from_pretrained(config.model_name).to(
            device
        )
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        description_tokenizer = AutoTokenizer.from_pretrained(
            model.config.text_encoder._name_or_path
        )

        description_inputs = description_tokenizer(
            config.description,
            return_tensors="pt",
        ).to(device)
        prompt_inputs = tokenizer(prompt, return_tensors="pt").to(device)

        generation = model.generate(
            attention_mask=description_inputs.attention_mask,
            input_ids=description_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
        )
        audio = generation.cpu().numpy().squeeze()
        sf.write(str(config.output_path), audio, model.config.sampling_rate)
    except Exception as error:  # noqa: BLE001
        raise PipelineError(f"Voice generation failed: {error}") from error

    return config.output_path


def _extract_texts(segments: list[dict[str, Any]]) -> list[str]:
    """Extract source text values from segment records.

    Args:
        segments (list[dict[str, Any]]): Segment records containing text.

    Returns:
        list[str]: The extracted text values.

    Raises:
        PipelineError: If any segment is missing a valid text value.

    """
    texts: list[str] = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise PipelineError(f"Segment at index {index} must be a JSON object.")
        text = segment.get("text")
        if not isinstance(text, str) or not text.strip():
            raise PipelineError(
                f"Segment at index {index} is missing a non-empty 'text' value."
            )
        texts.append(text)
    return texts


def _resolve_prompt(config: VoiceGenerationConfig) -> str:
    """Resolve the prompt text used for speech synthesis.

    Args:
        config (VoiceGenerationConfig): Speech synthesis settings.

    Returns:
        str: The prompt text to synthesize.

    Raises:
        PipelineError: If no prompt can be resolved.

    """
    if config.prompt and config.prompt.strip():
        return config.prompt.strip()

    segments = load_segments(config.segments_path)
    translated_parts = [
        segment["translated"].strip()
        for segment in segments
        if isinstance(segment, dict)
        and isinstance(segment.get("translated"), str)
        and segment["translated"].strip()
    ]
    if translated_parts:
        return " ".join(translated_parts)

    raise PipelineError(
        "No prompt provided and no translated segments were found. "
        "Run translation first or pass --prompt."
    )
