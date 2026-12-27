"""Command-line entry point for the dubbing pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline import (
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DESCRIPTION,
    DEFAULT_INPUT_PATH,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_BEAMS,
    DEFAULT_SEGMENTS_PATH,
    DEFAULT_SOURCE_LANG,
    DEFAULT_TARGET_LANG,
    DEFAULT_TRANSCRIBE_MODEL,
    DEFAULT_TRANSLATION_MODEL,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_OUTPUT_PATH,
    DEFAULT_WHISPER_DEVICE,
    PipelineError,
    TranscribeConfig,
    TranslateConfig,
    VoiceGenerationConfig,
    generate_voice,
    transcribe,
    translate,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Returns:
        argparse.ArgumentParser: The configured argument parser.

    """
    parser = argparse.ArgumentParser(description="Run the audio dubbing pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe an audio file into segments.json.",
    )
    transcribe_parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to the input audio file.",
    )
    transcribe_parser.add_argument(
        "--output",
        default=str(DEFAULT_SEGMENTS_PATH),
        help="Path to write the transcribed segments JSON.",
    )
    transcribe_parser.add_argument(
        "--model",
        default=DEFAULT_TRANSCRIBE_MODEL,
        help="Whisper model name or path.",
    )
    transcribe_parser.add_argument(
        "--device",
        default=DEFAULT_WHISPER_DEVICE,
        help="Device to use for transcription (for example: cpu, cuda).",
    )
    transcribe_parser.add_argument(
        "--compute-type",
        default=DEFAULT_COMPUTE_TYPE,
        help="Compute type for faster-whisper (for example: int8, float16).",
    )

    translate_parser = subparsers.add_parser(
        "translate",
        help="Translate segment text and update the segments JSON.",
    )
    translate_parser.add_argument(
        "--segments",
        default=str(DEFAULT_SEGMENTS_PATH),
        help="Path to the segments JSON file.",
    )
    translate_parser.add_argument(
        "--model",
        default=DEFAULT_TRANSLATION_MODEL,
        help="Translation model name or path.",
    )
    translate_parser.add_argument(
        "--source-lang",
        default=DEFAULT_SOURCE_LANG,
        help="Source language code (for example: eng_Latn).",
    )
    translate_parser.add_argument(
        "--target-lang",
        default=DEFAULT_TARGET_LANG,
        help="Target language code (for example: kan_Knda).",
    )
    translate_parser.add_argument(
        "--num-beams",
        default=DEFAULT_NUM_BEAMS,
        type=int,
        help="Number of beams to use during generation.",
    )
    translate_parser.add_argument(
        "--max-length",
        default=DEFAULT_MAX_LENGTH,
        type=int,
        help="Maximum generation length.",
    )

    voice_parser = subparsers.add_parser(
        "generate-voice",
        help="Generate speech audio from translated segments or a prompt.",
    )
    voice_parser.add_argument(
        "--segments",
        default=str(DEFAULT_SEGMENTS_PATH),
        help="Path to the segments JSON file.",
    )
    voice_parser.add_argument(
        "--output",
        default=str(DEFAULT_TTS_OUTPUT_PATH),
        help="Path to write the generated WAV file.",
    )
    voice_parser.add_argument(
        "--model",
        default=DEFAULT_TTS_MODEL,
        help="TTS model name or path.",
    )
    voice_parser.add_argument(
        "--prompt",
        default=None,
        help="Text to synthesize. Defaults to joined translated segments.",
    )
    voice_parser.add_argument(
        "--description",
        default=DEFAULT_DESCRIPTION,
        help="Voice/style description used to condition the TTS model.",
    )
    voice_parser.add_argument(
        "--device",
        default=None,
        help="Device to use for TTS (defaults to CUDA when available).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv (list[str], optional): Command-line arguments. Defaults to sys.argv.

    Returns:
        int: Process exit code.

    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "transcribe":
            segments = transcribe(
                TranscribeConfig(
                    compute_type=args.compute_type,
                    device=args.device,
                    input_path=Path(args.input),
                    model_name=args.model,
                    output_path=Path(args.output),
                )
            )
            print(f"Transcribed {len(segments)} segments to {args.output}")
            return 0

        if args.command == "translate":
            segments = translate(
                TranslateConfig(
                    max_length=args.max_length,
                    model_name=args.model,
                    num_beams=args.num_beams,
                    segments_path=Path(args.segments),
                    source_lang=args.source_lang,
                    target_lang=args.target_lang,
                )
            )
            print(f"Translated {len(segments)} segments in {args.segments}")
            return 0

        if args.command == "generate-voice":
            output_path = generate_voice(
                VoiceGenerationConfig(
                    description=args.description,
                    device=args.device,
                    model_name=args.model,
                    output_path=Path(args.output),
                    prompt=args.prompt,
                    segments_path=Path(args.segments),
                )
            )
            print(f"Generated audio at {output_path}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except PipelineError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
