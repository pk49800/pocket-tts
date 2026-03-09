import io
import logging
import tempfile
import threading
from pathlib import Path

import gradio as gr
import numpy as np

from pocket_tts.data.audio import stream_audio_chunks
from pocket_tts.default_parameters import (
    DEFAULT_AUDIO_PROMPT,
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_FRAMES_AFTER_EOS,
    DEFAULT_LSD_DECODE_STEPS,
    DEFAULT_NOISE_CLAMP,
    DEFAULT_TEMPERATURE,
    DEFAULT_VARIANT,
)
from pocket_tts.models.tts_model import TTSModel, export_model_state
from pocket_tts.utils.logging_utils import enable_logging
from pocket_tts.utils.utils import PREDEFINED_VOICES, size_of_dict

logger = logging.getLogger(__name__)

tts_model: TTSModel | None = None
global_model_state = None
voice_cache = {}

DEFAULT_VOICES_DIR = Path(__file__).parent / "scripts" / "default_voices"


def get_local_voices() -> dict[str, Path]:
    """Dynamically load voice files from the local default_voices directory."""
    voices = {}
    if DEFAULT_VOICES_DIR.exists():
        for voice_file in DEFAULT_VOICES_DIR.glob("*.safetensors"):
            voice_name = voice_file.stem
            voices[voice_name] = voice_file
    return voices


def load_model_and_voices(config: str = DEFAULT_VARIANT, voice: str = DEFAULT_AUDIO_PROMPT):
    global tts_model, global_model_state, voice_cache

    if tts_model is None:
        enable_logging("pocket_tts", logging.INFO)
        logger.info("Loading TTS model...")
        tts_model = TTSModel.load_model(
            config=config,
            temp=DEFAULT_TEMPERATURE,
            lsd_decode_steps=DEFAULT_LSD_DECODE_STEPS,
            noise_clamp=DEFAULT_NOISE_CLAMP,
            eos_threshold=DEFAULT_EOS_THRESHOLD,
        )
        logger.info("Model loaded successfully")

    voice_key = voice if voice else DEFAULT_AUDIO_PROMPT
    if voice_key not in voice_cache:
        logger.info(f"Loading voice: {voice_key}")
        voice_path = get_voice_path(voice_key)
        voice_cache[voice_key] = tts_model.get_state_for_audio_prompt(voice_path)
        logger.info(f"Voice '{voice_key}' loaded and cached")

    return voice_cache[voice_key]


def generate_speech(text: str, voice: str, voice_url: str, voice_file, seed: int):
    if not text.strip():
        return None, "Please enter some text to generate."

    try:
        voice_source = None
        if voice_file is not None:
            voice_source = voice_file.name
            logger.info(f"Using uploaded voice file: {voice_source}")
        elif voice_url and voice_url.strip():
            voice_source = voice_url.strip()
            logger.info(f"Using voice URL: {voice_source}")
        elif voice:
            voice_source = get_voice_path(voice)
            logger.info(f"Using voice: {voice_source}")

        model_state = load_model_and_voices(voice=voice_source or DEFAULT_AUDIO_PROMPT)

        seed_value = None if seed == 0 else seed

        audio_chunks = []
        for chunk in tts_model.generate_audio_stream(
            model_state=model_state, text_to_generate=text, seed=seed_value
        ):
            audio_chunks.append(chunk.numpy())

        if not audio_chunks:
            return None, "No audio was generated."

        audio = np.concatenate(audio_chunks)
        audio = (audio * 32767).astype(np.int16)

        sample_rate = tts_model.sample_rate

        return (sample_rate, audio), f"Generated {len(audio) / sample_rate:.2f}s of audio"

    except Exception as e:
        logger.error(f"Error generating speech: {e}")
        return None, f"Error: {str(e)}"


def get_voice_choices():
    """Get all available voices from local directory and predefined voices."""
    local_voices = get_local_voices()
    choices = list(local_voices.keys())
    for name in PREDEFINED_VOICES.keys():
        if name not in choices:
            choices.append(name)
    return choices


def get_voice_path(voice_name: str) -> str:
    """Get the full path or URL for a voice."""
    local_voices = get_local_voices()
    if voice_name in local_voices:
        return str(local_voices[voice_name])
    if voice_name in PREDEFINED_VOICES:
        return PREDEFINED_VOICES[voice_name]
    return voice_name


def create_gradio_app():
    voice_choices = get_voice_choices()

    with gr.Blocks(title="Pocket TTS") as demo:
        gr.Markdown("# Pocket TTS")
        gr.Markdown("CPU-based text-to-speech generation with voice cloning support")

        with gr.Row():
            with gr.Column(scale=3):
                text_input = gr.Textbox(
                    label="Text to synthesize",
                    placeholder="Enter your text here...",
                    lines=4,
                    value="Hello world. I am Kyutai's Pocket TTS. I'm fast enough to run on small CPUs.",
                )

                with gr.Row():
                    voice_dropdown = gr.Dropdown(
                        choices=voice_choices,
                        label="Select Voice",
                        value=voice_choices[0] if voice_choices else None,
                    )
                    voice_url = gr.Textbox(
                        label="Or enter voice URL",
                        placeholder="hf://..., https://..., or leave empty",
                        scale=2,
                    )

                voice_file = gr.File(
                    label="Or upload audio for voice cloning (WAV, MP3, FLAC)",
                    file_count="single",
                    file_types=["audio"],
                )

                seed_input = gr.Number(
                    label="Seed (0 = random)",
                    value=0,
                    minimum=0,
                    info="Set to 0 for random, or a number to reproduce same result",
                )

                generate_btn = gr.Button("Generate Speech", variant="primary")

            with gr.Column(scale=2):
                audio_output = gr.Audio(label="Generated Audio", type="numpy")
                status_output = gr.Textbox(label="Status", interactive=False)

        generate_btn.click(
            fn=generate_speech,
            inputs=[text_input, voice_dropdown, voice_url, voice_file, seed_input],
            outputs=[audio_output, status_output],
        )

        gr.Markdown("---")
        gr.Markdown("### Available Voices")
        gr.Markdown(", ".join([f"`{v}`" for v in voice_choices]))

    return demo


def main():
    demo = create_gradio_app()
    demo.launch(server_name="0.0.0.0", server_port=8000, show_error=True)


if __name__ == "__main__":
    main()
