"""Qwen3-ASR Transcription Module

Uses the Qwen3-ASR models (native transformers "-hf" checkpoints) for
transcription of 30 languages with automatic or forced language detection,
and the Qwen3-ForcedAligner-0.6B for word-level timestamps.

Author:
    Tobias Hallmen <tobias.hallmen@uni-a.de>
Date:
    14.12.2026

"""

import re

import numpy as np
import torch

from discover_utils.interfaces.server_module import Processor
from discover_utils.utils.log_utils import log


INPUT_ID = "audio"
OUTPUT_ID = "transcript"

# Qwen3-ASR language codes (30 languages; the 1.7B model additionally covers
# 22 Chinese dialects through the "zh" code)
_LANGUAGES = [
    "ar", "yue", "zh", "cs", "da", "nl", "en", "fil", "fi", "fr", "de", "el",
    "hi", "hu", "id", "it", "ja", "ko", "mk", "ms", "fa", "pl", "pt", "ro",
    "ru", "es", "sv", "th", "tr", "vi",
]

# The forced aligner only covers a subset of the ASR languages (full names,
# cf. transformers Qwen3ASRProcessor.FORCED_ALIGNER_LANGUAGES). Japanese and
# Korean additionally require the optional "nagisa" / "soynlp" packages.
_ALIGNER_LANGUAGES = {
    "Chinese", "English", "Cantonese", "French", "German", "Italian",
    "Japanese", "Korean", "Portuguese", "Russian", "Spanish",
}

_MODELS = {
    "1.7b": "Qwen/Qwen3-ASR-1.7B-hf",
    "0.6b": "Qwen/Qwen3-ASR-0.6B-hf",
}
_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B-hf"

# The forced aligner supports up to 5 minutes of audio per call; chunk the
# audio below that limit (also keeps generation lengths reasonable).
_MAX_CHUNK_SECONDS = 240
# chunks end at the quietest 100 ms frame within the last _CUT_SEARCH_SECONDS before the limit (a speech pause),
# so no word is cut in half (same idea as the qwen-asr package's split_audio_into_chunks)
_CUT_SEARCH_SECONDS = 20
_CUT_FRAME_SECONDS = 0.1
_TARGET_SAMPLE_RATE = 16000

# Transcripts without sentence punctuation would otherwise become a single
# annotation spanning the whole chunk; split longer segments at word boundaries.
_MAX_SEGMENT_SECONDS = 30.0

# Setting defaults
_default_options = {"model": "1.7b", "language": "auto", "context": ""}


def _normalize_aligner_language(name):
    """Map a detected/forced language name to the forced aligner's canonical name, or None."""
    if not name:
        return None
    for canonical in _ALIGNER_LANGUAGES:
        if name.strip().lower() == canonical.lower():
            return canonical
    return None


class Qwen3ASR(Processor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.options = _default_options | self.options

        # expand model shorthand
        if self.options["model"] not in _MODELS:
            raise ValueError(
                f"Unsupported model {self.options['model']!r}. Supported: {sorted(_MODELS)}"
            )
        self.options["model"] = _MODELS[self.options["model"]]

        # expand string shorthands
        if self.options["language"] == "auto":
            self.options["language"] = None
        elif self.options["language"] not in _LANGUAGES:
            raise ValueError(
                f"Unsupported language {self.options['language']!r}. "
                f"Supported: auto, {_LANGUAGES}"
            )

        # free-text context/hotwords: empty or whitespace-only means "no prompt"
        context = self.options["context"]
        context = str(context).strip() if context is not None else ""
        self.options["context"] = context if context else None

        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.bfloat16
        else:
            log("No CUDA enabled GPU found - falling back to CPU (much slower)")
            self.device = "cpu"
            self.dtype = torch.float32

        self.session_manager = None
        self.length = None
        self._asr = None  # lazily loaded (processor, model)
        self._aligner = None  # lazily loaded (processor, model)

    def process_data(self, ds_manager) -> list:
        import soxr

        self.session_manager = self.get_session_manager(ds_manager)
        meta_data = self.session_manager.input_data[INPUT_ID].meta_data
        self.length = (
            meta_data.duration
            if meta_data.duration
            else meta_data.num_samples / meta_data.sample_rate
        )
        log(f"Audio duration: {self.length:.1f}s")

        audio = np.asarray(self.session_manager.input_data[INPUT_ID].data)
        audio = np.squeeze(audio)
        if audio.ndim > 1:
            audio = audio.mean(axis=0)
        audio = audio.astype(np.float32)
        if np.abs(audio).max() > 1.5:  # integer-scale waveform
            audio = audio / 32768.0

        if meta_data.sample_rate != _TARGET_SAMPLE_RATE:
            log(f"Resampling audio from {meta_data.sample_rate}Hz to {_TARGET_SAMPLE_RATE}Hz")
            audio = soxr.resample(
                audio, meta_data.sample_rate, _TARGET_SAMPLE_RATE, quality="HQ"
            )

        processor, model = self._load_asr()

        # transcribe in chunks (the forced aligner supports at most 5 minutes)
        chunk_samples = _MAX_CHUNK_SECONDS * _TARGET_SAMPLE_RATE
        results = []
        start = 0
        chunk_idx = 0
        while start < len(audio):
            end = self._cut_point(audio, start, chunk_samples)
            chunk_start = start / _TARGET_SAMPLE_RATE
            chunk_end = end / _TARGET_SAMPLE_RATE
            log(f"Transcribing chunk {chunk_idx + 1} ({chunk_start:.1f}s - {chunk_end:.1f}s)")
            text, language = self._transcribe_chunk(processor, model, audio[start:end])
            chunk_result = {
                "start": chunk_start,
                "end": chunk_end,
                "text": text,
                "language": language,
                "words": None,
            }
            if text.strip():
                chunk_result["words"] = self._align_chunk(audio[start:end], text, language)
            else:
                log(f"Chunk {chunk_idx + 1}: empty transcription")
            results.append(chunk_result)
            start = end
            chunk_idx += 1

        if not results:
            log("Audio is empty - no transcription")
        return results

    @staticmethod
    def _cut_point(audio, start, chunk_samples):
        """End of the chunk starting at `start`: the quietest frame shortly before the size limit, or the audio end."""
        limit = start + chunk_samples
        if limit >= len(audio):
            return len(audio)
        frame = int(_CUT_FRAME_SECONDS * _TARGET_SAMPLE_RATE)
        lo = max(start + frame, limit - _CUT_SEARCH_SECONDS * _TARGET_SAMPLE_RATE)
        window = audio[lo:limit]
        n = len(window) // frame
        energy = (window[:n * frame].reshape(n, frame) ** 2).mean(axis=1)
        return lo + int(np.argmin(energy)) * frame + frame // 2

    def _load_asr(self):
        if self._asr is not None:
            return self._asr
        from transformers import AutoProcessor, AutoModelForMultimodalLM

        log(f"Loading Qwen3-ASR {self.options['model']} on {self.device} ({self.dtype})")
        processor = AutoProcessor.from_pretrained(self.options["model"])
        model = AutoModelForMultimodalLM.from_pretrained(
            self.options["model"], dtype=self.dtype, device_map=self.device
        )
        model.eval()
        self._asr = (processor, model)
        return self._asr

    def _load_aligner(self):
        if self._aligner is not None:
            return self._aligner
        from transformers import AutoProcessor, AutoModelForTokenClassification

        log(f"Loading forced aligner {_ALIGNER_MODEL} on {self.device} ({self.dtype})")
        processor = AutoProcessor.from_pretrained(_ALIGNER_MODEL)
        model = AutoModelForTokenClassification.from_pretrained(
            _ALIGNER_MODEL, dtype=self.dtype, device_map=self.device
        )
        model.eval()
        self._aligner = (processor, model)
        return self._aligner

    def _transcribe_chunk(self, processor, model, chunk):
        """Transcribe one audio chunk (16kHz float32). Returns (text, detected language name)."""
        # ~8 generated tokens per second of speech is a generous upper bound
        max_new_tokens = min(4096, max(256, int(len(chunk) / _TARGET_SAMPLE_RATE * 8) + 128))
        inputs = processor.apply_transcription_request(
            audio=[chunk],
            language=self.options["language"],
            prompt=self.options["context"],
        ).to(model.device, model.dtype)

        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        parsed = processor.decode(generated_ids, return_format="parsed")[0]
        text = parsed["transcription"]
        language = parsed["language"]
        if language:
            log(f"Detected language: {language}")
        return text, language

    def _align_chunk(self, chunk, text, language):
        """Word-level timestamps for one chunk via the forced aligner, or None if unavailable."""
        if language is None and self.options["language"] is not None:
            # a forced language is prefilled into the generation prompt, so the
            # decoded output does not echo it back - use the forced language
            from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

            language = LANGUAGE_CODE_TO_NAME.get(self.options["language"])
        language = _normalize_aligner_language(language)
        if language is None:
            log(
                "Language not detected or not supported by the forced aligner - "
                "emitting chunk-level annotation without word timing"
            )
            return None

        aligner_processor, aligner_model = self._load_aligner()
        try:
            aligner_inputs, word_lists = aligner_processor.prepare_forced_aligner_inputs(
                audio=[chunk], transcript=text, language=language
            )
            aligner_inputs = aligner_inputs.to(aligner_model.device, aligner_model.dtype)
            with torch.inference_mode():
                outputs = aligner_model(**aligner_inputs)
            return aligner_processor.decode_forced_alignment(
                logits=outputs.logits,
                input_ids=aligner_inputs["input_ids"],
                word_lists=word_lists,
                timestamp_token_id=aligner_model.config.timestamp_token_id,
            )[0]
        except Exception as e:
            log(f"Forced alignment failed ({e}) - emitting chunk-level annotation without word timing")
            return None

    @staticmethod
    def _subdivide_words(words):
        """Split a list of aligned words into groups each spanning at most _MAX_SEGMENT_SECONDS."""
        groups = []
        current = []
        for word in words:
            if current and word["start_time"] - current[0]["start_time"] >= _MAX_SEGMENT_SECONDS:
                groups.append(current)
                current = []
            current.append(word)
        if current:
            groups.append(current)
        return groups

    def _chunk_to_annotations(self, processor, chunk_result):
        """Convert one chunk result into annotation tuples (start_ms, end_ms, text, score).

        Aligned chunks are split into sentence-level segments using the word
        timestamps; unaligned chunks become a single annotation.
        """
        text = chunk_result["text"].strip()
        offset = chunk_result["start"]
        words = chunk_result["words"]

        if not words:
            return [(round(offset * 1000), round(chunk_result["end"] * 1000), text, 1.0)]

        # group the aligned words into sentences delimited by sentence-final punctuation
        sentences = [s for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if s.strip()]
        segments = []
        word_idx = 0
        for sentence in sentences:
            num_words = len(processor.split_words_for_alignment(sentence))
            sentence_words = words[word_idx:word_idx + num_words]
            word_idx += num_words
            if not sentence_words:
                continue
            for group in self._subdivide_words(sentence_words):
                if len(group) == len(sentence_words):
                    segment_text = sentence.strip()
                else:
                    # aligned words carry the transcript tokens (without punctuation)
                    segment_text = " ".join(w["text"] for w in group)
                segments.append((
                    round((offset + group[0]["start_time"]) * 1000),
                    round((offset + group[-1]["end_time"]) * 1000),
                    segment_text,
                    1.0,
                ))

        if word_idx != len(words):
            log(
                f"Word count mismatch between transcript ({word_idx}) and alignment "
                f"({len(words)}) - emitting chunk-level annotation without word timing"
            )
            return [(round(offset * 1000), round(chunk_result["end"] * 1000), text, 1.0)]

        return segments

    def to_output(self, data: list):
        processor, _ = self._asr
        anno_data = []
        for chunk_result in data:
            if chunk_result["text"].strip():
                anno_data.extend(self._chunk_to_annotations(processor, chunk_result))

        out = self.session_manager.output_data_templates[OUTPUT_ID]
        out.data = anno_data
        return self.session_manager.output_data_templates