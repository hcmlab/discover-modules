"""CrisperWhisper 2.0 Module
Author: Tobias Hallmen <tobias.hallmen@uni-a.de>
Date: 23.07.2025, migrated to CrisperWhisper 2.0 on 14.12.2026
Based on: https://github.com/nyrahealth/CrisperWhisper (pip package `crisperwhisper`)

Verbatim (fillers, repetitions, cut-offs, vocal events) or intended transcription with
word-level timestamps from CrisperWhisper's supervised cross-attention aligner.
Model weights: Nyra Health Non-Commercial Research License (see README).
"""

import numpy as np

from discover_utils.interfaces.server_module import Processor
from discover_utils.utils.log_utils import log

INPUT_ID = "audio"
OUTPUT_ID = "transcript"

# Only the openly released 2.0 sizes; the *_pro variants are commercial-only and not offered.
MODELS = ("large", "turbo", "medium", "small")
SENTENCE_END = (".", "!", "?", "…", "。", "！", "？")

_default_options = {
    "model": "large",
    "language": "de",
    "mode": "verbatim",
    "segmentation": "word",
    "device": "auto",
    "compute_type": "auto",
}


class CrisperWhisper(Processor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # backwards compatibility: 1.x called this option torch_dtype (same values)
        if "compute_type" not in self.options and "torch_dtype" in self.options:
            self.options["compute_type"] = self.options.pop("torch_dtype")
        self.options = _default_options | self.options
        if self.options["model"] not in MODELS:
            raise ValueError(f"Unsupported model {self.options['model']!r}, expected one of {MODELS}")
        self.model = None
        self.session_manager = None

    def _load_model(self):
        import ctranslate2
        from crisperwhisper import CrisperWhisperModel

        device = self.options["device"]
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute_type = self.options["compute_type"]
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "float32"

        log(f"Loading CrisperWhisper 2.0 '{self.options['model']}' on {device} ({compute_type})")
        self.model = CrisperWhisperModel(self.options["model"], backend="ct2", device=device, compute_type=compute_type)

    def process_data(self, ds_manager) -> list:
        if self.model is None:
            self._load_model()
        self.session_manager = self.get_session_manager(ds_manager)
        audio = self.session_manager.input_data[INPUT_ID]

        result = self.model.transcribe(
            str(audio.meta_data.file_path),
            language=self.options["language"],
            mode=self.options["mode"],
            word_timestamps=True,
            word_confidence=True,
        )
        log(f"Transcribed {result.duration:.1f}s audio in {result.processing_time:.1f}s, {len(result.words or [])} words")

        words = [(w.start, w.end, w.word.strip(), w.probability if w.probability is not None else 1.0)
                 for w in result.words or [] if w.word.strip()]
        if self.options["segmentation"] == "sentence":
            words = self._to_sentences(words)
        return words

    @staticmethod
    def _to_sentences(words):
        sentences, current = [], []
        for w in words:
            current.append(w)
            if w[2].endswith(SENTENCE_END):
                sentences.append(current)
                current = []
        if current:
            sentences.append(current)
        return [(s[0][0], s[-1][1], " ".join(w[2] for w in s), float(np.mean([w[3] for w in s]))) for s in sentences]

    def to_output(self, data: list):
        annotation = self.session_manager.output_data_templates[OUTPUT_ID]
        annotation.data = np.array(
            [(int(start * 1000), int(end * 1000), text, conf) for start, end, text, conf in data],
            dtype=annotation.annotation_scheme.label_dtype,
        )
        return self.session_manager.output_data_templates
