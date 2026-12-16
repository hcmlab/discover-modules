""" Voxtral Transcription

Author:
    Tobias Hallmen <tobias.hallmen@uni-a.de>
Date:
    11.08.2025, updated 14.12.2026 (Voxtral Realtime)

"""

from discover_utils.interfaces.server_module import Processor
from discover_utils.utils.log_utils import log

INPUT_ID = "audio"
OUTPUT_ID = "transcript"

MODELS = {
    'voxtral-mini-4b-realtime': 'mistralai/Voxtral-Mini-4B-Realtime-2602',
    'voxtral-mini-3b': 'mistralai/Voxtral-Mini-3B-2507',
    # ~55 GB VRAM, does not fit a 24 GB GPU; deliberately not offered in the .trainer list
    'voxtral-small-24b': 'mistralai/Voxtral-Small-24B-2507',
}

# Setting defaults
_default_options = {
    'model': 'voxtral-mini-4b-realtime',
    'language': 'auto',
    'prompt': '',
    'transcription_delay_ms': '480',
    'batch_size': '16',
    'chunk_seconds': '60',
    'compute_type': 'bfloat16',
    'verbose': False,
}

TARGET_SAMPLE_RATE = 16000
MAX_CHUNK_SECONDS = 1800  # upper bound for chunk_seconds (3B transcription limit); default 60 s = 2026-12-16 sweep sweet spot
CHUNK_PAD_SECONDS = 0.2


class Voxtral(Processor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.options = _default_options | self.options

        import torch

        if torch.cuda.is_available():
            self.device = 'cuda'
        else:
            raise ValueError("No CUDA enabled GPU found - aborting")

        # set dtypes
        if self.options['compute_type'] == 'bfloat16':
            self.options['compute_type'] = torch.bfloat16
        elif self.options['compute_type'] == 'float16':
            self.options['compute_type'] = torch.float16
        else:
            raise ValueError(f"Unsupported compute_type {self.options['compute_type']}")

        # expand string shorthands; full Hugging Face repo ids are passed through unchanged
        if self.options['language'] in ('auto', '', None):
            self.options['language'] = None
        self.options['model'] = MODELS.get(self.options['model'], self.options['model'])
        self.realtime = 'realtime' in self.options['model'].lower()
        for key, lo, hi in (('batch_size', 1, 1024), ('chunk_seconds', 5, MAX_CHUNK_SECONDS)):
            try:
                value = int(float(self.options[key]))
            except (TypeError, ValueError):
                log(f"{key} {self.options[key]!r} is not a number - using {_default_options[key]}")
                value = int(_default_options[key])
            self.options[key] = min(hi, max(lo, value))

        self.options['prompt'] = (self.options['prompt'] or '').strip()
        self.options['transcription_delay_ms'] = int(self.options['transcription_delay_ms'])
        self.options['verbose'] = str(self.options['verbose']).lower() == 'true'

        if self.realtime:
            if self.options['language'] is not None:
                log(f"Note: {self.options['model']} detects the language itself, option language="
                    f"{self.options['language']} is ignored")
            if self.options['prompt']:
                log(f"Note: {self.options['model']} does not accept prompts/context, option prompt is ignored")
        else:
            if self.options['transcription_delay_ms'] != int(_default_options['transcription_delay_ms']):
                log(f"Note: transcription_delay_ms only applies to the realtime model, ignored for {self.options['model']}")
            if self.options['prompt'] and self.options['language'] is not None:
                log('Note: with a prompt the model runs in instruction (chat) mode, where the language option '
                    'is ignored; mention the language in the prompt instead')

        self.session_manager = None
        self.length = None

    def _load_model(self, cls):
        import torch
        try:
            log(f"Loading {self.options['model']} in {self.options['compute_type']}..")
            return cls.from_pretrained(self.options['model'], dtype=self.options['compute_type'], device_map=self.device)
        except ValueError:  # TODO: cant test this, dont have old enough GPU
            log(f'Your device {self.device} does not support {self.options["compute_type"]} - fallback to float16')
            self.options['compute_type'] = torch.float16
            return cls.from_pretrained(self.options['model'], dtype=self.options['compute_type'], device_map=self.device)

    def _realtime_inputs(self, processor, audios):
        """Batched offline request for Voxtral Realtime with a configurable transcription delay."""
        from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
        from mistral_common.tokens.tokenizers.audio import Audio
        from transformers import BatchFeature

        delay = self.options['transcription_delay_ms']
        tokens, arrays = [], []
        for audio in audios:
            audio_obj = Audio(audio_array=audio, sampling_rate=TARGET_SAMPLE_RATE, format='wav')
            request = TranscriptionRequest(audio=audio_obj.to_base64('wav'), streaming=StreamingMode.OFFLINE,
                                           language=None, target_streaming_delay_ms=delay)
            tokenized = processor.tokenizer.tokenizer.encode_transcription(request)
            tokens.append(tokenized.tokens)
            arrays += [a.audio_array for a in tokenized.audios]
        text = processor.tokenizer(tokens, padding=True, add_special_tokens=False)
        features = processor.feature_extractor(arrays, center=True, sampling_rate=TARGET_SAMPLE_RATE, padding=True)
        num_delay_tokens = processor.mistral_common_audio_config.get_num_delay_tokens(delay)
        return BatchFeature(data={**text, **features, 'num_delay_tokens': num_delay_tokens}, tensor_type='pt')

    def _transcribe_batch(self, model, processor, audios):
        """Transcribe a batch of (<= chunk_seconds) audio chunks; returns one text per chunk."""
        import torch
        if self.realtime:
            inputs = self._realtime_inputs(processor, audios)
            gen_kwargs = {}  # realtime: generation length follows the audio length
        elif self.options['prompt']:
            from mistral_common.tokens.tokenizers.audio import Audio
            conversations = [[{'role': 'user', 'content': [
                {'type': 'audio', 'base64': Audio(audio_array=a, sampling_rate=TARGET_SAMPLE_RATE, format='wav').to_base64('wav')},
                {'type': 'text', 'text': self.options['prompt']},
            ]}] for a in audios]
            inputs = processor.apply_chat_template(conversations)
            gen_kwargs = {'max_new_tokens': self._max_new_tokens(max(audios, key=len))}
        else:
            inputs = processor.apply_transcription_request(
                language=[self.options['language']] * len(audios), audio=list(audios), format=['wav'] * len(audios),
                sampling_rate=TARGET_SAMPLE_RATE, model_id=self.options['model'])
            gen_kwargs = {'max_new_tokens': self._max_new_tokens(max(audios, key=len))}

        inputs = inputs.to(self.device, dtype=self.options['compute_type'])
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, **gen_kwargs)
        if not self.realtime:
            outputs = outputs[:, inputs['input_ids'].shape[1]:]
        return [t.strip() for t in processor.batch_decode(outputs, skip_special_tokens=True)]

    @staticmethod
    def _max_new_tokens(audio):
        # generous upper bound: ~8 text tokens per second of audio (fast speech is ~4-5)
        return max(256, int(len(audio) / TARGET_SAMPLE_RATE * 8))

    def _vad_chunks(self, audio):
        """Silero VAD speech regions merged greedily into chunks <= chunk_seconds; cuts only in non-speech.

        Short chunks keep the 3B model out of repetition loops on long inputs and allow batching; each chunk
        becomes one annotation with its own start/end time.
        """
        import torch
        from silero_vad import load_silero_vad, get_speech_timestamps
        regions = get_speech_timestamps(torch.from_numpy(audio), load_silero_vad(), sampling_rate=TARGET_SAMPLE_RATE,
                                        min_silence_duration_ms=300)
        max_len, chunks, cur = self.options['chunk_seconds'] * TARGET_SAMPLE_RATE, [], None
        for r in regions:
            s, e = r['start'], r['end']
            if cur and e - cur[0] <= max_len:
                cur[1] = e
                continue
            if cur:
                chunks.append(cur)
            cur = [s, e]
            while cur[1] - cur[0] > max_len:  # a single speech region longer than the limit: hard split
                chunks.append([cur[0], cur[0] + max_len])
                cur[0] += max_len
        if cur:
            chunks.append(cur)
        pad = int(CHUNK_PAD_SECONDS * TARGET_SAMPLE_RATE)  # small margin into the surrounding pause
        return [(max(0, s - pad), min(len(audio), e + pad)) for s, e in chunks]

    def process_data(self, ds_manager) -> dict:
        import numpy as np
        from transformers import AutoProcessor

        self.session_manager = self.get_session_manager(ds_manager)
        meta_data = self.session_manager.input_data[INPUT_ID].meta_data
        self.length = meta_data.duration if meta_data.duration else meta_data.num_samples / meta_data.sample_rate
        input_audio = np.asarray(self.session_manager.input_data[INPUT_ID].data, dtype=np.float32)

        # down-mix to mono (DISCOVER audio is (samples, channels))
        if input_audio.ndim > 1:
            ch_axis = int(np.argmin(input_audio.shape))
            input_audio = input_audio.mean(axis=ch_axis)

        # Resample audio to 16kHz if needed (Voxtral requirement)
        if meta_data.sample_rate != TARGET_SAMPLE_RATE:
            import librosa
            input_audio = librosa.resample(input_audio, orig_sr=meta_data.sample_rate, target_sr=TARGET_SAMPLE_RATE)
            if self.options['verbose']:
                log(f'Resampled audio from {meta_data.sample_rate}Hz to {TARGET_SAMPLE_RATE}Hz')

        if self.options['verbose']:
            peak = float(np.max(np.abs(input_audio))) if input_audio.size else 0.0
            rms = float(np.sqrt(np.mean(input_audio ** 2))) if input_audio.size else 0.0
            log(f'Input level: peak {peak:.4f}, rms {rms:.4f}')

        log('Loading Audio Processor..')
        processor = AutoProcessor.from_pretrained(self.options['model'])
        if self.realtime:
            from transformers import VoxtralRealtimeForConditionalGeneration as ModelCls
        else:
            from transformers import VoxtralForConditionalGeneration as ModelCls
        model = self._load_model(ModelCls)

        chunks = self._vad_chunks(input_audio)
        mode = 'realtime model, offline' if self.realtime else ('instruction mode' if self.options['prompt'] else 'transcription mode')
        bs = self.options['batch_size']
        log(f"Processing {len(chunks)} speech chunk(s) of <= {self.options['chunk_seconds']}s in batches of {bs} ({mode})...")
        segments = []
        for i in range(0, len(chunks), bs):
            batch = chunks[i:i + bs]
            texts = self._transcribe_batch(model, processor, [input_audio[s:e] for s, e in batch])
            for (s, e), text in zip(batch, texts):
                if text:
                    segments.append((s / TARGET_SAMPLE_RATE, e / TARGET_SAMPLE_RATE, text))
                    if self.options['verbose']:
                        log(f'{s / TARGET_SAMPLE_RATE:.1f}-{e / TARGET_SAMPLE_RATE:.1f}s: "{text}"')
            log(f'Transcribed {min(i + bs, len(chunks))}/{len(chunks)} chunks')
        return segments

    def to_output(self, data: list):
        # one annotation per speech chunk: from/to in milliseconds, text, confidence
        out = self.session_manager.output_data_templates[OUTPUT_ID]
        out.data = [(round(s * 1000), round(e * 1000), text, 1.0) for s, e, text in data]
        return self.session_manager.output_data_templates
