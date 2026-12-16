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
    'compute_type': 'bfloat16',
    'verbose': False,
}

TARGET_SAMPLE_RATE = 16000
CHUNK_SECONDS = 1800  # 30 min windows (3B/24B transcription limit), 15 s overlap
OVERLAP_SECONDS = 15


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

    def _realtime_inputs(self, processor, audio):
        """Offline (whole-chunk) request for Voxtral Realtime with a configurable transcription delay."""
        from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
        from mistral_common.tokens.tokenizers.audio import Audio
        from transformers import BatchFeature

        delay = self.options['transcription_delay_ms']
        audio_obj = Audio(audio_array=audio, sampling_rate=TARGET_SAMPLE_RATE, format='wav')
        request = TranscriptionRequest(audio=audio_obj.to_base64('wav'), streaming=StreamingMode.OFFLINE,
                                       language=None, target_streaming_delay_ms=delay)
        tokenized = processor.tokenizer.tokenizer.encode_transcription(request)
        text = processor.tokenizer([tokenized.tokens], padding=True, add_special_tokens=False)
        features = processor.feature_extractor([a.audio_array for a in tokenized.audios], center=True,
                                               sampling_rate=TARGET_SAMPLE_RATE, padding=True)
        num_delay_tokens = processor.mistral_common_audio_config.get_num_delay_tokens(delay)
        return BatchFeature(data={**text, **features, 'num_delay_tokens': num_delay_tokens}, tensor_type='pt')

    def _transcribe_chunk(self, model, processor, audio):
        import math
        import torch
        if self.realtime:
            inputs = self._realtime_inputs(processor, audio)
            # one output token per 80 ms of audio (mostly padding): generate exactly up to the end of the audio
            n_audio_tokens = math.ceil(inputs['input_features'].shape[-1] / model.config.audio_length_per_tok)
            gen_kwargs = {'max_length': n_audio_tokens}
        elif self.options['prompt']:
            from mistral_common.tokens.tokenizers.audio import Audio
            audio_b64 = Audio(audio_array=audio, sampling_rate=TARGET_SAMPLE_RATE, format='wav').to_base64('wav')
            conversation = [{'role': 'user', 'content': [
                {'type': 'audio', 'base64': audio_b64},
                {'type': 'text', 'text': self.options['prompt']},
            ]}]
            inputs = processor.apply_chat_template(conversation)
            gen_kwargs = {'max_new_tokens': self._max_new_tokens(audio)}
        else:
            inputs = processor.apply_transcription_request(
                language=[self.options['language']], audio=[audio], format=['wav'],
                sampling_rate=TARGET_SAMPLE_RATE, model_id=self.options['model'])
            gen_kwargs = {'max_new_tokens': self._max_new_tokens(audio)}

        inputs = inputs.to(self.device, dtype=self.options['compute_type'])
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, **gen_kwargs)
        if not self.realtime:
            outputs = outputs[:, inputs['input_ids'].shape[1]:]
        return processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()

    @staticmethod
    def _max_new_tokens(audio):
        # generous upper bound: ~8 text tokens per second of audio (fast speech is ~4-5)
        return max(256, int(len(audio) / TARGET_SAMPLE_RATE * 8))

    def _make_chunks(self, n_samples):
        """(start, end) sample ranges of <= CHUNK_SECONDS with OVERLAP_SECONDS overlap; last chunk >= 2*overlap."""
        size, overlap = CHUNK_SECONDS * TARGET_SAMPLE_RATE, OVERLAP_SECONDS * TARGET_SAMPLE_RATE
        chunks, start = [], 0
        while True:
            end = min(start + size, n_samples)
            chunks.append((start, end))
            if end >= n_samples:
                break
            start = end - overlap
            if n_samples - start < 2 * overlap:  # avoid a tiny final chunk
                start = max(0, n_samples - 2 * overlap)
        return chunks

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

        chunks = self._make_chunks(len(input_audio))
        mode = 'realtime model, offline' if self.realtime else ('instruction mode' if self.options['prompt'] else 'transcription mode')
        log(f'Processing {len(chunks)} chunk(s) ({mode})...')
        transcriptions = []
        for i, (s, e) in enumerate(chunks):
            log(f'Transcribing chunk {i + 1}/{len(chunks)}: {s / TARGET_SAMPLE_RATE:.1f}s - {e / TARGET_SAMPLE_RATE:.1f}s')
            text = self._transcribe_chunk(model, processor, input_audio[s:e])
            transcriptions.append({'chunk_idx': i, 'start_time': s / TARGET_SAMPLE_RATE,
                                   'end_time': e / TARGET_SAMPLE_RATE, 'text': text})
            if self.options['verbose']:
                log(f'Chunk {i}: "{text}"')

        if len(chunks) > 1:
            log('Stitching chunks together...')
        return self._stitch_transcriptions(transcriptions)

    def _stitch_transcriptions(self, transcriptions):
        """Stitch overlapping transcriptions together using word-based overlap detection."""
        if not transcriptions:
            return ""
        
        if len(transcriptions) == 1:
            return transcriptions[0]['text']
        
        result = transcriptions[0]['text']
        
        for i in range(1, len(transcriptions)):
            prev_text = result
            curr_text = transcriptions[i]['text']
            
            # Check if this is the final merge and if last chunk is small
            is_final = (i == len(transcriptions) - 1)
            if is_final:
                # Check if last chunk duration is <= 2*overlap_size (30s for 15s overlap)
                last_chunk = transcriptions[-1]
                chunk_duration = last_chunk['end_time'] - last_chunk['start_time']
                needs_special_treatment = chunk_duration <= 2 * OVERLAP_SECONDS
                if self.options['verbose']:
                    log(f'Final chunk duration: {chunk_duration:.1f}s, needs special treatment: {needs_special_treatment}')
            else:
                needs_special_treatment = False
            
            # Find and merge overlap
            merged = self._merge_overlapping_texts(prev_text, curr_text, is_final_merge=needs_special_treatment)
            result = merged
            
            if self.options['verbose']:
                log(f'Merging chunk {i-1} and {i}:')
                log(f'  Previous end: "...{prev_text.split()[-10:]}"')
                log(f'  Current start: "{curr_text.split()[:10]}..."')
                log(f'  Merged: overlap found and merged')
        
        return result
    
    def _merge_overlapping_texts(self, text1, text2, is_final_merge=False):
        """Merge two texts by trimming boundary words and finding substring matches."""
        words1 = text1.split()
        words2 = text2.split()
        
        if not words1:
            return text2
        if not words2:
            return text1
        
        # Try progressively larger trim amounts until we find a bridge
        if is_final_merge:
            # For final merge, be much more aggressive since last chunk may have limited content
            max_trim = min(len(words1) - 5, len(words2) - 5, 40)  # Leave at least 5 words, go up to 40
        else:
            max_trim = min(len(words1) // 2, len(words2) // 2, 32)  # Standard limit
        
        for trim_amount in range(4, max_trim + 1, 4):  # Start with 4, then 8, 12, 16, 20, 24, 28, 32...
            if self.options['verbose']:
                log(f'    Trying trim amount: {trim_amount}')
            
            # Get trimmed portions
            if len(words1) > trim_amount:
                text1_core = words1[:-trim_amount]  # Remove last N words
                text1_boundary = words1[-trim_amount:]  # Last N words
            else:
                text1_core = words1[:len(words1)//2] if len(words1) > 2 else []
                text1_boundary = words1[len(words1)//2:] if len(words1) > 2 else words1
            
            if len(words2) > trim_amount:
                text2_core = words2[trim_amount:]  # Remove first N words  
                text2_boundary = words2[:trim_amount]  # First N words
            else:
                text2_core = words2[len(words2)//2:] if len(words2) > 2 else []
                text2_boundary = words2[:len(words2)//2] if len(words2) > 2 else words2
            
            if self.options['verbose']:
                log(f'      Text1 boundary (last {len(text1_boundary)} words): {" ".join(text1_boundary)}')
                log(f'      Text2 boundary (first {len(text2_boundary)} words): {" ".join(text2_boundary)}')
            
            # Look for substring matches between the boundary regions
            bridge_text = self._find_bridge_text(text1_boundary, text2_boundary)
            
            if bridge_text:
                # Use bridge text to connect core portions
                merged = ' '.join(text1_core + bridge_text.split() + text2_core)
                if self.options['verbose']:
                    log(f'    ✓ Found bridge with trim {trim_amount}: "{bridge_text}"')
                return merged
        
        # No bridge found with any trim amount, use simple joining with conservative trim
        trim_amount = 4
        text1_core = words1[:-trim_amount] if len(words1) > trim_amount else words1[:-2] if len(words1) > 2 else []
        text1_boundary = words1[-trim_amount:] if len(words1) > trim_amount else words1[-2:] if len(words1) > 2 else words1
        text2_core = words2[trim_amount:] if len(words2) > trim_amount else words2[2:] if len(words2) > 2 else []
        text2_boundary = words2[:trim_amount] if len(words2) > trim_amount else words2[:2] if len(words2) > 2 else words2
        
        merged = ' '.join(text1_core + text1_boundary + text2_boundary + text2_core)
        if self.options['verbose']:
            log(f'    ✗ No bridge found with any trim amount, joining boundary regions')
        
        return merged
    
    def _find_bridge_text(self, boundary1, boundary2):
        """Find connecting text between two boundary word lists."""
        text1 = ' '.join(boundary1)
        text2 = ' '.join(boundary2)
        
        # Look for common substrings of reasonable length
        min_length = 10  # Minimum 10 characters
        max_length = min(len(text1), len(text2))
        
        best_match = ""
        
        # Try substrings from text1 and see if they appear in text2
        for start in range(len(text1)):
            for end in range(start + min_length, min(start + max_length, len(text1)) + 1):
                substring = text1[start:end]
                if substring.lower() in text2.lower():
                    if len(substring) > len(best_match):
                        best_match = substring
        
        return best_match.strip() if best_match else None
    
    def to_output(self, data: str):
        # convert to milliseconds
        # from, to, text, conf
        out = self.session_manager.output_data_templates[OUTPUT_ID]
        out.data = [(0, self.length, data, 1.0)]
        return self.session_manager.output_data_templates
