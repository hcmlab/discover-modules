# Qwen3-ASR

This module transcribes audio with the [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)
models (1.7B or 0.6B parameters) using the native transformers `-hf` checkpoints
(`transformers>=5.13.0`). Qwen3-ASR performs automatic language identification and
speech recognition for 30 languages (the 1.7B model additionally covers 22 Chinese
dialects), is robust in complex acoustic environments, and supports a free-text
context/hotword prompt to steer the transcription.

Word-level timestamps are obtained with the
[Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf)
and the transcript is written as sentence-level annotation segments with timing.

* https://github.com/QwenLM/Qwen3-ASR
* https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf
* https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf
* https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf

## Options

- `model`: string, which Qwen3-ASR checkpoint to use:
    - `1.7b` (default): `Qwen/Qwen3-ASR-1.7B-hf`, state-of-the-art among open-source ASR models, ~4GB VRAM in bf16
    - `0.6b`: `Qwen/Qwen3-ASR-0.6B-hf`, smaller and faster model, ~2GB VRAM in bf16

- `language`: language to transcribe in. `auto` (default) detects the language
  from the audio; any other value forces the language:
    - `ar` (Arabic), `yue` (Cantonese), `zh` (Chinese), `cs` (Czech), `da` (Danish),
      `nl` (Dutch), `en` (English), `fil` (Filipino), `fi` (Finnish), `fr` (French),
      `de` (German), `el` (Greek), `hi` (Hindi), `hu` (Hungarian), `id` (Indonesian),
      `it` (Italian), `ja` (Japanese), `ko` (Korean), `mk` (Macedonian), `ms` (Malay),
      `fa` (Persian), `pl` (Polish), `pt` (Portuguese), `ro` (Romanian), `ru` (Russian),
      `es` (Spanish), `sv` (Swedish), `th` (Thai), `tr` (Turkish), `vi` (Vietnamese)

- `context`: free-text string (empty by default) used as a system-prompt context /
  hotwords to bias the transcription, e.g. domain-specific vocabulary, names, or
  style instructions such as "verbatim, including fillers and backchannels".

### Notes

- Uses the transformers-native `-hf` checkpoints. In our held-out tests (AMI en, BeMaTaC de) they transcribed more
  accurately than the `qwen-asr` package with the same weights (fewer substitutions/deletions, more fillers kept).
- Audio is processed in chunks of at most 240s so that the forced aligner
  (which supports at most 5 minutes of audio per call) can be applied. Each chunk
  ends at the quietest 100 ms within the last 20 s before the limit (a speech pause),
  so words are not cut at chunk boundaries.
- Transcripts are segmented at sentence-final punctuation; segments longer
  than 30s (e.g. transcripts without punctuation) are split at word
  boundaries. When the language is forced, that language is used for word
  alignment (the model output does not echo the forced language).
- The forced aligner only supports Chinese, English, Cantonese, French, German,
  Italian, Japanese, Korean, Portuguese, Russian and Spanish. For other languages
  (or when no language is detected) the transcript is still written, but as a
  single annotation per chunk without word timing.
- Japanese/Korean word alignment additionally requires the optional `nagisa` /
  `soynlp` packages; without them those languages fall back to chunk-level
  annotations.
- All models are public on the Hugging Face hub; no access token is required.
  As usual, a token stored in your HF home (`huggingface-cli login` or
  `HF_TOKEN`) is picked up automatically if present.

### IO
Explanation of inputs and outputs as specified in the trainer file:

### Input
- `audio` (`Audio`): The input audio to transcribe

### Output
The output of the model:
- `transcript` (`FreeAnnotation`): The transcription as annotation segments
  `(start, end, text, score)` in milliseconds with a constant score of 1.0
  (the forced aligner does not provide confidences). Sentence-level segments
  when word alignment succeeded, otherwise one segment per audio chunk.

## Changelog

### 1.0.1
- Chunk boundaries are placed in speech pauses (quietest 100 ms within 20 s before the 240 s limit) instead of fixed cuts.

### 1.0.0
- Initial module: Qwen3-ASR 1.7B/0.6B (transformers-native), Qwen3-ForcedAligner timestamps, `context` option.

## Examples

### Request

```python
import requests
import json

payload = {
  "jobID" : "qwen3_asr_transcript",
  "data": json.dumps([
    {"src":"file:stream:audio", "type":"input", "id":"audio", "uri":"path/to/my/file.wav"},
    {"src":"file:annotation:free", "type":"output", "id":"transcript",  "uri":"path/to/my/transcript.annotation"}
  ]),
  "trainerFilePath": "modules\\qwen3_asr\\qwen3_asr.trainer",
  "options": {"model": "1.7b", "language": "auto", "context": "verbatim, including fillers and backchannels"}
}


url = 'http://127.0.0.1:8080/process'
headers = {'Content-type': 'application/x-www-form-urlencoded'}
x = requests.post(url, headers=headers, data=payload)
print(x.text)

```

## Citation
```
@misc{xu2026qwen3asr,
  title={Qwen3-ASR},
  author={Qwen Team},
  year={2026},
  howpublished={\url{https://github.com/QwenLM/Qwen3-ASR}}
}
```

## License
- Qwen3-ASR models and the forced aligner: Apache License 2.0 (commercial use allowed)
- This module's integration code: GPL v3 (as the rest of this repository)