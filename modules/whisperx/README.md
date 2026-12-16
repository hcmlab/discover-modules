# WhisperX

This module provides fast automatic speech recognition (70x realtime with large-v2) with word-level timestamps
(WhisperX 3.8.6). Speaker diarization is not part of this module, see the `diarisation` module.

* https://github.com/m-bain/whisperX

## Options

- `model`: string, identifier of the Whisper model, sorted ascending in required (V)RAM (default `base`):
    - `tiny`, `tiny.en`
    - `base`, `base.en`
    - `small`, `small.en`, `distil-small.en`
    - `medium`, `medium.en`, `distil-medium.en`
    - `large-v1`, `large-v2`, `large-v3`, `distil-large-v2`
    - `large-v3-turbo` (faster-whisper's built-in CTranslate2 conversion of `openai/whisper-large-v3-turbo`)

- `alignment_mode`: string, alignment method to use (default `segment`)
    - `raw` Segments as identified by Whisper (confidence is always 0)
    - `segment` Improved segmentation using separate alignment model. Roughly equivalent to sentence alignment.
    - `word` Improved segmentation using separate alignment model. Equivalent to word alignment.

- `language`: language code for transcription and alignment models (default `auto`). Supported languages
  (those with a default alignment model in WhisperX 3.8.6):
    - `ar`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `eu`, `fa`, `fi`, `fr`, `gl`, `he`, `hi`, `hr`, `hu`, `id`, `it`,
      `ja`, `ka`, `ko`, `lv`, `ml`, `nl`, `nn`, `no`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `te`, `tl`, `tr`, `uk`,
      `ur`, `vi`, `zh`
    - `auto`: auto-detect language from the first 30 seconds of audio

- `batch_size`: how many 30 s windows to process at once, increases speed but also (V)RAM consumption (default `16`)

- `compute_type`: numeric precision of the Whisper model, `float16` (default), `float32` or `int8`. Falls back to
  `float32` if the device does not support the chosen type.

- `vad_onset`, `vad_offset`: thresholds of the pyannote voice activity detection that cuts the audio into speech
  chunks before transcription (defaults `0.500` / `0.363`). Lower values keep more (quiet) speech.

- `initial_prompt`: free text, empty by default (= no prompt). Passed to Whisper as prompt (preceding context) for
  every 30 s window, so it steers vocabulary and transcription style rather than being an instruction. Write it in
  the target language and in the style you want, e.g. for verbatim transcription with filler words and backchannels:
    - German: `Ähm, also, ich hab, äh, mhm, ja. Und dann, hm, naja, genau.`
    - English: `Um, so, I was, uh, mhm, yeah. And then, hm, well, right.`

  It is also useful for spelling of names and domain terms. Whisper only uses the last ~220 tokens of the prompt.
  A prompt can make Whisper hallucinate or repeat the prompt text on silence or very short chunks, so check the
  output. Note that the server log may drop non-ASCII characters when echoing the prompt; the prompt itself is
  passed on unchanged.

### IO
Explanation of inputs and outputs as specified in the trainer file:

### Input
- `audio` (`Audio`): The input audio to transcribe
  
### Output
The output of the model:
- `transcript` (`FreeAnnotation`): The transcription


## Examples

### Request

```python
import requests
import json

payload = {
  "jobID" : "whisper_transcript",
  "data": json.dumps([
    {"src":"file:stream:audio", "type":"input", "id":"audio", "uri":"path/to/my/file.wav"},
    {"src":"file:annotation:free", "type":"output", "id":"transcript",  "uri":"path/to/my/transcript.annotation"}
  ]),
  "trainerFilePath": "modules\\whisperx\\whisperx.trainer",
}


url = 'http://127.0.0.1:8080/process'
headers = {'Content-type': 'application/x-www-form-urlencoded'}
x = requests.post(url, headers=headers, data=payload)
print(x.text)

```

## License

The module code is under the repository license. The models it downloads have their own licenses:

- [WhisperX](https://github.com/m-bain/whisperX): BSD-2-Clause
- Whisper models ([OpenAI](https://github.com/openai/whisper)) and distil-whisper: MIT; run via faster-whisper (MIT)
- pyannote voice activity detection model bundled with WhisperX: MIT. No Hugging Face token is required for
  transcription; the module does not use gated models.
- Alignment models: torchaudio pipelines (`en`, `de`, `es`, `fr`, `it`) and wav2vec2 models from the Hugging Face hub
  for the other languages. Their licenses vary per model (mostly Apache-2.0); check the model card of the alignment
  model for your language before commercial use.

## Changelog

- 1.1.0: WhisperX 3.8.6 (PyPI) with torch / torchaudio 2.8.0 and torchvision 0.23.0 (pyannote-audio 4).
  New option `initial_prompt` (Whisper prompting, e.g. for verbatim transcription with filler words).
  `large-v3-turbo` now uses faster-whisper's built-in model instead of a third-party conversion.
  More alignment languages (`eu`, `gl`, `id`, `ka`, `lv`, `ml`, `nn`, `no`, `ro`, `sv`, `tl`).
  Default model in code aligned with the trainer (`base`).
- 1.0.7: torch 2.7 / cuDNN 9 fixes.
