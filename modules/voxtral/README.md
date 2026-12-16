# Voxtral

Speech-to-text with Mistral's open-weight Voxtral models. The recording is split into speech chunks (Silero VAD,
<= 60 s, cut only in pauses), transcribed in batches on the GPU, and written as one free annotation label per chunk
(segment-level timestamps).

* https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602 (default)
* https://huggingface.co/mistralai/Voxtral-Mini-3B-2507
* https://mistral.ai/news/voxtral, https://arxiv.org/abs/2507.13264

## Changes in 2.2.0

- New option `chunk_seconds` (default 60) to adapt chunk length, alongside `batch_size`, to the available GPU.

## Changes in 2.1.0

- Long-audio handling rewritten: Silero VAD speech chunks of <= 60 s, transcribed in batches (`batch_size`, default 16)
  instead of 30-minute windows stitched by text overlap. On a 58-min German dialogue recording (RTX 4090): realtime
  model ~10x faster (22 min -> ~1.5 min, same WER within ~1 point); 3B model 58 min in 45 s, and its repetition loop
  on long inputs (the old 30-min windows produced one sentence repeated ~2400 times) is gone.
- Output is now one label per speech chunk with start/end time instead of a single label for the whole session.
- New option `batch_size`; new dependency `silero-vad`.

## Changes in 2.0.0

- New default model `voxtral-mini-4b-realtime` (`mistralai/Voxtral-Mini-4B-Realtime-2602`, Feb 2026). It is a
  streaming model; the module runs it **offline** on the whole recording (no live streaming).
- New options `prompt` (instruction / context, used by the 3B model) and `transcription_delay_ms` (realtime model).
- `voxtral-small-24b` was removed from the option list: it needs ~55 GB VRAM and does not run on a 24 GB GPU. On a
  larger GPU it can still be used by passing `model=mistralai/Voxtral-Small-24B-2507` (any full Hugging Face repo id
  is passed through; ids containing `Realtime` use the realtime code path).
- Requires `transformers>=5.2.0` and `mistral-common[audio]>=1.9.0`. Multi-channel audio is down-mixed to mono.

## Options

- `model`: model variant
    - `voxtral-mini-4b-realtime` (default) - Voxtral Mini 4B Realtime 2602, ~9 GB weights in bf16, needs a GPU with
      >= 16 GB. 13 languages (ar, de, en, es, fr, hi, it, nl, pt, zh, ja, ko, ru), language is detected automatically.
    - `voxtral-mini-3b` - Voxtral Mini 3B 2507, ~11 GB VRAM. Supports a language hint and instruction prompts.

- `language`: language code or `auto` (default). **Only used by `voxtral-mini-3b`** in plain transcription mode
  (empty `prompt`). The realtime model has no language input and always auto-detects; the option is ignored there
  (logged).

- `prompt`: free text, empty by default. Steers transcription style, e.g.
  `Transcribe this German audio verbatim, word for word, including filler words (ähm, äh), hesitations,
  repetitions and backchannels (mhm, ja). Output only the transcript.`
    - `voxtral-mini-3b`: an empty prompt uses the dedicated transcription mode. A non-empty prompt switches to
      instruction (chat) mode: audio + your text are sent as one user turn and the answer is written as transcript.
      This is the model's audio-understanding mode, not a biasing feature of the transcriber: it follows style
      instructions only loosely, may translate/summarise/add remarks if the prompt invites it, ignores `language`
      (name the language in the prompt), and is somewhat less accurate than transcription mode. Always end the prompt
      with something like "Output only the transcript." In our tests (German therapy and dialect recordings) the
      prompted output was usable and close to plain transcription mode. **Experimental** (chat mode is not Mistral's
      documented transcription path). Held-out test (AMI en / BeMaTaC de, human verbatim references): a verbatim prompt
      raised filler recall from 0 % to 83 % in English, but only to 17-22 % in German; content WER unchanged. Without a
      prompt neither Voxtral model writes fillers. For strictly verbatim German transcripts use `crisperwhisper`
      (~77-91 % fillers).
    - `voxtral-mini-4b-realtime`: **not supported.** The open-weight realtime model has no text prompt, no context
      biasing and no language hint (it emits one token per 80 ms of audio, time-aligned, so a text prefix cannot be
      injected). The prompt is ignored (logged). Its output style is fixed (punctuated, cased, repetitions mostly
      kept); there is no way to ask it for more or less verbatim output.
    - Not supported by either model: vocabulary/hotword lists as a separate feature, word timestamps, speaker
      labels. (Mistral's "context biasing" exists only in their hosted API models, not in these open weights.)

- `transcription_delay_ms`: **only used by `voxtral-mini-4b-realtime`** (ignored for 3B, logged). How far the model
  may look ahead of the word it writes. Allowed: multiples of 80 from 80 to 1200, or 2400. Default `480` is
  Mistral's recommended setting; according to the model card larger values give lower WER (2400 is closest to
  offline models). Runtime is the same for all values. On our short test clips results varied either way, so the
  recommended 480 is kept as default.

**Known limitation (realtime model):** on some recordings with a weak/overlapping second speaker it silently drops
most of the speech (e.g. one 53 s Austrian-dialect channel gave only "Ja.", while `voxtral-mini-3b` transcribed it
fully; delay 2400 recovered about half). This is model behaviour (identical with the stock `transformers`
processor), not a module error. If a transcript looks too short, rerun with `model=voxtral-mini-3b`.

- `compute_type`: `bfloat16` (default, recommended) or `float16`.

- `batch_size`: number of speech chunks transcribed in parallel (default `16`). 16 saturates an RTX 4090 (~95 % GPU
  utilization, ~13 GB allocated by PyTorch; nvidia-smi shows more because PyTorch keeps freed memory reserved). If
  several DISCOVER jobs share one GPU, use 4-8. Results are practically identical for any batch size.

- `chunk_seconds`: maximum length of a speech chunk (default `60`, allowed 5-1800). Chunks are cut only in pauses
  found by the VAD. Measured on an RTX 4090 (realtime model, 15 min German dialogue): 30/60/120 s gave the same WER;
  60 s with batch 16 was fastest (RTF 0.025); 120 s batches less well (fewer chunks per batch). Longer chunks give the
  model more context but need more memory per batch item; keep the 3B model at <= 120 s (very long inputs can make it
  loop).

- `verbose`: `True` logs resampling and per-chunk transcripts; `False` (default) minimal logging.

A CUDA GPU is required.

## IO

### Input
- `audio` (`Audio`): The input audio to transcribe

### Output
- `transcript` (`FreeAnnotation`): one label per speech chunk (<= 60 s) with its start/end time and transcription

## Hugging Face access

Models are downloaded from the Hugging Face Hub into the server's HF cache. No token is stored in this module; if a
model requires login, store your own token in your HF home (`hf auth login`).

## License

Both models are released by Mistral AI under the Apache License 2.0 (model cards: "you must not use this model in a
manner that infringes, misappropriates, or otherwise violates any third party's rights, including intellectual
property rights"). `voxtral-small-24b` is likewise Apache 2.0.

## Examples

### Request

```python
import requests
import json

payload = {
  "jobID" : "voxtral_transcript",
  "data": json.dumps([
    {"src":"file:stream:audio", "type":"input", "id":"audio", "uri":"path/to/my/file.wav"},
    {"src":"file:annotation:free", "type":"output", "id":"transcript", "uri":"path/to/my/transcript.annotation"}
  ]),
  "trainerFilePath": "modules/voxtral/voxtral.trainer",
  "optStr": "model=voxtral-mini-4b-realtime;transcription_delay_ms=480",
}

url = 'http://127.0.0.1:8080/process'
headers = {'Content-type': 'application/x-www-form-urlencoded'}
x = requests.post(url, headers=headers, data=payload)
print(x.text)
```
