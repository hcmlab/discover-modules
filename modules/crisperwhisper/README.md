# CrisperWhisper

Verbatim speech recognition with word-level timestamps for the [DISCOVER](https://github.com/hcmlab/discover) framework, based on [CrisperWhisper 2.0](https://github.com/nyrahealth/CrisperWhisper) (pip package `crisperwhisper`, models [`nyralabs/CrisperWhisper2.0_*`](https://huggingface.co/nyralabs)).

* https://www.nyra-labs.com/crisperwhisper
* https://arxiv.org/abs/2607.18934

By default it transcribes verbatim: fillers (`[UM]`, `[UH]`), repetitions, cut-off words and vocal events (`[laughter]`) are kept. Word timings come from CrisperWhisper's supervised cross-attention aligner. Audio of any length is handled by the package's longform continuation, so there are no duplicated or dropped words at the 30 s window seams.

## License

**The model weights are not free for commercial use.** All CrisperWhisper 2.0 models used here are released under the [Nyra Health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/main/LICENSE.md): research and other non-commercial use only. Commercial use needs a license from Nyra. The inference package `crisperwhisper` itself is MIT.

The `*_pro` model variants are commercial-only and are deliberately not offered by this module.

## Options

- `model`: CrisperWhisper 2.0 model size (all `nyralabs/CrisperWhisper2.0_<size>`)
    - `large` (default): best open quality
    - `turbo`: fastest, some quality loss
    - `medium`: close to large, smaller
    - `small`: smallest
- `language`: language of the audio (default `de`). CrisperWhisper 2.0 has no language detection, so pick the right one: a wrong language gives a poor transcript. English and German are the best supported. The other codes are Whisper languages that the model also handles.
- `mode`: transcription style
    - `verbatim` (default): what was said, including fillers, repetitions, cut-offs and vocal events
    - `intended`: the clean, readable version of what the speaker meant
- `segmentation`: granularity of the output annotation
    - `word` (default): one label per word
    - `sentence`: words merged up to sentence-final punctuation (`.`, `!`, `?`). The span runs from the first word's start to the last word's end.
- `device`: `auto` (default, CUDA if available), `cuda` or `cpu`
- `compute_type`: CTranslate2 precision. `auto` (default) is `float16` on CUDA and `float32` on CPU. `int8_float16` (CUDA) trades a little accuracy for less VRAM.

Not offered:
- **Free-text prompt (`initial_prompt`).** `crisperwhisper` 2.1.0 has no such parameter. The decoder prompt is reserved for the mode tags and the longform continuation context.
- **Hotwords.** The package supports them for the `*_pro` models only. The standard models were not trained on them, and passing hotwords degrades their output.

## IO

### Input
- `audio` (`stream:Audio`): the audio stream to transcribe

### Output
- `transcript` (`annotation:Free`): one label per word or sentence, depending on `segmentation`. The label confidence is the model's word probability (the mean over a sentence's words).

## Notes

- Inference runs on the CTranslate2 backend (`crisperwhisper[ct2]`). The first use of each model size downloads it from Hugging Face and converts it once to CTranslate2 format. That is why `[convert]` (torch + transformers) is installed. The converted models are cached in `~/.cache/crisperwhisper` (override with `$CRISPERWHISPER_CACHE`).
- The open models are not gated, so no token is needed. If you have a Hugging Face token (e.g. for higher rate limits), store it in your own HF home (`hf auth login`). Never put it in the module.

## Changelog

### 2.0.0
- Migrated from CrisperWhisper 1 (`nyrahealth/CrisperWhisper` on a transformers fork with runtime patches) to CrisperWhisper 2.0: the `crisperwhisper` 2.1.0 package and the `nyralabs/CrisperWhisper2.0_*` models.
- New options `model` (large/turbo/medium/small), `mode` (verbatim/intended) and `compute_type`. `torch_dtype` is replaced by `compute_type`; an old `torch_dtype` value is still honoured if `compute_type` is not given.
- `language` is no longer limited to de/en.
- Removed the v1 workarounds (tensor-dimension patch, chunk deduplication, pause redistribution) and the spaCy dependency. The 2.0 longform continuation and aligner make them unnecessary.
- The label confidence is now the per-word model probability instead of a constant 1.0.

### 1.0.0
- Initial version based on CrisperWhisper 1.
