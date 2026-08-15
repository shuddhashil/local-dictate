# Benchmark summary

The final model choice used exact same-recording comparisons. Each candidate received the same in-memory microphone audio. Tests preserved verbatim model output and measured transcription time, normalized word error rate and peak total GPU memory where available.

## Controlled model-selection results

| Test | Reference words | Large-v3 | Distil-large-v3.5 | Large time | Distil time |
|---|---:|---:|---:|---:|---:|
| Technical passage 1 | 135 | 11.85% | **8.15%** | 25.39 s | **13.71 s** |
| Technical passage 2 | 128 | **6.25%** | 7.03% | 22.38 s | **12.27 s** |
| Final rigorous passage | 305 | **4.26%** | 5.25% | 36.87 s | **19.99 s** |
| **Aggregate** | **568** | 37 errors / 6.51% | **36 errors / 6.34%** | 84.64 s | **45.97 s** |

The aggregate accuracy was effectively tied. Distil-large-v3.5 required approximately 45.7% less transcription time and substantially less VRAM, so it became the everyday model. Large-v3 remains the fallback.

## Audio front-end result

Raw audio won one clean recording by two words, but catastrophically omitted much of a quieter confirmation recording: 65.52% WER raw versus 7.59% with spectral cleanup. Gentle level normalization also lost speech: 21.92% versus 7.53% with spectral cleanup. The final application therefore retains the conservative cleanup because reliability is more important than an occasional one-second gain.

## Interpretation

These results apply to one owner, one laptop microphone and one GTX 1650. They demonstrate why the included default was selected; they are not claims of universal model superiority.
