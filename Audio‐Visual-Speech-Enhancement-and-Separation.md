“Audio‑visual speech enhancement and separation” refers to a set of techniques that use both the audio signal and accompanying video (typically lip or face movements) to improve and isolate speech in challenging environments. Concretely:

- Speech Enhancement is the task of boosting the clarity of a single speaker’s voice by reducing background noise (e.g. traffic, crowd noise).

- Speech Separation (sometimes called “source separation”) is the task of pulling apart a mixture of voices—e.g. isolating Speaker A from Speaker B when they speak at the same time.


By adding the visual modality—usually frames of the speaker’s mouth or facial region—these systems can:

1. Disambiguate overlapping sounds: lip movements provide a strong clue as to who is speaking when multiple voices overlap, making separation more accurate than audio‑only methods.

2. Improve robustness in noisy settings: when the audio is heavily corrupted by noise, the visual cue of lip articulation helps the model predict the underlying clean speech.

In practice, an audio‑visual model will extract features from the noisy waveform (e.g. spectrograms) and from cropped video frames (e.g. mouth region embeddings), fuse these streams in a neural network, and output either:

- a cleaned version of the original speech (enhancement), or

- individual speech signals for each speaker present (separation).

These combined audio–visual approaches outperform purely audio‑based methods, especially in real‑world, noise‑and‑reverberation‑filled environments.