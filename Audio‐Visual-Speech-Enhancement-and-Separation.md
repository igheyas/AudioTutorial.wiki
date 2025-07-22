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

# Encoder
An encoder in this context is simply a feature‑extractor: a little neural “front end” that takes raw sensor data (audio or video) and turns it into a compact set of numbers your main model can work with.

# Audio encoder (STFT‑based):

1. Convert waveform to spectrogram – you chop the incoming sound into very short slices (e.g. 32 ms windows) and compute a Fast Fourier Transform (FFT) on each slice, giving you a two‑dimensional map of “frequency vs. time.”

2. Learnable filters – instead of hand‑crafting features, you pass that spectrogram through a small stack of convolutional layers. Each layer learns to pick out patterns like “harmonic peaks” or “noise blobs,” producing a lower‑resolution but much more informative array of feature maps.

# Visual encoder (3D‑CNN lip encoder):

1. Crop and normalise mouth frames – you track the speaker’s face in each video frame, extract just the mouth region, resize it to a fixed patch (say 112×112 pixels), and stack a short sequence of these patches (e.g. 5–10 frames).

2. Spatio‑temporal convolutions – you feed that little video cube into a handful of 3D convolution layers (kernels that slide in both space and time), which learn to represent lip movements, opening/closing gestures, and the subtle shape changes that correspond to different phonemes.

In both cases, the encoder’s job is to distil hundreds of raw audio samples or thousands of raw pixels into a few dozen or a few hundred “features” that capture exactly the information your speech‑enhancement network really needs—noise cues from the audio and lip‑movement cues from the video—while dropping everything else (irrelevant background textures, random sensor noise, etc.). This makes the downstream fusion network much faster and more reliable to train and to run on resource‑constrained edge devices.



