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


---

Let’s break that down step by step, in everyday language—and then explain what we mean by a “compact mask”:

## 1. Rapid but thorough survey of the literature
Before you write a single line of code, you spend a short, focused period reading the very latest research papers and reviews on two topics:

- Multimodal enhancement (how people are already using video + audio to clean up or pull apart speech)

- Federated learning (how we train models across many devices without sharing raw data)

The goal here isn’t to become an expert in every tiny detail, but to come away with:

- A clear sense of what performance is achievable today (e.g. “state‑of‑the‑art systems reach an improvement of X dB in noise” or “they separate two speakers with Y % accuracy”).

- A shortlist of methods, toolkits and hardware people are using.

- A crisp set of requirements for your own system (how fast it needs to run, how small the model must be to fit on an edge device, what level of privacy you must guarantee).

## 2. Designing and building lightweight “front ends”
Here you actually start coding. You build two little feature‑extractors (“encoders”) that turn raw sensor data into much smaller, information‑rich representations:

- Audio front‑end

  1. Chop the incoming audio into short time slices and compute a spectrogram (that’s your STFT).

  2. Pass that spectrogram through a few small convolutional layers so the network can learn to spot “speech patterns” and “noise blobs.”

  3. You end up with a compact, low‑resolution map of what’s speech and what’s noise in each time–frequency patch.

- Visual front‑end

1. Grab a handful of video frames of the speaker’s mouth.

2. Run them through a small 3D‑CNN (a convolution that moves over space and time) so the network learns the characteristic opening, closing and shape changes when we speak.

3. You get a concise vector of “lip‑movement features” for that moment in time.

Once both front‑ends have turned raw pixels and waveforms into neat little feature vectors, you fuse them (i.e. stick them together) and feed them into the next stage: the mask‑estimation network.

## What is a “compact mask” (or “mask‑estimation network”)?
- A mask here is simply a filter you apply to your noisy spectrogram to pull out the speech you care about.

  - In each time–frequency cell, the mask says “keep 80 % of this energy” (because it looks like speech) or “keep only 5 %” (because it’s probably noise or another speaker).

- A mask‑estimation network is just a small neural model whose job is to look at those fused audio + visual features and predict, for each cell, the right “keep/drop” weight.

- We call it compact because on an edge device you don’t have the luxury of huge, heavyweight models:

    - It only has a handful of layers and maybe a few thousand parameters.

    - It runs in milliseconds on a Raspberry Pi or Jetson Nano.

This tiny mask‑estimator is what actually produces the clean speech (by multiplying the mask with the noisy input) or separates overlapping voices (by producing multiple masks, one for each speaker).

---
Yes—they’re two distinct parts of the pipeline. Here’s the step‑by‑step flow in plain English:

1. Capture Raw Inputs

- Audio: grab a short snippet of the noisy microphone signal (e.g. 32 ms of waveform).

- Video: grab the corresponding few frames of the speaker’s mouth region.

2. Front‑end Encoding

- 3D‑CNN (Visual Front‑end)

   - You take your stack of mouth‑crop frames (say 5–10 in a row) and feed them into a small 3D‑convolutional network.

   - This network learns to “compress” those raw pixels into a handful of numbers that describe lip movements over time (opening/closing, shape changes, etc.).

- STFT + Audio Encoder

   - You turn the audio snippet into a spectrogram (via a short‑time Fourier transform).

   - You then pass that spectrogram through a tiny stack of 2D convolutions that learn to highlight speech‑like structures and suppress noise.

3. Feature Fusion

- You now have two feature vectors: one from the 3D‑CNN (visual) and one from the audio encoder.

- You concatenate (or otherwise combine) them into a single, unified representation.

4. Mask‑Estimation Network

- This is a separate, compact neural sub‑model whose job is to look at the fused features and predict, for each time–frequency cell in your spectrogram, a “mask” value between 0 and 1.

  - A high value (e.g. 0.9) means “this cell is almost entirely clean speech—keep it.”

  - A low value (e.g. 0.1) means “this cell is mostly noise or another speaker—suppress it.”

- You apply that mask element‑wise to your original noisy spectrogram and then invert the STFT to recover a denoised/separated waveform.

So, in order:

1. 3D‑CNN extracts visual features first (from video).

2. Audio encoder extracts audio features (from the spectrogram).

3. Mask‑estimation network comes after fusion of those two streams and actually performs the enhancement/separation via the masks it predicts.

---
# Mask Estimation Network
The mask‑estimation network is not just a vanilla multilayer perceptron (MLP). Instead, it’s a small convolutional (and sometimes recurrent) model that preserves the two‑dimensional structure of the spectrogram and produces a time–frequency “filter” (the mask) you apply to your noisy audio. Here’s roughly how it’s built and how it works:

1. Input shape
– After the audio and visual front‑ends, you end up with a tensor of shape

```text
(batch_size, channels, freq_bins, time_frames)  

```

where “channels” is the sum of your audio‑encoder feature maps plus any visual features you’ve broadcast over time–frequency.

2. Convolutional blocks
– You pass that tensor through a few 2D convolutional layers.

   - Conv2D kernels slide across frequency and time, learning to spot local patterns (“this patch looks like speech,” “that patch looks like noise”).

   - Between each convolution you typically have a normalisation step (BatchNorm or LayerNorm) and a non‑linear activation (ReLU or LeakyReLU).

   -  You might downsample once or twice (via strided conv or pooling) to increase the network’s receptive field without exploding its size, then upsample back to the original resolution so your output mask aligns with the original spectrogram.

3. Skip or residual connections
– To make the network compact yet effective, you often add

   - Skip connections (à la U‑Net) that shuttle fine‑grained details from early layers straight to the last layers, or

   - Residual blocks (ResNet‑style) so that each convolutional block only needs to learn a small “correction” on top of its input.
These both help a small model learn richer mappings without getting stuck.

4. Mask output layer
– At the end, a final 1×1 convolution (i.e. a channel‑wise linear layer) reduces the feature‐map depth to one (for single‑speaker enhancement) or to N (for N‑speaker separation).
– A Sigmoid activation squashes each output value into [0,1], giving you a soft “keep” weight for every time–frequency cell.

5. How it works at inference

  1. You feed in the fused audio–visual features.

  2. The conv blocks compute inter‑dependencies across nearby frequencies and frames—“If you see a lip‑opening pattern here and speech‑like energy there, boost it.”

  3. You get a mask of the same spectrogram size.

  4. Multiply that mask element‑wise with your original noisy spectrogram.

  5. Invert the STFT to recover a cleaned waveform (or multiple waveforms, one per speaker).

## Why not an MLP?
- MLPs flatten everything into one long vector, losing the local time–frequency structure that’s crucial for audio.

- ConvNets exploit the fact that speech energy tends to form local patterns (formants, harmonics, bursts) which recur across time and frequency.

By using a compact convolutional (and optionally residual/U‑Net) architecture, you get a small model that runs in milliseconds on an edge device yet still knows where and when to boost or suppress energy in the spectrogram.
---

Think of it this way: you’re never just gluing two long one‑dimensional vectors together and handing that off. Instead, you keep the time alignment front and centre, and you merge per‑time‑frame (and per‑frequency‐bin) audio and video information so the mask network can make a local decision for each little patch of the spectrogram. Here’s the step‑by‑step mental picture:

Pick a common time window.
You decide on a short chunk—say 10 frames of video (at 25 fps → 0.4 s) and the corresponding 0.4 s of audio. That audio is turned into a spectrogram of shape (frequency_bins × time_frames), where the time axis also has 10 (or a matched number) of “time slices.”

Run your front‑ends in lock‑step.

The 3D‑CNN visual front‑end consumes those 10 mouth crops and spits out, for each of the 10 time steps, a little feature vector (e.g. length 64). So you end up with a matrix of shape (time_frames × vis_feat_dim).

The audio encoder consumes the entire spectrogram chunk and produces a feature map of shape (channels × freq_bins × time_frames).

Align on the time axis.
Because both front‑ends produce outputs indexed by the same time_frames, you can now “zip” them together along that axis.

Fuse per time (and per freq) by concatenation.

For each of the T time frames, you take the audio encoder’s feature slice (shape: channels_audio × freq_bins) and the visual encoder’s feature vector (shape: vis_feat_dim).

You broadcast the visual vector along the frequency dimension, turning it into a tiny map of shape (vis_feat_dim × freq_bins).

You then concatenate these two maps along the channel dimension, yielding a fused map of shape ((channels_audio+vis_feat_dim) × freq_bins) for each time step.

Stack those fused maps back into a tensor.
Now you have a 3D tensor of shape (channels_total × freq_bins × time_frames). That is exactly the input the mask‑estimation network wants.

Mask‑estimation network runs its convolutions.
Because it’s a convolutional network over frequency × time, each small kernel can “see” both the audio energy patterns and the corresponding lip‑movement cues (from the broadcasted visual maps) to decide which time–frequency cells to keep or suppress.

Key takeaway:

You don’t just slap two vectors end‑to‑end.

You do align them on the time axis, broadcast the visual cues across frequency, and then concatenate channel‑wise so that every little patch of spectrogram carries its audio and video context into the mask network.


---
<img width="1718" height="700" alt="image" src="https://github.com/user-attachments/assets/707d958f-ffe3-4b51-aeb1-f6969d6f4b06" />
<img width="1038" height="390" alt="image" src="https://github.com/user-attachments/assets/341ef88b-548e-4a47-99da-64fbe09791b2" />

<img width="1150" height="858" alt="image" src="https://github.com/user-attachments/assets/64f684b8-0013-4c97-a08f-672704d9d7a4" />
<img width="1730" height="742" alt="image" src="https://github.com/user-attachments/assets/0244ead9-cea3-42f3-9084-1bc51d05f0c4" />
<img width="1536" height="880" alt="image" src="https://github.com/user-attachments/assets/4de54564-453c-41de-8b0e-df5668f26ef3" />
<img width="1146" height="874" alt="image" src="https://github.com/user-attachments/assets/c1f8505e-c15b-4c75-a812-50409b890409" />
<img width="1450" height="622" alt="image" src="https://github.com/user-attachments/assets/1fcc4302-f77e-45b4-8ff6-401d0b93fa34" />
<img width="1518" height="600" alt="image" src="https://github.com/user-attachments/assets/e1c57237-bb8a-486f-8130-648b6f78e4ae" />
<img width="1610" height="610" alt="image" src="https://github.com/user-attachments/assets/d49d9b29-3ccb-463f-b8a2-f3711eb0b4a1" />
Key point: you never collapse time away or just glue two 1D vectors end‑to‑end—you keep the time & frequency axes intact, broadcast visual features over frequency, then concatenate channel‑wise so that every little spectrogram patch knows “here’s the audio energy, here’s the corresponding lip motion,” and the conv kernels can use both to predict the mask.

---
In audio signal processing, the word “channel” can mean two related things, depending on the context:

Raw audio channels

Think “mono” vs. “stereo.”

Mono audio has 1 channel (one single waveform).

Stereo has 2 channels (left and right speakers).

If you record with a multi‑mic array (for beamforming, for instance), you might have 4, 8 or more separate microphone signals—each one is a “channel.”

Each channel carries its own time‑series of amplitudes.

Channels in a neural network feature map

When we transform that raw waveform into a spectrogram and feed it through convolutional layers, the network produces many feature maps—each one we also call a “channel.”

For example, after one conv layer you might have 16 channels of size (frequency × time). Each channel is like a “filter response” that highlights a different pattern (e.g. harmonic structure, noise bursts, transients).

In our toy code above, we used 2 audio‑encoder channels simply because we chose a very small example—but in a real model you might have 32, 64 or more.

How it shows up in our pipeline
At input:

We take a mono waveform (1 raw channel), compute its STFT, and because it’s complex‑valued we often split it into 2 channels (real part and imaginary part).

After the audio encoder:

A few 2D‑convolutions over that (real + imag) spectrogram might expand you to, say, 32 feature channels.

Alongside that, your visual encoder gives you, for each time frame, another vector of visual feature channels.

You concatenate all those channels together (audio channels + visual channels) into one big multi‑channel tensor, which you then feed into the mask‑estimation network.

In short, a “channel” is just one slice of a multi‑slice signal—whether that slice is one microphone’s waveform or one learned feature map in your neural net.

---
Not at all – in this context “audio channels” aren’t extra microphones or sensors, they’re the individual feature‑maps your neural network produces when it processes the spectrogram. Here’s how it all fits together:

Raw sensor channels vs. feature‑map channels

Raw sensor channels would be the physical microphones: mono = 1, stereo = 2, or a mic array = 4, 8, etc.

Feature‑map channels are the outputs of your convolutional layers. When you feed a spectrogram into a Conv2D layer, you ask it to learn, say, 32 different “filters” or patterns. Each filter produces one output map—so you end up with 32 channels of size (frequency × time). Those are the “audio channels” we’ve been talking about.

Video encoder

Yes, it’s a small CNN: typically a few 3D‑convolutional layers that look across both space (the mouth region) and time (a handful of consecutive frames) to distil lip‑movement features.

Audio encoder

Also a CNN. After you compute the STFT spectrogram (which turns your raw waveform into a 2D image of frequency vs. time), you feed that image into a stack of 2D convolutional layers.

What algorithm? You’re using a standard convolutional neural network over spectrogram “images.” Convolutional filters learn to detect speech‑like structures (formant bands, harmonic patterns) and suppress noise patterns. In more advanced designs you might swap in things like Temporal Convolutional Networks (TCNs) or learnable filterbanks (e.g. SincNet), but the core idea is the same: treat the spectrogram as an image and let a small CNN extract a set of feature‑map channels for you.

So in our pipeline:

Take the STFT spectrogram (one “image,” possibly split into real/imaginary channels).

Apply a 2D CNN → you get N audio‑feature channels.

Take your stacked mouth frames, run them through a 3D CNN → you get M visual‑feature channels (broadcast over time/frequency).

Concatenate those feature‑map channels along the channel axis and send the result into your mask‑estimation network.

---

# Flower and TensorFlow Federated
Flower and TensorFlow Federated (TFF) are both software frameworks that make it easy to set up and run federated learning experiments, but with different ecosystems:

## Flower

- An open‑source, framework‑agnostic FL platform (in Python) that lets you plug in PyTorch, TensorFlow, JAX, or other ML libraries on the client side.

- You write a small “client” class that knows how to fetch model parameters, train locally on its own data, and report updates back to the server; and you write a “server” spec that decides how to aggregate those updates.

- Flower handles communication, orchestration of rounds, client selection, timeouts, etc.

##  TensorFlow Federated (TFF)

Google’s open‑source FL library built on TensorFlow.

Provides a higher‑level API in which you describe your local training and evaluation computations in TensorFlow, and TFF automatically wraps them into a federated algorithm.

- TFF offers both simulation (all clients on one machine) and—less commonly—hooks for real‑world deployment.

# What is FedAvg?
<img width="1724" height="644" alt="image" src="https://github.com/user-attachments/assets/91e555b6-a698-413c-ad34-fd7a73e45b5c" />
<img width="1340" height="426" alt="image" src="https://github.com/user-attachments/assets/c5182419-6d0b-4739-8ec7-9024631cb52e" />
<img width="1646" height="380" alt="image" src="https://github.com/user-attachments/assets/b90432ba-0777-4c6c-8d75-9dd8eeaa3607" />
