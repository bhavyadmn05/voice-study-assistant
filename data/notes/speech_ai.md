# Speech Technology: ASR and TTS (Lab Notes)

Automatic speech recognition, or ASR, converts spoken audio into text. Whisper is an open speech recognition model from OpenAI. It is an encoder-decoder transformer trained on about 680,000 hours of labelled audio, which makes it fairly robust to accents and background noise. Larger Whisper models are more accurate but slower.

The standard metric for ASR is word error rate, or WER. It is the number of substitutions, deletions and insertions needed to turn the recognised text into the reference text, divided by the number of words in the reference. A lower WER is better, and a WER of 0.05 means about five errors per hundred words.

Text-to-speech, or TTS, does the reverse and turns text into audio. Modern neural TTS systems first predict an acoustic representation such as a mel spectrogram and then use a vocoder to turn it into a waveform. Quality is usually judged by listeners using a mean opinion score.

A voice assistant chains three stages: ASR, a language model for reasoning, and TTS. Latency adds up across the stages, so each one should be measured separately.
