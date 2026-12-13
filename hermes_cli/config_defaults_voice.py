"""Voice defaults shared by configuration loaders and the gateway."""

VOICE_DEFAULTS = {
    # How the Desktop voice conversation is wired:
    #   chained  — STT → Hermes turn → TTS (the stt.* / tts.* providers below)
    #   gpt-live — one full-duplex voice model (OpenAI GPT-Live) owns the mic and speaker and
    #              DELEGATES every real request to Hermes (any model / provider you have
    #              selected); needs an OpenAI API key. $0.05/min voice layer billing.
    "voice_chat_mode": "chained",
    "gpt_live": {
        "model": "gpt-live-1",
        "voice": "marin",  # marin | quartz | ripple | vesper | willow | stone | gleam | meridian | ...
        # Extra sentences appended to the live model's conversation persona (tone, pacing, language).
        "instructions": "",
        # optional "api_key" / "base_url" keys override the OpenAI audio credentials for this mode only
    },
    "record_key": "ctrl+b",
    "submit_mode": "direct",  # TUI: direct submits immediately; draft = editable transcript
    "max_recording_seconds": 120,
    "auto_tts": False,
    "auto_tts_mode": "all",  # all (legacy) | voice_only (audio only after voice input)
    # Desktop remote clients call STT/TTS providers DIRECTLY (config + key fetched over
    # authenticated REST at session start) instead of relaying via the gateway.
    "client_direct": True,
    "beep_enabled": True,  # record start/stop beeps in CLI voice mode
    "beep_volume": 0.3,  # beep amplitude multiplier, 0.0-1.0
    "thinking_sound": True,  # ambient bubble sound while the agent works (volume = beep_volume)
    "silence_threshold": 200,  # RMS below this = silence (0-32767)
    # End-of-utterance window. One fixed value serves neither end: shipped assistants sit near
    # 500 ms for a command, and published work found that window cutting off ~36% of complex
    # utterances, with 1–2.5 s the band for long free-form speech. So: commit fast until the
    # live partial passes ``long_utterance_words``, then give the long band.
    "silence_duration": 0.8,  # seconds of silence before auto-stop (short/command band)
    "silence_duration_long": 2.2,  # ...once the utterance looks like a real request
    "long_utterance_words": 8,  # word count at which the long band takes over
    # How much of a reply is spoken (speech/synthesis/spoken_render.py):
    #   headline — ~20 words, the verdict plus one consequence (default for conversation)
    #   brief    — ~50 words
    #   full     — verbatim; only an explicit "read this aloud" or "read it all" does this
    # Overridable per session by voice ("shorter" / "read it all").
    "spoken_tier": "headline",
    # Voice turns get a spoken-register instruction: verdict in ~30 words, detail under a
    # "Details" heading on screen but never read aloud (agent/voice_turn_route.py). This is the
    # lever that makes a conversation answer short at the source, where streaming playback would
    # otherwise read every sentence of a long reply.
    "spoken_register": True,
    # Spoken controls steer the voice layer, not the agent. Mapping of phrase -> command
    # (shorter | detail | repeat | rest) merged over the built-in vocabulary; [] disables.
    "control_phrases": {},
    # Speech detector for the live recorder (speech/voice/vad.py):
    #   silero — ONNX model, measured 0.08 ms per 96 ms window (RTF 0.0008) on one CPU thread.
    #            Separates speech from a moved noise floor: on a 5.9 s TTS file the absolute-RMS
    #            rule called 93% of blocks speech (pauses included) where Silero called 38%.
    #   energy — the historical fixed-threshold rule, used automatically when the model or
    #            onnxruntime is missing. A VAD engine must never take voice mode down.
    "vad": {"engine": "silero", "model": "~/.hermes/models/silero_vad.onnx", "threshold": 0.5},
    "barge_in": True,  # interrupt the agent / stop TTS when the user starts talking
    # Trip suppression after TTS onset (mic stays live the whole turn).
    "barge_in_grace_seconds": 0.5,
    # Speech trigger = quiet-room floor x this (floor calibrated BEFORE playback).
    "barge_in_threshold_multiplier": 3.0,
    # Saying EXACTLY one of these (case-insensitive, punctuation ignored) ends the voice chat
    # instead of going to the agent. [] disables.
    "stop_phrases": ["stop"],
}
