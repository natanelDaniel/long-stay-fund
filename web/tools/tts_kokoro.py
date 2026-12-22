"""Offline narration for web/tools/record-demo.mjs with Kokoro-82M (Apache 2.0) through kokoro-onnx.

Called by record-demo.mjs with one argument, a JSON job file:
  {"model": ".../kokoro-v1.0.onnx", "voices": ".../voices-v1.0.bin", "voice": "af_heart",
   "speed": 1.0, "lang": "en-us", "items": [{"path": ".../s1-0.wav", "text": "..."}, ...]}
Writes each item as a 16-bit mono WAV at Kokoro's 24 kHz and prints VOICE=<name>.
With "phonemes": true it only prints each item's phonemes (to check how words will be read).

Setup (once): pip install kokoro-onnx, then put kokoro-v1.0.onnx and voices-v1.0.bin from
https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0 in ~/.cache/kokoro-onnx
(or set KOKORO_DIR). Everything then runs offline.
"""

import json
import sys
import wave

import numpy as np


def main(job_path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # phonemes are IPA; a Windows console code page cannot print them
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)

    from kokoro_onnx import Kokoro  # imported late so a missing package gives the message below

    tts = Kokoro(job["model"], job["voices"])
    voice = job.get("voice") or "af_heart"
    if voice not in tts.get_voices():
        raise SystemExit(f"unknown Kokoro voice {voice!r}; installed: {', '.join(sorted(tts.get_voices()))}")
    lang = job.get("lang") or "en-us"
    speed = float(job.get("speed") or 1.0)

    if job.get("phonemes"):
        for item in job["items"]:
            print(f"{item['text']}\n  -> {tts.tokenizer.phonemize(item['text'], lang)}")
        return

    for item in job["items"]:
        audio, rate = tts.create(item["text"], voice=voice, speed=speed, lang=lang)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).round().astype("<i2")
        with wave.open(item["path"], "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm.tobytes())
    print(f"VOICE=Kokoro {voice}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tts_kokoro.py <job.json>")
    try:
        main(sys.argv[1])
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}. Install it with: pip install kokoro-onnx") from e
