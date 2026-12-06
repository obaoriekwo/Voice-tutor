# Voice Tutor - real-time voice-controlled AI

A hands-free spoken conversation partner. Just talk: it detects when you have finished, answers out
loud, and listens again. **You can interrupt it while it is speaking** (barge-in).

```
microphone (always on) → end-of-speech detection → STT → LLM (streamed) → TTS (streamed) → speaker
                       ↑_________ barge-in: your voice stops the playback ___________|
```

| Part | Used |
|---|---|
| STT + conversation | Google Gemini `gemini-3.5-flash-lite` (free API key) |
| TTS | Microsoft Edge neural voices via `edge-tts` (free, no key), streamed MP3 |
| Audio | `sounddevice` (microphone/speaker), `miniaudio` (MP3 decoding while downloading) |

## Personas

- `--persona finnish-tutor` (default): **Aino** practises spoken Finnish with you at your level
  (`--level`). She corrects mistakes ("Sanoisin: ..."), explains words briefly in English when asked,
  and always ends with a question.
- `--persona assistant`: a general English voice assistant.

## Setup and use (Windows PowerShell)

```powershell
pip install -r requirements.txt
$env:GEMINI_API_KEY="your-key"
python voice_tutor.py                          # Finnish tutor
python voice_tutor.py --persona assistant      # English assistant
python voice_tutor.py --no-barge-in            # half-duplex: never listens while speaking
python voice_tutor.py --report                 # evaluation summary -> evaluation_report.md
```

Voice commands: **"slower" / "hitaammin"**, **"faster" / "nopeammin"**, **"repeat" / "toista"**,
**"stop" / "odota"** (stay quiet), **"goodbye" / "lopeta"** (end).

## How the hard parts work

- **End of speech:** the room noise is measured at start-up and followed continuously. Speech means
  3 blocks (90 ms) above 3× the noise level. The turn ends after `--silence` (0.8 s) of quiet.
- **Barge-in:** the microphone stays open while the AI speaks. For the first 0.6 s of each answer,
  the program measures how loud its *own* voice is in the microphone (echo). An interruption must
  be 2× louder than that echo for 300 ms. Playback then stops at once (the audio buffer is dropped),
  and your speech, including the 300 ms already heard, becomes the next turn.
- **Echo protection, second layer:** if the transcript matches what the AI itself just said, it is
  ignored as "heard my own voice".
- **What was actually heard:** after an interruption, only the sentences that were really played are
  kept in the conversation history, so the AI knows where it was cut off.
- **Noise:** transcripts such as `<noise>` are ignored. A noise-triggered interruption is logged as
  a *false interruption*.
- **Network failure:** clear message + a local beep (works offline) + a retry with increasing wait.
  The program stops after 5 errors in a row.

Everything is logged to `session_log.jsonl`: latency per stage, interruptions (when, how fast it
stopped), false interruptions, echo, noise and errors.

## Evaluation tests

| Test | How |
|---|---|
| Response latency | 5+ normal turns, then `--report` |
| Transcription mistakes | Compare what you said with the "You:" lines (and the transcript list in the report) |
| Background noise | Talk with music or a video playing nearby |
| Interruptions | Interrupt Aino in the middle of a long answer |
| Echo | Repeat the interruption test with loudspeakers vs headphones |
| Network failure | Turn off Wi-Fi in the middle of a session, then turn it back on |
| End of turn | Pause in the middle of a sentence ("I want to... go to the shop"); try `--silence 0.5` and `1.2` |
