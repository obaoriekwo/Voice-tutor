#!/usr/bin/env python3
"""
Voice Tutor - a real-time, voice-controlled AI conversation partner

Talk; it answers out loud; talk again. No keyboard needed after start.
    microphone (always on) -> end-of-speech detection -> STT (Gemini) -> LLM (Gemini, streamed)
    -> TTS (Microsoft Edge neural voices, streamed) -> speaker

Personas (--persona):
    finnish-tutor   "Aino" practises spoken Finnish with you and corrects mistakes (default)
    assistant       a general English voice assistant

Advanced: BARGE-IN. The microphone stays open while the AI speaks. If you start talking, playback
stops within ~0.3 s and your new sentence is recorded. To avoid reacting to its own voice coming back
from the speakers (echo), it first measures how loud its own voice is in the microphone and only
counts clearly louder, sustained sound as an interruption.

Voice commands: "slower" / "hitaammin", "faster" / "nopeammin", "repeat" / "toista",
                "stop" / "odota" (stay quiet), "goodbye" / "lopeta" (end the session)

Every turn and every problem (noise, echo, false interruptions, network errors) is logged to
session_log.jsonl; --report summarises them for the evaluation.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import queue
import re
import statistics
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

RATE_IN, BLOCK = 16000, 480            # microphone: 16 kHz, 30 ms blocks
BLOCK_S = BLOCK / RATE_IN
RATE_OUT = 24000                        # Edge voices: 24 kHz mono MP3
LOG = Path("session_log.jsonl")

PERSONAS = {
    "finnish-tutor": {
        "voice": "fi-FI-NooraNeural",
        "languages": "Finnish or English (the speaker is learning Finnish and may mix both)",
        "greeting": "Hei! Olen Aino, suomen kielen opettajasi. Mitä sinulle kuuluu tänään?",
        "farewell": "Kiitos keskustelusta! Näkemiin!",
        "system": """You are Aino, a warm and patient Finnish conversation tutor in a SPOKEN conversation.
The learner's level is {level}. Speak mostly Finnish, in short, clear sentences that suit that level.
Every reply: one to three sentences, then ONE simple question that keeps the conversation going.
If the learner makes a mistake, first say the corrected sentence naturally ("Sanoisin: ..."), then continue.
If the learner speaks English or asks what something means, give a very short English explanation and
return to Finnish. Your words are read aloud by a text-to-speech voice: never use lists, markdown,
emojis, brackets or abbreviations. The learner's words come from speech recognition and may contain
recognition errors; if something makes no sense, kindly ask them to repeat.""",
    },
    "assistant": {
        "voice": "en-US-AriaNeural",
        "languages": "English",
        "greeting": "Hi! I'm your voice assistant. What would you like to talk about?",
        "farewell": "Thanks for talking with me. Goodbye!",
        "system": """You are a friendly, knowledgeable voice assistant in a SPOKEN conversation.
Answer in two or three short sentences of plain spoken English; offer to say more if the topic is big.
Your words are read aloud by a text-to-speech voice: never use lists, markdown, emojis or URLs.
The user's words come from speech recognition and may contain errors; if something makes no sense,
ask them to repeat. You have no internet access: say so if asked about current events.""",
    },
}
COMMANDS = {
    "exit":   ["goodbye", "good bye", "bye bye", "end the session", "stop the session", "quit", "exit",
               "lopeta", "lopetetaan", "näkemiin", "hei hei"],
    "quiet":  ["stop", "be quiet", "wait", "hold on", "hiljaa", "odota", "seis"],
    "slower": ["slower", "speak slower", "slow down", "more slowly", "hitaammin", "puhu hitaammin"],
    "faster": ["faster", "speak faster", "nopeammin", "puhu nopeammin"],
    "repeat": ["repeat", "repeat that", "say that again", "again please", "toista", "uudestaan",
               "sano uudestaan", "anteeksi mitä"],
}


class StageError(Exception):
    def __init__(self, stage: str, message: str):
        super().__init__(f"{stage}: {message}")
        self.stage = stage


def log_event(kind: str, **data):
    data = {"time": datetime.now().isoformat(timespec="seconds"), "event": kind, **data}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in data.items()},
                           ensure_ascii=False) + "\n")


def rms(block) -> float:
    import numpy as np
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))


# =========================================================================== microphone

class Mic:
    """Always-on microphone. The audio callback runs in PortAudio's thread and hands 30 ms blocks
    (with their capture time) to the asyncio loop."""

    def __init__(self, args, loop: asyncio.AbstractEventLoop):
        import sounddevice as sd
        self.q: asyncio.Queue = asyncio.Queue()
        self.min_level = args.min_level
        self.noise = 100.0

        def callback(indata, frames, t, status):
            loop.call_soon_threadsafe(self.q.put_nowait, (time.perf_counter(), indata[:, 0].copy()))
        try:
            self.stream = sd.InputStream(samplerate=RATE_IN, channels=1, dtype="int16", blocksize=BLOCK,
                                         device=args.input_device, callback=callback)
            self.stream.start()
        except sd.PortAudioError as e:
            raise SystemExit(f"Error: cannot open the microphone: {e} (see --list-devices)")

    async def block(self):
        try:
            return await asyncio.wait_for(self.q.get(), 2.0)
        except asyncio.TimeoutError:
            raise StageError("microphone", "no audio from the microphone - is it connected? (--list-devices)")

    def drain(self):
        while not self.q.empty():
            self.q.get_nowait()

    async def calibrate(self, seconds: float = 1.0):
        levels = [rms((await self.block())[1]) for _ in range(int(seconds / BLOCK_S))]
        self.noise = max(statistics.median(levels), 20.0)

    @property
    def threshold(self) -> float:
        return max(self.noise * 3.0, self.min_level)

    def learn_noise(self, level: float):
        self.noise = 0.97 * self.noise + 0.03 * max(level, 20.0)   # follows slow changes in room noise

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


class Utterance:
    def __init__(self, pcm, speech_end: float, stopped: float, barge_in: bool):
        self.pcm, self.speech_end, self.stopped, self.barge_in = pcm, speech_end, stopped, barge_in
        self.seconds = len(pcm) / RATE_IN
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE_IN)
            w.writeframes(pcm.tobytes())
        self.wav = buf.getvalue()


async def listen(mic: Mic, args, preroll: list | None = None) -> Utterance:
    """Wait for speech, then record until --silence seconds of quiet. With a preroll (barge-in),
    speech has already started."""
    import numpy as np
    blocks = list(preroll or [])
    started = time.perf_counter() if preroll else None
    last_voice = started or 0.0
    before = deque(maxlen=10)                 # keep 0.3 s before the speech starts
    voiced = 0
    while True:
        t, b = await mic.block()
        level = rms(b)
        loud = level > mic.threshold
        if started is None:
            before.append(b)
            if loud:
                voiced += 1
            else:
                voiced = 0
                mic.learn_noise(level)
            if voiced >= 3:                   # 90 ms of voice = speech started
                started = last_voice = t
                blocks = list(before)
            continue
        blocks.append(b)
        if loud:
            last_voice = t
        elif t - last_voice >= args.silence:  # end of turn
            break
        if t - started > args.max_seconds:
            break
    return Utterance(np.concatenate(blocks), speech_end=last_voice, stopped=t, barge_in=bool(preroll))


# =========================================================================== speaker

class Player:
    """Plays MP3 audio while it is still arriving; can be stopped instantly (barge-in)."""

    def __init__(self, device=None):
        self.q: queue.Queue = queue.Queue()
        self.device = device
        self.first_sound: float | None = None
        self.ended: float | None = None
        self.stopped = False
        self.played = 0.0                      # seconds of audio actually sent to the speaker
        self.error: Exception | None = None
        self.done = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def feed(self, data: bytes):
        if not self.stopped:
            self.q.put(data)

    def close(self):
        self.q.put(None)

    def stop(self):
        self.stopped = True
        self.q.put(None)

    def _run(self):
        import miniaudio
        import numpy as np
        import sounddevice as sd
        player = self

        class Source(miniaudio.StreamableSource):
            def __init__(self):
                self.buf, self.eof = b"", False

            def read(self, n: int) -> bytes:
                if player.stopped:
                    return b""
                if not self.buf and not self.eof:
                    item = player.q.get()
                    if item is None:
                        self.eof = True
                    else:
                        self.buf += item
                while len(self.buf) < n and not self.eof and not player.q.empty():
                    item = player.q.get_nowait()
                    if item is None:
                        self.eof = True
                    else:
                        self.buf += item
                out, self.buf = self.buf[:n], self.buf[n:]
                return out

        try:
            frames = miniaudio.stream_any(Source(), miniaudio.FileFormat.MP3, miniaudio.SampleFormat.SIGNED16,
                                          nchannels=1, sample_rate=RATE_OUT, frames_to_read=480)
            with sd.OutputStream(samplerate=RATE_OUT, channels=1, dtype="int16", device=self.device,
                                 latency="low") as out:
                for block in frames:
                    if self.stopped:
                        break
                    if self.first_sound is None:
                        self.first_sound = time.perf_counter() + float(out.latency or 0)
                    samples = np.frombuffer(block, dtype=np.int16)
                    out.write(samples)
                    self.played += len(samples) / RATE_OUT
                if self.stopped:
                    out.abort()                   # drop what is still in the device buffer
        except Exception as e:
            if not self.stopped and not (isinstance(e, miniaudio.DecodeError) and self.first_sound is None
                                         and self.q.empty()):
                self.error = e
        finally:
            self.ended = time.perf_counter()
            self.done.set()


def beep(device=None, freq: float = 660, seconds: float = 0.18):
    """A short local tone, so the user HEARS that something failed even when the network is down."""
    try:
        import numpy as np
        import sounddevice as sd
        t = np.arange(int(RATE_OUT * seconds)) / RATE_OUT
        sd.play((0.25 * 32767 * np.sin(2 * np.pi * freq * t) * np.hanning(len(t))).astype(np.int16),
                RATE_OUT, device=device)
    except Exception:
        pass


# =========================================================================== STT / LLM / TTS

def is_non_speech(text: str) -> bool:
    cleaned = re.sub(r"[<\[(][^>\])]*[>\])]", "", text or "")
    return not re.search(r"\w", cleaned)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def is_echo(transcript: str, spoken: str) -> bool:
    """Did the microphone just transcribe the AI's own voice coming back from the speakers?"""
    heard, said = words(transcript), set(words(spoken))
    return len(heard) >= 3 and bool(said) and sum(w in said for w in heard) / len(heard) >= 0.7


def find_command(text: str) -> str | None:
    w = words(text)
    if not w or len(w) > 5:                  # commands are short; longer speech is conversation
        return None
    phrase = " ".join(w)
    for command, triggers in COMMANDS.items():
        if any(phrase == t or (len(w) <= 3 and f" {t} " in f" {phrase} ") for t in triggers):
            return command
    return None


def llm_error(stage: str, e: Exception) -> StageError:
    from openai import (APIConnectionError, APITimeoutError, AuthenticationError, NotFoundError,
                        RateLimitError)
    if isinstance(e, AuthenticationError):
        return StageError(stage, "authentication failed - check GEMINI_API_KEY")
    if isinstance(e, RateLimitError):
        return StageError(stage, "rate limit or quota exceeded - wait a minute")
    if isinstance(e, NotFoundError):
        return StageError(stage, "model not found - check --model")
    if isinstance(e, APITimeoutError):
        return StageError(stage, "the request timed out")
    if isinstance(e, APIConnectionError):
        return StageError(stage, "network error - could not reach the AI service")
    return StageError(stage, f"the AI service returned an error: {e}")


class LLM:
    def __init__(self, args):
        from openai import AsyncOpenAI
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise SystemExit('Error: GEMINI_API_KEY is not set. In PowerShell: $env:GEMINI_API_KEY="your-key"')
        base = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
        self.client = AsyncOpenAI(api_key=key, base_url=base, timeout=20, max_retries=1)
        self.model = args.model
        self.extra = {} if args.reasoning == "default" else {"reasoning_effort": args.reasoning}

    async def create(self, stage: str, **params):
        from openai import BadRequestError, OpenAIError
        try:
            return await self.client.chat.completions.create(model=self.model, **params, **self.extra)
        except BadRequestError as e:
            if self.extra and any(w in str(e).lower() for w in ("reason", "think", "effort")):
                self.extra = {}                      # this model does not accept the setting
                return await self.create(stage, **params)
            raise llm_error(stage, e)
        except OpenAIError as e:
            raise llm_error(stage, e)

    async def transcribe(self, utt: Utterance, languages: str) -> str:
        r = await self.create("STT", temperature=0, messages=[{"role": "user", "content": [
            {"type": "text", "text": f"Transcribe this speech exactly as spoken. Language: {languages}. "
                                     "Keep each word in the language it was spoken in. Output only the "
                                     "transcript with punctuation. If there is no clear speech, output nothing."},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(utt.wav).decode(), "format": "wav"}}]}])
        return (r.choices[0].message.content or "").strip()

    async def reply(self, messages: list, timing: dict):
        """Stream the answer; yields text pieces."""
        from openai import OpenAIError
        timing["llm_start"] = time.perf_counter()
        stream = await self.create("LLM", stream=True, temperature=0.7, max_tokens=300, messages=messages)
        try:
            async for chunk in stream:
                piece = chunk.choices[0].delta.content if chunk.choices else None
                if piece:
                    timing.setdefault("llm_first_token", time.perf_counter())
                    yield piece
        except OpenAIError as e:
            raise llm_error("LLM", e)


class Chunker:
    """Cut streamed text into speakable pieces (sentences; the first piece may end at a comma)."""
    END = re.compile(r"[.!?…]+[\"'»”)]*\s")
    CLAUSE = re.compile(r"[,;:]\s")

    def __init__(self):
        self.buf, self.count = "", 0

    def push(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while True:
            m = self.END.search(self.buf)
            if not m and len(self.buf) >= (40 if self.count == 0 else 160):
                clauses = list(self.CLAUSE.finditer(self.buf))
                m = clauses[-1] if clauses else None
            if not m:
                return out
            piece, self.buf = self.buf[:m.end()].strip(), self.buf[m.end():]
            if piece:
                out.append(piece)
                self.count += 1

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


async def tts_stream(text: str, voice: str, rate: str):
    import aiohttp
    import edge_tts
    clean = re.sub(r"[*_#`~>\[\]]", "", text)       # never read markdown symbols aloud
    for attempt in range(2):
        got = False
        try:
            async for chunk in edge_tts.Communicate(clean, voice, rate=rate).stream():
                if chunk["type"] == "audio" and chunk["data"]:
                    got = True
                    yield chunk["data"]
            return
        except (aiohttp.ClientError, asyncio.TimeoutError, edge_tts.exceptions.EdgeTTSException) as e:
            if got or attempt == 1:
                raise StageError("TTS", f"{type(e).__name__}: {e}")
            await asyncio.sleep(0.3)


# =========================================================================== speaking with barge-in

async def watch_for_barge_in(mic: Mic, player: Player, args) -> tuple[list, float] | None:
    """While the AI is speaking, listen for the user. Returns (speech blocks, detection time) or None.

    Echo protection: during the first --echo-cal seconds of playback, the microphone level is taken
    as the level of the AI's own voice coming back from the speakers. An interruption must be clearly
    louder than that (x --barge-factor) for --barge-ms."""
    recent = deque(maxlen=15)
    echo_levels: list[float] = []
    voiced = 0
    need = max(1, int(args.barge_ms / 1000 / BLOCK_S))
    while not player.done.is_set():
        try:
            t, b = await asyncio.wait_for(mic.q.get(), 0.2)
        except asyncio.TimeoutError:
            continue
        level = rms(b)
        recent.append(b)
        start = player.first_sound
        if start is not None and t < start + args.echo_cal:
            echo_levels.append(level)           # calibrating: this is (mostly) our own voice
            voiced = 0
            continue
        threshold = mic.threshold * args.barge_factor
        if echo_levels:
            loud_echo = statistics.quantiles(echo_levels, n=10)[-1] if len(echo_levels) >= 2 else echo_levels[0]
            threshold = max(threshold, loud_echo * args.barge_factor)
        voiced = voiced + 1 if level > threshold else 0
        if voiced >= need:
            return list(recent)[-(need + 6):], time.perf_counter()
    return None


MP3_BYTES_PER_S = 48000 / 8      # Edge voices: 48 kbit/s MP3


async def speak(ctx, pieces, spoken: list) -> tuple[dict, tuple | None]:
    """Synthesise and play text pieces (an async iterator) while watching for interruptions.
    `spoken` receives the pieces the listener actually heard (at least partly).
    Returns (timing, barge-in result or None)."""
    args, mic = ctx["args"], ctx["mic"]
    player = Player(args.output_device)
    timing: dict = {}
    queued: list[tuple[float, str]] = []        # (start position in the audio, s; text)
    fed = {"bytes": 0}

    async def produce():
        try:
            async for piece in pieces:
                queued.append((fed["bytes"] / MP3_BYTES_PER_S, piece))
                timing.setdefault("tts_start", time.perf_counter())
                async for audio in tts_stream(piece, ctx["voice"], ctx["rate"]):
                    timing.setdefault("tts_first_audio", time.perf_counter())
                    fed["bytes"] += len(audio)
                    player.feed(audio)
                    if player.stopped:
                        return
        finally:
            player.close()
        await asyncio.to_thread(player.done.wait)

    speaking = asyncio.create_task(produce())
    watching = asyncio.create_task(watch_for_barge_in(mic, player, args)) if args.barge_in else None
    tasks = {speaking} | ({watching} if watching else set())
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

    barge = None
    if watching and watching in done and watching.result():
        barge = watching.result()
        player.stop()
        speaking.cancel()
        await asyncio.to_thread(player.done.wait, 2)
        timing["stop_s"] = (player.ended or time.perf_counter()) - barge[1]
        try:
            await speaking
        except (asyncio.CancelledError, StageError):
            pass
    else:
        if watching:
            watching.cancel()
            try:
                await watching
            except (asyncio.CancelledError, StageError):
                pass
        try:
            await speaking                          # raises StageError on TTS/LLM failure
        except Exception:
            player.stop()
            raise
        # ignore the last echo of our own voice still in the room / device buffer
        await asyncio.sleep(0.25)
        mic.drain()
    if player.error:
        raise StageError("playback", str(player.error))
    heard = [text for start, text in queued if not barge or start < player.played]
    spoken.extend(heard)
    timing["first_sound"] = player.first_sound
    timing["barge_after_s"] = (barge[1] - player.first_sound) if barge and player.first_sound else None
    return timing, barge


async def fixed(text: str):
    """Async iterator over the sentences of a fixed text (greeting, repeat, farewell)."""
    chunker = Chunker()
    for piece in chunker.push(text + " ") + chunker.flush():
        yield piece


# =========================================================================== conversation

async def handle_turn(ctx, utt: Utterance) -> tuple[list | None, bool]:
    """One user turn. Returns (barge-in preroll for the next turn, keep_going)."""
    args, llm, persona = ctx["args"], ctx["llm"], ctx["persona"]
    t = time.perf_counter()
    text = await llm.transcribe(utt, persona["languages"])
    stt_s = time.perf_counter() - t

    if is_non_speech(text):
        kind = "false_barge_in" if utt.barge_in else "noise"
        print(f"  ({'false interruption - only noise' if utt.barge_in else 'only noise heard'}: ignored)")
        log_event(kind, transcript=text, speech_s=utt.seconds)
        return None, True
    if is_echo(text, ctx["last_reply"]):
        print(f"  (heard my own voice: \"{text}\" - ignored)")
        log_event("echo", transcript=text, barge_in=utt.barge_in)
        return None, True
    print(f"  You:  {text}")

    command = find_command(text)
    if command:
        log_event("command", command=command, transcript=text, stt_s=stt_s)
        if command == "exit":
            print(f"  AI:   {persona['farewell']}")
            try:
                await speak(ctx, fixed(persona["farewell"]), [])
            except StageError:
                pass
            return None, False
        if command == "quiet":
            print("  (OK - quiet. Speak when you're ready.)")
            return None, True
        if command in ("slower", "faster"):
            current = int(ctx["rate"].rstrip("%"))
            new = max(-50, min(50, current + (-15 if command == "slower" else 15)))
            ctx["rate"] = f"{new:+d}%"
            print(f"  (speaking rate now {ctx['rate']})")
        if command in ("slower", "faster", "repeat") and ctx["last_reply"]:
            _, barge = await speak(ctx, fixed(ctx["last_reply"]), [])
            return (barge[0] if barge else None), True
        return None, True

    ctx["history"].append({"role": "user", "content": text})
    messages = [{"role": "system", "content": ctx["system"]}] + ctx["history"][-args.memory:]
    timing: dict = {}
    full: list[str] = []

    async def pieces():
        chunker = Chunker()
        async for part in llm.reply(messages, timing):
            full.append(part)
            for piece in chunker.push(part):
                yield piece
        for piece in chunker.flush():
            yield piece

    spoken: list[str] = []
    print("  AI:   ", end="", flush=True)
    speak_timing, barge = await speak(ctx, pieces(), spoken)
    said = " ".join(spoken)
    print(said + ("  [interrupted]" if barge else ""))
    ctx["last_reply"] = said
    ctx["history"].append({"role": "assistant",
                           "content": said + (" [the user interrupted me here]" if barge else "")})

    first_sound = speak_timing.get("first_sound")
    m = {"speech_s": utt.seconds, "endpoint_s": utt.stopped - utt.speech_end, "stt_s": stt_s,
         "llm_ttft_s": timing.get("llm_first_token", time.perf_counter()) - timing.get("llm_start", 0),
         "tts_ttfa_s": (speak_timing.get("tts_first_audio") or 0) - (speak_timing.get("tts_start") or 0),
         "latency_s": (first_sound - utt.speech_end) if first_sound else None,
         "interrupted": bool(barge), "barge_after_s": speak_timing.get("barge_after_s"),
         "stop_s": speak_timing.get("stop_s"), "after_barge_in": utt.barge_in,
         "user": text, "reply": said}
    log_event("turn", **m)
    if m["latency_s"] is not None:
        extra = f" | interrupted after {m['barge_after_s']:.1f} s, stopped in {m['stop_s']:.2f} s" if barge else ""
        print(f"  [latency {m['latency_s']:.2f} s = end-of-speech {m['endpoint_s']:.2f} + STT {stt_s:.2f} + "
              f"LLM first token {m['llm_ttft_s']:.2f} + TTS first audio {m['tts_ttfa_s']:.2f} + playback{extra}]")
    return (barge[0] if barge else None), True


async def main_async(args) -> int:
    persona = PERSONAS[args.persona]
    loop = asyncio.get_running_loop()
    ctx = {"args": args, "persona": persona, "llm": LLM(args), "voice": args.voice or persona["voice"],
           "rate": args.rate, "history": [], "last_reply": "",
           "system": persona["system"].format(level=args.level)}
    mic = Mic(args, loop)
    ctx["mic"] = mic
    print(f"Voice {args.persona} | STT+LLM {args.model} | voice {ctx['voice']} | "
          f"barge-in {'ON' if args.barge_in else 'OFF'} | end of turn after {args.silence} s silence")
    print("Measuring room noise for 1 second - please stay quiet...")
    await mic.calibrate()
    print(f"Noise level {mic.noise:.0f}, speech threshold {mic.threshold:.0f}. "
          "Just talk. Say 'goodbye' (or press Ctrl+C) to stop.\n")
    log_event("session_start", persona=args.persona, model=args.model, voice=ctx["voice"],
              barge_in=args.barge_in, silence=args.silence, noise=mic.noise)

    preroll = None
    errors_in_a_row = 0
    try:
        try:
            print(f"  AI:   {persona['greeting']}")
            ctx["last_reply"] = persona["greeting"]
            _, barge = await speak(ctx, fixed(persona["greeting"]), [])
            preroll = barge[0] if barge else None
        except StageError as e:
            print(f"  [warning] could not speak the greeting: {e}")
        keep_going = True
        while keep_going:
            try:
                if preroll is None:
                    print("  ...listening")
                utt = await listen(mic, args, preroll)
                preroll, keep_going = await handle_turn(ctx, utt)
                errors_in_a_row = 0
            except StageError as e:
                errors_in_a_row += 1
                preroll = None
                print(f"\n  [error] {e}")
                log_event("error", stage=e.stage, message=str(e))
                beep(args.output_device)
                if e.stage == "microphone" or errors_in_a_row >= 5:
                    print("  Too many errors in a row - stopping.")
                    return 1
                wait = min(2 * errors_in_a_row, 8)
                print(f"  Trying again in {wait} s. Check the internet connection if this repeats.")
                await asyncio.sleep(wait)
                mic.drain()
    finally:
        mic.close()
        log_event("session_end")
    print(f"\nSession logged to {LOG}. Evaluation summary: python voice_tutor.py --report")
    return 0


# =========================================================================== report

def report() -> int:
    if not LOG.exists():
        print("No session log yet.")
        return 1
    events = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    turns = [e for e in events if e["event"] == "turn"]
    count = lambda kind: sum(e["event"] == kind for e in events)
    lines = ["# Voice tutor - evaluation report", ""]
    sessions = count("session_start")
    lines.append(f"Sessions: {sessions} | conversation turns: {len(turns)} | voice commands: {count('command')}")
    lat = [t["latency_s"] for t in turns if t.get("latency_s") is not None and not t.get("interrupted")]
    lat = lat or [t["latency_s"] for t in turns if t.get("latency_s") is not None]

    def stat(values):
        return (f"median {statistics.median(values):.2f} s (min {min(values):.2f}, max {max(values):.2f}, "
                f"n={len(values)})") if values else "no data"

    lines += ["", "## Response latency (end of user speech -> first sound of the answer)", "",
              f"- Total: {stat(lat)}",
              f"- End-of-speech wait: {stat([t['endpoint_s'] for t in turns])}",
              f"- STT: {stat([t['stt_s'] for t in turns])}",
              f"- LLM first token: {stat([t['llm_ttft_s'] for t in turns])}",
              f"- TTS first audio: {stat([t['tts_ttfa_s'] for t in turns if t['tts_ttfa_s'] > 0])}"]
    inter = [t for t in turns if t.get("interrupted")]
    lines += ["", "## Interruptions (barge-in)", "",
              f"- Interruptions detected: {len(inter)}",
              f"- Time to stop the voice after detection: {stat([t['stop_s'] for t in inter if t.get('stop_s')])}",
              f"- False interruptions (only noise): {count('false_barge_in')}",
              f"- Own voice heard back (echo) and ignored: {count('echo')}",
              "", "## Robustness", "",
              f"- Noise-only recordings ignored: {count('noise')}",
              f"- Errors: {count('error')}"]
    by_stage: dict[str, int] = {}
    for e in events:
        if e["event"] == "error":
            by_stage[e["stage"]] = by_stage.get(e["stage"], 0) + 1
    lines += [f"  - {stage}: {n}" for stage, n in by_stage.items()]
    lines += ["", "## Transcripts (check for recognition mistakes)", ""]
    lines += [f"- {t['time']}: \"{t['user']}\"" for t in turns[-20:]]
    text = "\n".join(lines)
    print(text)
    Path("evaluation_report.md").write_text(text + "\n", encoding="utf-8")
    print("\nSaved to evaluation_report.md")
    return 0


# =========================================================================== main

def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    p = argparse.ArgumentParser(description="A real-time voice-controlled AI tutor / assistant.")
    p.add_argument("--persona", default="finnish-tutor", choices=PERSONAS, help="default: finnish-tutor")
    p.add_argument("--level", default="intermediate (B1)", help="learner level for the tutor")
    p.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model for STT and replies")
    p.add_argument("--reasoning", default="minimal", help="reasoning effort; 'default' = don't send")
    p.add_argument("--voice", help="Edge TTS voice (default per persona)")
    p.add_argument("--rate", default="+0%", help="speaking rate, e.g. -10%%")
    p.add_argument("--silence", type=float, default=0.8, help="silence that ends your turn, s (default 0.8)")
    p.add_argument("--max-seconds", type=float, default=25, help="longest single utterance, s")
    p.add_argument("--min-level", type=float, default=300, help="minimum microphone level for speech")
    p.add_argument("--no-barge-in", dest="barge_in", action="store_false",
                   help="do not listen while the AI speaks (use with loudspeakers if echo is a problem)")
    p.add_argument("--barge-factor", type=float, default=2.0, help="how much louder than echo/noise (default 2)")
    p.add_argument("--barge-ms", type=float, default=300, help="speech needed to interrupt, ms (default 300)")
    p.add_argument("--echo-cal", type=float, default=0.6, help="echo measuring time at the start of speech, s")
    p.add_argument("--memory", type=int, default=16, help="messages of conversation history to send")
    p.add_argument("--input-device", type=int, help="microphone number (--list-devices)")
    p.add_argument("--output-device", type=int, help="speaker number (--list-devices)")
    p.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    p.add_argument("--report", action="store_true", help="summarise session_log.jsonl and exit")
    args = p.parse_args()
    if args.report:
        return report()
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0
    if not 0.2 <= args.silence <= 3:
        p.error("--silence must be between 0.2 and 3 seconds")
    if not re.fullmatch(r"[+-]\d{1,2}%", args.rate):
        p.error("--rate must look like +10% or -15%")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(0)
