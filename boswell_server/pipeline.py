"""One recording in, the phone's raw ingredients out.

The phone assembles transcripts itself (Lines.build, its vocabulary, matching
against its people), so the server returns exactly what the phone's own
models would have produced, from bigger ones:

  speech    seconds anyone speaks (pyannote); under SPEECH_MIN_S the rest is skipped
  words     [{text, start, end}] -- Parakeet TDT 0.6B v3, full precision on the GPU
  speakers  [{index, turns: [{start, end}], seconds, voiceprint, snr_db}] -- pyannote community-1 on
            the GPU; speakers numbered by first turn, as the phone's Diarizer does;
            voiceprints in the model the phone asked for (VOICE_MODELS), on the GPU;
            snr_db how far the voice stands above the recording's noise floor (snr_db)
  sounds    [{label, score, at}] -- CED-Mini, windowed exactly as the phone's SoundTagger

Each step mirrors a phone function, named in its docstring.
"""
import os
import threading
import time
from contextlib import nullcontext

import numpy as np

from .config import MODELS, SR, VOICE_MODELS

SPEECH_MIN_S = 0.3          # Diarizer.SPEECH_MIN_S
MIN_VOICEPRINT_S = 0.8      # Diarizer.MIN_VOICEPRINT_S
# Sounds.kt
WINDOW_S, HOP_S, WINDOW_MIN, WINDOW_KEEP, WHOLE_KEEP, FLOOR, KEEP = 10.0, 5.0, 0.25, 0.35, 0.20, 0.02, 10


BOOST_ALPHA = 0.5
MAX_HOTWORDS = 300


SNR_FRAME, SNR_HOP = 512, 160    # Snr.kt


def _frame_energy(x):
    if len(x) < SNR_FRAME:
        x = np.pad(x, (0, SNR_FRAME - len(x)))
    k = 1 + (len(x) - SNR_FRAME) // SNR_HOP
    idx = np.arange(SNR_FRAME)[None, :] + SNR_HOP * np.arange(k)[:, None]
    return (x[idx] ** 2).mean(1)


def snr_db(audio, turns):
    """Snr.db: a voice's speech level (the loudest 70% of its turns' frames) over the
    recording's noise floor (the 10th percentile of all its frames), in dB. The phone
    decides on it whether a voice is near enough to trust: the owner's own voice is the near one."""
    audio = np.asarray(audio, dtype=np.float64)
    e = _frame_energy(np.concatenate([audio[int(s * SR):int(e * SR)] for s, e in turns]))
    loud = e[e >= np.percentile(e, 30)]
    return float(10 * np.log10(loud.mean() + 1e-12) - 10 * np.log10(np.percentile(_frame_energy(audio), 10) + 1e-12))


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def boost_phrases(terms) -> tuple:
    """The phone's words, as Parakeet might write them: as given, lowercase, and run-together
    names split ("OpenRouter" -> "open router"). Boosting matches the model's own spelling and
    spacing exactly, so a variant it might use has to be listed (measured: "open router" wasn't
    changed by boosting "OpenRouter" alone)."""
    import re
    out = []
    for t in list(terms)[:MAX_HOTWORDS]:
        t = " ".join(str(t).split())
        if not t or len(t) > 60:
            continue
        split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t)
        for v in (t, t.lower(), split, split.lower()):
            if v not in out:
                out.append(v)
    return tuple(sorted(out))


def words_from_tokens(tokens, timestamps, audio_seconds, max_word=1.0):
    """Words.fromTokens: a token starting with a space starts a word; a word ends at
    the next word's start, capped so one before a silence doesn't swallow it."""
    acc = []
    for i, tok in enumerate(tokens):
        t = float(timestamps[i]) if i < len(timestamps) else (float(timestamps[-1]) if len(timestamps) else 0.0)
        if not tok.strip():
            acc.append(["", t])
            continue
        if tok.startswith(" ") or not acc:
            acc.append([tok.lstrip(), t])
        elif acc[-1][0] == "":
            acc[-1] = [tok, acc[-1][1]]
        else:
            acc[-1][0] += tok
    words = [w for w in acc if w[0].strip()]
    out = []
    for i, (text, start) in enumerate(words):
        nxt = words[i + 1][1] if i + 1 < len(words) else audio_seconds
        out.append({"text": text, "start": round(start, 3), "end": round(max(start, min(nxt, start + max_word)), 3)})
    return out



def _speech_main(conn, provider, threads):
    """The sound-tagging helper process: CED through sherpa-onnx's CUDA build.

    Its own process because sherpa-onnx bundles an ONNX Runtime (1.28) that
    refuses to start once PyTorch or onnxruntime-gpu (1.30) is loaded in the
    same process -- and the main process needs both for pyannote and voiceprints.
    """
    try:
        import sherpa_onnx
        c = MODELS / "ced-mini"
        tagger = sherpa_onnx.AudioTagging(sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(ced=str(c / "model.onnx"), num_threads=2, provider=provider),
            labels=str(c / "class_labels_indices.csv"), top_k=20))
    except Exception as e:
        conn.send(("error", repr(e)))   # say so, rather than leave the server waiting
        return
    conn.send(("ready", None))
    while True:
        msg = conn.recv()
        if msg is None:
            return
        kind, audio = msg
        try:
            if kind == "tag":
                s = tagger.create_stream(); s.accept_waveform(SR, audio)
                conn.send(("ok", {e.name: float(e.prob) for e in tagger.compute(s, 20)}))
        except Exception as e:
            conn.send(("error", repr(e)))


def _nvidia_libs() -> str:
    """CUDA and cuDNN as PyTorch installed them (nvidia-* wheels), for sherpa-onnx's CUDA provider."""
    import glob, site
    dirs = []
    for sp in site.getsitepackages():
        dirs += sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    return ":".join(dirs)


class SpeechHelper:
    def __init__(self, provider, threads):
        import multiprocessing as mp
        # The helper is a fresh interpreter: its loader reads this when it starts.
        libs = _nvidia_libs()
        if libs and libs not in os.environ.get("LD_LIBRARY_PATH", ""):
            os.environ["LD_LIBRARY_PATH"] = libs + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_speech_main, args=(child, provider, threads), daemon=True)
        self.proc.start()
        # A helper that dies without a word would leave this waiting forever.
        if not self.conn.poll(120):
            self.proc.kill()
            raise RuntimeError("the sound-tagging helper didn't start within two minutes")
        kind, msg = self.conn.recv()
        if kind != "ready":
            raise RuntimeError(f"the sound-tagging helper didn't start: {msg}")

    def ask(self, kind, audio):
        self.conn.send((kind, np.ascontiguousarray(audio, dtype=np.float32)))
        status, value = self.conn.recv()
        if status != "ok":
            raise RuntimeError(value)
        return value

class Engine:
    """The server processes audio in order using whichever GPU is available, or the CPU when no CUDA GPU is available."""

    def __init__(self, asr_threads: int = 8, provider: str | None = None):
        self.lock = threading.Lock()
        self.low_vram = os.getenv("BOSWELL_LOW_VRAM", "").lower() in {"1", "true", "yes"}
        self.provider = provider or ("cuda" if _cuda() else "cpu")   # sherpa-onnx uses CPU when CUDA isn't available
        self.asr_threads = asr_threads
        self.remote_stt_url = os.getenv("BOSWELL_STT_URL")
        self.remote_stt_model = os.getenv("BOSWELL_STT_MODEL", "parakeet-tdt-v3:0.6b")
        self.remote_stt_segment_fallback = os.getenv("BOSWELL_STT_SEGMENT_FALLBACK", "").lower() in {"1", "true", "yes"}
        self.remote_stt_timing_mode = "word"
        self._diar = self._asr = self._helper = None
        self._vp = {}

    # ------------------------------------------------------------ models

    def diarizer(self):
        if self._diar is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import torch
            from pyannote.audio import Pipeline
            # community-1 over 3.1, measured on stitched Omi conversations (tools/diar_bench.py): DER 31.1% vs
            # 36.1%, the right number of speakers in 53 of 80 vs 38, at the same speed. CC-BY-4.0.
            p = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
            if self.low_vram:
                p.segmentation_batch_size = p.embedding_batch_size = 2
            p.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            self._diar = p
        return self._diar

    def speech(self) -> SpeechHelper:
        """CED, in the helper process (started first, before torch loads here)."""
        if self._helper is None:
            self._helper = SpeechHelper(self.provider, 2)
        return self._helper

    def asr(self):
        """Parakeet TDT 0.6B v3 through NVIDIA NeMo on the GPU (~0.1 s per 30 s clip on a 4090), so it can
        boost the phone's own words while decoding (GPU phrase boosting)."""
        if self._asr is None:
            import logging
            import nemo.collections.asr as nemo_asr
            from nemo.utils import logging as nemo_logging
            nemo_logging.setLevel(logging.ERROR)
            m = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
            self._asr = m.cuda().eval() if _cuda() else m.eval()
            self._boost(())
        return self._asr

    _boosted: tuple | None = None

    def _boost(self, phrases: tuple):
        """Set the words to boost (empty: none). Rebuilding the boosting tree takes ~0.07 s, so only on change."""
        if phrases == self._boosted:
            return
        import copy
        from omegaconf import open_dict
        m = self._asr
        cfg = copy.deepcopy(m.cfg.decoding)
        with open_dict(cfg):
            cfg.strategy = "greedy_batch"
            if self.low_vram:
                # Avoid retaining CUDA graph buffers alongside the diarizer.
                cfg.greedy.use_cuda_graph_decoder = False
            if phrases:
                # alpha 0.5: measured on Omi recordings, names came out right more often ("Lindsay" ->
                # "Lindsey", 3 -> 10 of 10) with no insertions of boosted words where none were said.
                cfg.greedy.boosting_tree = {"key_phrases_list": list(phrases), "context_score": 1.0, "depth_scaling": 2.0}
                cfg.greedy.boosting_tree_alpha = BOOST_ALPHA
            else:
                cfg.greedy.pop("boosting_tree", None)
                cfg.greedy.boosting_tree_alpha = 0.0
        m.change_decoding_strategy(cfg, verbose=False)
        self._boosted = phrases

    def voiceprinter(self, model_id: str):
        if model_id not in self._vp:
            import onnxruntime as ort
            try:
                ort.preload_dlls()
            except Exception:
                pass
            spec = VOICE_MODELS[model_id]
            self._vp[model_id] = ort.InferenceSession(str(MODELS / spec["file"]),
                                                      providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        return self._vp[model_id]

    def warm(self, voice_models=("wespeaker-resnet34-lm",)):
        # Avoid loading a second copy if the phone sends audio during warm-up.
        with self.lock if self.low_vram else nullcontext():
            self.speech(); self.diarizer()
            if not self.remote_stt_url:
                self.asr()
            for m in voice_models:
                self.voiceprinter(m)

    # ------------------------------------------------------------ steps

    def diarize(self, audio):
        """Turns per speaker, numbered by first turn (Diarizer.run's ordering)."""
        import torch
        out = self.diarizer()({"waveform": torch.from_numpy(audio)[None, :], "sample_rate": SR})
        ann = getattr(out, "speaker_diarization", out)
        by = {}
        for seg, _, label in ann.itertracks(yield_label=True):
            by.setdefault(label, []).append((float(seg.start), float(seg.end)))
        ordered = sorted(by.values(), key=lambda turns: turns[0][0])
        return [sorted(t) for t in ordered]

    def transcribe(self, audio, hotwords=()):
        if self.remote_stt_url:
            import io
            import httpx
            import soundfile

            wav = io.BytesIO()
            soundfile.write(wav, audio, SR, format="WAV", subtype="PCM_16")
            data = {"model": self.remote_stt_model, "response_format": "verbose_json",
                    "timestamp_granularities[]": "word"}
            if hotwords:
                data["prompt"] = ", ".join(boost_phrases(hotwords)[:MAX_HOTWORDS])
            response = httpx.post(
                self.remote_stt_url,
                files={"file": ("audio.wav", wav.getvalue(), "audio/wav")},
                data=data,
                timeout=300,
            )
            response.raise_for_status()
            result = response.json()
            words = result.get("words") or [
                word for segment in result.get("segments", []) for word in segment.get("words", [])
            ]
            self.remote_stt_timing_mode = "word"
            if not words and self.remote_stt_segment_fallback:
                words = []
                for segment in result.get("segments", []):
                    tokens = str(segment.get("text", "")).split()
                    if not tokens:
                        continue
                    try:
                        start, end = float(segment["start"]), float(segment["end"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end < start or end > len(audio) / SR:
                        continue
                    total = sum(len(token) for token in tokens)
                    used, cursor = 0, start
                    for i, token in enumerate(tokens):
                        used += len(token)
                        nxt = end if i == len(tokens) - 1 else start + (end - start) * used / total
                        words.append({"word": token, "start": cursor, "end": nxt})
                        cursor = nxt
                if words:
                    self.remote_stt_timing_mode = "segment-estimated"
                else:
                    text = result.get("text") or " ".join(
                        str(segment.get("text", "")) for segment in result.get("segments", [])
                    )
                    tokens = str(text).split()
                    if tokens and len(audio):
                        duration = len(audio) / SR
                        total = sum(len(token) for token in tokens)
                        used, cursor = 0, 0.0
                        for i, token in enumerate(tokens):
                            used += len(token)
                            nxt = duration if i == len(tokens) - 1 else duration * used / total
                            words.append({"word": token, "start": cursor, "end": nxt})
                            cursor = nxt
                        self.remote_stt_timing_mode = "clip-estimated"
            if not words:
                transcript = str(result.get("text") or "").strip() or " ".join(
                    str(segment.get("text", "")).strip() for segment in result.get("segments", [])
                ).strip()
                if not transcript:
                    return []
                raise RuntimeError("remote STT response did not include word-level timestamps")
            output = []
            duration = len(audio) / SR
            for word in words:
                text = str(word.get("word", word.get("text", ""))).strip()
                if not text:
                    continue
                try:
                    start, end = float(word["start"]), float(word["end"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError("remote STT response contains an invalid word timestamp") from exc
                if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end < start or end > duration:
                    raise RuntimeError("remote STT response contains an invalid word timestamp")
                output.append({"text": text, "start": round(start, 3), "end": round(end, 3)})
            return output

        m = self.asr()
        self._boost(boost_phrases(hotwords))
        h = m.transcribe([audio], timestamps=True, verbose=False, batch_size=1)[0]
        return [{"text": w["word"], "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                for w in (h.timestamp or {}).get("word", []) if w.get("word", "").strip()]

    def voiceprint(self, audio, model_id):
        spec = VOICE_MODELS[model_id]
        if len(audio) < spec["min_s"] * SR:
            return None
        if spec["max_s"]:
            audio = audio[: int(spec["max_s"] * SR)]
        s = self.voiceprinter(model_id)
        v = s.run(None, {spec["input"]: audio[None, :].astype(np.float32)})[0].reshape(-1)
        if not np.all(np.isfinite(v)):
            return None
        n = float(np.linalg.norm(v))
        return (v / n).astype(np.float32).tolist() if n > 0 else None

    def _look(self, audio):
        return self.speech().ask("tag", audio[:160_000])

    def tag(self, audio):
        """SoundTagger.tag: the first 10 s whole, plus 10 s windows every 5 s."""
        if len(audio) < 3_200:
            return []
        whole = self._look(audio)
        n, step = int(WINDOW_S * SR), int(HOP_S * SR)
        windows, i = [], 0
        while i == 0 or i + n <= len(audio):
            seg = audio[i:min(i + n, len(audio))]
            if len(seg) < SR:
                break
            windows.append((i / SR, self._look(seg)))
            i += step
            if i + SR > len(audio):
                break
        labels = set(whole) | {k for _, w in windows for k in w}
        out = []
        for label in labels:
            hits = [(t, w[label]) for t, w in windows if w.get(label, 0) >= WINDOW_MIN]
            w = whole.get(label, 0.0)
            if not (sum(1 for _, s in hits if s >= WINDOW_KEEP) >= 2 or w >= WHOLE_KEEP):
                continue
            best = max(hits, key=lambda h: h[1]) if hits else None
            at, score = best if best and best[1] > w else (0.0, w)
            out.append({"label": label, "score": round(score, 4), "at": at})
        return sorted([o for o in out if o["score"] >= FLOOR], key=lambda o: -o["score"])[:KEEP]

    # ------------------------------------------------------------ the whole thing

    def analyze(self, audio: np.ndarray, voice_model: str = "wespeaker-resnet34-lm", hotwords=()) -> dict:
        if voice_model not in VOICE_MODELS:
            raise ValueError(f"unknown voice model {voice_model}")
        t0 = time.time()
        with self.lock:
            speakers = self.diarize(audio)
            speech = sum(e - s for turns in speakers for s, e in turns)
            sounds = self.tag(audio)
            if speech <= SPEECH_MIN_S:
                return {"speech": round(speech, 3), "words": [], "speakers": [], "sounds": sounds,
                        "engine": "pyannote-community-1 (home) + ced-mini", "ms": int((time.time() - t0) * 1000)}
            words = self.transcribe(audio, hotwords)
            out = []
            for i, turns in enumerate(speakers):
                secs = sum(e - s for s, e in turns)
                vp = None
                if secs >= MIN_VOICEPRINT_S:
                    clip = np.concatenate([audio[int(s * SR):int(e * SR)] for s, e in turns])
                    vp = self.voiceprint(clip, voice_model)
                out.append({"index": i, "turns": [{"start": round(s, 3), "end": round(e, 3)} for s, e in turns],
                            "seconds": round(secs, 3), "voiceprint": vp, "snr_db": round(snr_db(audio, turns), 2)})
        timing = {"segment-estimated": ", segment timing estimated", "clip-estimated": ", clip timing estimated"}.get(self.remote_stt_timing_mode, "")
        asr = (f"{self.remote_stt_model} (remote{timing})" if self.remote_stt_url else
               f"parakeet-tdt-0.6b-v3 (home{', ' + str(len(hotwords)) + ' hot words' if hotwords else ''})")
        return {"speech": round(speech, 3), "words": words, "speakers": out, "sounds": sounds,
                "engine": f"{asr} + pyannote-community-1 (home) + {voice_model} + ced-mini",
                "voice_model": voice_model, "ms": int((time.time() - t0) * 1000)}
