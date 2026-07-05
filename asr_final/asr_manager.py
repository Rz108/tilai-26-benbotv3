"""Deploy bundle (src7) — STREAMING windowed cross-clip batching, 4000 CT2 model.

Fix vs the earlier version: it cached EVERY window's encoder output in GPU memory at
once, which OOMs on a big request (T4) -> exception fallback -> ran the full serial
path anyway -> slower than plain serial. This version STREAMS: encode -> detect_language
-> generate -> free, one GEN_BS sub-batch at a time, so GPU memory stays flat regardless
of request size. Same accuracy (per-clip first-window LID, identical output) but no OOM.

Pipeline: split each clip into smart 30s windows -> for each sub-batch of windows:
encode, detect language (first window of a clip sets that clip's language), generate with
the forced language, free -> reassemble per clip. int8, beam 1, timestamps ON, vad off,
condition_on_previous_text off. Single-clip path kept for /health + sequential fallback.

Model: set ASR_MODEL, or drop the CT2 model at ./model2.
"""
from io import BytesIO

import numpy as np
import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from tokenizers import Tokenizer as _HFTok
import os

SR = 16000
WIN = 18 * SR
SEARCH = 3 * SR
FRAME = int(0.1 * SR)
GEN_BS = 8                  # windows per sub-batch; streaming keeps memory ~flat
WARMUP_BS = 8              # pre-tune kernels at a realistic batch size (kills first-request lag)
MODEL_DIR = os.environ.get("ASR_MODEL", "./model2")
DEVICE = os.environ.get("ASR_DEVICE", "cuda")   # deploy=cuda; set cpu for local checks
_SPECIAL_MIN = 50257


def _smart_windows(a: np.ndarray):
    if len(a) <= WIN:
        return [a]
    out, i = [], 0
    while i < len(a):
        if i + WIN >= len(a):
            out.append(a[i:]); break
        seg = a[i + WIN - SEARCH: i + WIN]
        n = (len(seg) - FRAME) // FRAME
        if n > 0:
            energies = [float((seg[j*FRAME:(j+1)*FRAME] ** 2).mean()) for j in range(n)]
            qi = min(range(len(energies)), key=lambda k: energies[k])
            cut = i + WIN - SEARCH + qi * FRAME + FRAME // 2
        else:
            cut = i + WIN
        out.append(a[i:cut]); i = cut
    return out


class ASRManager:
    _DECODE = dict(
        language=None, language_detection_threshold=0.7, language_detection_segments=1,
        beam_size=1, best_of=1, temperature=0.0, condition_on_previous_text=False,
        task="transcribe", vad_filter=False,
    )

    def __init__(self):
        self.model = WhisperModel(MODEL_DIR, device=DEVICE, compute_type="int8", num_workers=4)
        self.ct = self.model.model
        self.fe = self.model.feature_extractor
        self.n_frames = getattr(self.fe, "nb_max_frames", 3000)
        self.tk = _HFTok.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
        # Warm up single + batched paths so the first scored request pays no autotune.
        z = np.zeros(SR, dtype=np.float32)
        for _ in self.model.transcribe(z, **self._DECODE)[0]:
            pass
        try:
            self._batch_transcribe([z] * WARMUP_BS)
        except Exception:
            pass

    def _feats(self, aud):
        f = self.fe(aud)
        if f.shape[-1] < self.n_frames:
            f = np.pad(f, ((0, 0), (0, self.n_frames - f.shape[-1])))
        else:
            f = f[:, :self.n_frames]
        return f.astype(np.float32)

    def _encode(self, mel_list):
        sv = ctranslate2.StorageView.from_array(np.stack(mel_list, axis=0))
        return self.ct.encode(sv, to_cpu=False)

    def _decode_ids(self, seq_ids):
        return self.tk.decode([i for i in seq_ids if i < _SPECIAL_MIN]).strip()

    def _batch_transcribe(self, audios):
        # Flatten windows in clip order so a clip's first window is seen first.
        flat = []                       # (clip_idx, mel)
        for ci, ws in enumerate(_smart_windows(a) for a in audios):
            for w in ws:
                flat.append((ci, self._feats(w)))

        clip_lang = {}                  # clip_idx -> '<|xx|>' (from its first window)
        pieces = [[] for _ in audios]
        for s in range(0, len(flat), GEN_BS):
            chunk = flat[s:s + GEN_BS]
            enc = self._encode([m for _, m in chunk])
            det = self.ct.detect_language(enc)          # per-window language
            prompts = []
            for j, (ci, _) in enumerate(chunk):
                if ci not in clip_lang:
                    clip_lang[ci] = det[j][0][0]
                prompts.append(["<|startoftranscript|>", clip_lang[ci], "<|transcribe|>"])
            res = self.ct.generate(enc, prompts, beam_size=1, num_hypotheses=1, max_length=448)
            for (ci, _), r in zip(chunk, res):
                pieces[ci].append(self._decode_ids(r.sequences_ids[0]))
            del enc                                      # free GPU memory before next sub-batch
        return [" ".join(p).strip() for p in pieces]

    def asr_batch(self, audio_bytes_list):
        audios = [decode_audio(BytesIO(b), sampling_rate=SR) for b in audio_bytes_list]
        try:
            return self._batch_transcribe(audios)
        except Exception:
            return [self._single(a) for a in audios]

    def _single(self, audio_input):
        segs, _ = self.model.transcribe(audio_input, **self._DECODE)
        return "".join(s.text for s in segs).strip()

    def asr(self, audio_bytes: bytes) -> str:
        return self._single(decode_audio(BytesIO(audio_bytes), sampling_rate=SR))
