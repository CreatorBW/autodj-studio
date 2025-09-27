#!/usr/bin/env python3
"""
Auto‑DJ: bar‑aware, key/BPM‑aware, LUFS‑normalized megamix builder for instrumental tracks.

Usage (examples):
  python autodj.py --inputs "stems/*.wav" --out out/mix --genre lofi --target-lufs -12
  python autodj.py --inputs "t1.wav" "t2.wav" --bpm auto --xfade-bars 8 --out mix

Outputs:
  mix.wav  (final mastered audio)
  mix.mp4  (simple waveform video, 1920x1080)
  mix.cue  (cue sheet of transitions)
  mix.json (machine-readable timeline)

Dependencies (pip):
  numpy librosa soundfile pydub moviepy pyloudnorm scipy
  (optional, better quality): pyrubberband

Notes:
- For best results, provide reasonably clean stereo WAVs.
- Time‑stretch capped to ±7%. Keys corrected ±1 semitone when needed.
- Cuts only at bar boundaries; transitions on 4/8/16‑bar phrases.
"""
import argparse
import glob
import json
import math
import os
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict

import numpy as np
import soundfile as sf
import librosa
import librosa.display
from pydub import AudioSegment
import pyloudnorm as pyln
from moviepy.editor import AudioFileClip, VideoClip

# Optional: high-quality time‑stretch / pitch‑shift
try:
    import pyrubberband as rb
    HAVE_RB = True
except Exception:
    HAVE_RB = False
    from librosa.effects import time_stretch, pitch_shift

# -------------------------- utilities --------------------------

def sec_per_beat(bpm: float) -> float:
    return 60.0 / max(bpm, 1e-6)


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20.0)


def gain_to_db(g: float) -> float:
    return 20 * math.log10(max(g, 1e-12))


# ---------------------- musical analysis -----------------------

@dataclass
class Bar:
    start: float
    end: float
    rms: float
    nov: float
    var: float


@dataclass
class TrackAnalysis:
    path: str
    sr: int
    tempo: float
    beats: np.ndarray  # seconds
    bars: List[Bar]
    key_idx: int  # 0..11 for C..B (major/minor folded later)
    majmin: int   # 0=minor, 1=major (rough)
    chroma_med: np.ndarray


KRUMHANSL_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KRUMHANSL_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])


def estimate_key(chroma: np.ndarray) -> Tuple[int, int]:
    """Return (key_idx 0..11 for C..B, majmin 0 minor / 1 major)."""
    chroma = np.maximum(chroma, 0)
    v = np.median(chroma, axis=1)
    scores_maj = [np.correlate(v, np.roll(KRUMHANSL_MAJOR, k))[0] for k in range(12)]
    scores_min = [np.correlate(v, np.roll(KRUMHANSL_MINOR, k))[0] for k in range(12)]
    kmaj = int(np.argmax(scores_maj))
    kmin = int(np.argmax(scores_min))
    if scores_maj[kmaj] >= scores_min[kmin]:
        return kmaj, 1
    return kmin, 0


def analyze_track(path: str, sr: int = 44100) -> TrackAnalysis:
    y, sr = librosa.load(path, sr=sr, mono=True)
    # beat tracking
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
    if len(beats) < 8:
        # fallback: create steady grid from onset strength
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median)[0]
        beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, units='frames')[1]
        beats = librosa.frames_to_time(beat_frames, sr=sr)

    # spectral features
    S = np.abs(librosa.stft(y=y, n_fft=2048, hop_length=512))
    rms = librosa.feature.rms(S=S).flatten()
    rms = (rms - rms.min()) / (rms.ptp() + 1e-9)
    nov = librosa.onset.onset_strength(S=librosa.power_to_db(S**2 + 1e-12), sr=sr)
    nov = (nov - nov.min()) / (nov.ptp() + 1e-9)
    frames_t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)

    # chroma/key
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    key_idx, majmin = estimate_key(chroma)

    # group into 4‑beat bars
    bars: List[Bar] = []
    if len(beats) >= 5:
        beat_frames = librosa.time_to_frames(beats, sr=sr, hop_length=512)
        for i in range(0, len(beat_frames) - 4, 4):
            a, b = beat_frames[i], beat_frames[i + 4]
            if b <= a + 1:
                continue
            seg_rms = float(np.mean(rms[a:b]))
            seg_nov = float(np.mean(nov[a:b]))
            seg_var = float(np.std(rms[a:b]))
            bars.append(Bar(start=float(beats[i]), end=float(beats[i + 4]), rms=seg_rms, nov=seg_nov, var=seg_var))
    else:
        # fallback: 2‑second bars
        dur = len(y) / sr
        t = 0.0
        while t + 2.0 < dur:
            a = np.searchsorted(frames_t, t)
            b = np.searchsorted(frames_t, t + 2.0)
            bars.append(Bar(start=t, end=t + 2.0, rms=float(np.mean(rms[a:b])), nov=float(np.mean(nov[a:b])), var=float(np.std(rms[a:b]))))
            t += 2.0

    return TrackAnalysis(path=path, sr=sr, tempo=float(tempo), beats=beats, bars=bars, key_idx=key_idx, majmin=majmin, chroma_med=np.median(chroma, axis=1))


# ----------------------- scoring & cuts ------------------------

@dataclass
class KeepSeg:
    start: float
    end: float
    score: float


def engagement(bar: Bar, w=(0.6, 0.9, 0.5, 0.4)) -> float:
    # novelty + variance + rms – repetition proxy
    repetition = 1.0 - bar.nov
    return w[0] * bar.nov + w[1] * bar.var + w[2] * bar.rms - w[3] * repetition


def select_segments(ta: TrackAnalysis, boring_q=0.15, min_keep_bars=8) -> Tuple[List[KeepSeg], np.ndarray]:
    scores = np.array([engagement(b) for b in ta.bars])
    if len(scores) == 0:
        return [], np.array([])
    thr = np.quantile(scores, boring_q)
    keep_mask = scores > thr
    segs: List[KeepSeg] = []
    i = 0
    while i < len(keep_mask):
        if keep_mask[i]:
            j = i
            while j < len(keep_mask) and keep_mask[j]:
                j += 1
            if j - i >= min_keep_bars:
                segs.append(KeepSeg(start=ta.bars[i].start, end=ta.bars[j - 1].end, score=float(np.mean(scores[i:j]))))
            i = j
        else:
            i += 1
    return segs, scores


# -------------------- planning transitions --------------------

@dataclass
class TransitionPlan:
    from_idx: int
    to_idx: int
    from_seg: Tuple[float, float]
    to_seg: Tuple[float, float]
    policy: str
    bpm_from: float
    bpm_to: float
    bpm_target: float
    key_from: Tuple[int, int]
    key_to: Tuple[int, int]
    pitch_shift_semitones: float
    xfade_bars: int


CAMELot = {
    # key_idx (C=0..B=11), majmin 1=maj 0=min to Camelot approximation
    # 1A..12A minor, 1B..12B major; we use numeric distance on wheel
}

# Map to camelot index (rough): Cmaj=8B, Amin=8A etc.
CAM_MAP = {
    (0, 1): (8, 'B'), (9, 1): (6, 'B'), (2, 1): (9, 'B'), (7, 1): (5, 'B'), (4, 1): (7, 'B'), (11, 1): (4, 'B'), (6, 1): (3, 'B'), (1, 1): (10, 'B'), (8, 1): (1, 'B'), (3, 1): (11, 'B'), (10, 1): (2, 'B'), (5, 1): (12, 'B'),
    (9, 0): (6, 'A'), (4, 0): (7, 'A'), (11, 0): (4, 'A'), (6, 0): (3, 'A'), (1, 0): (10, 'A'), (8, 0): (1, 'A'), (3, 0): (11, 'A'), (10, 0): (2, 'A'), (5, 0): (12, 'A'), (0, 0): (8, 'A'), (7, 0): (5, 'A'), (2, 0): (9, 'A')
}


def camelot_distance(k1: Tuple[int, int], k2: Tuple[int, int]) -> int:
    c1 = CAM_MAP.get(k1, (0, 'A'))
    c2 = CAM_MAP.get(k2, (0, 'A'))
    n1, l1 = c1; n2, l2 = c2
    ring = 12
    d_ring = min((n1 - n2) % ring, (n2 - n1) % ring)
    d_mode = 0 if l1 == l2 else 1
    return d_ring + d_mode


def plan_mix(analyses: List[TrackAnalysis], target_bpm: Optional[float], xfade_bars=8) -> Tuple[List[TransitionPlan], List[Tuple[int, Tuple[float, float]]]]:
    # choose target BPM as median if not provided
    tempos = [a.tempo for a in analyses if a.tempo > 0]
    bpm = float(np.median(tempos)) if (target_bpm is None and tempos) else (target_bpm or 120.0)

    # Build per-track best segment and simple linear order by camelot proximity
    items = []
    for idx, a in enumerate(analyses):
        segs, _ = select_segments(a)
        if not segs:
            continue
        best = max(segs, key=lambda s: s.score)
        items.append((idx, best))

    if len(items) < 1:
        return [], []

    # Greedy order: start with highest score, then add nearest key neighbor
    used = set()
    order: List[Tuple[int, KeepSeg]] = []
    cur_idx, cur_seg = max(items, key=lambda kv: kv[1].score)
    order.append((cur_idx, cur_seg))
    used.add(cur_idx)

    while len(used) < len(items):
        last_idx = order[-1][0]
        last_key = (analyses[last_idx].key_idx, analyses[last_idx].majmin)
        # pick candidate with min camelot distance, tie‑break by score
        cand = [kv for kv in items if kv[0] not in used]
        cand.sort(key=lambda kv: (camelot_distance(last_key, (analyses[kv[0]].key_idx, analyses[kv[0]].majmin)), -kv[1].score))
        nxt_idx, nxt_seg = cand[0]
        order.append((nxt_idx, nxt_seg))
        used.add(nxt_idx)

    # Build transitions
    plans: List[TransitionPlan] = []
    kept: List[Tuple[int, Tuple[float, float]]] = []
    for i, (idx, seg) in enumerate(order):
        kept.append((idx, (seg.start, seg.end)))
        if i == 0:
            continue
        prev_idx = order[i - 1][0]
        a_from = analyses[prev_idx]
        a_to = analyses[idx]
        key_from = (a_from.key_idx, a_from.majmin)
        key_to = (a_to.key_idx, a_to.majmin)
        cam_d = camelot_distance(key_from, key_to)
        # If far, prefer percussive cut (policy), else crossfade
        policy = "DROP_ON_1" if cam_d > 2 else "XFADE_8B"
        # pitch shift to move 1 step if distance > 1
        ps = 0.0
        if cam_d > 1:
            # move to neighbor by ±1 semitone (rough proxy)
            ps = 1.0 if ((key_to[0] - key_from[0]) % 12) in (1, 2) else -1.0
        plans.append(TransitionPlan(
            from_idx=prev_idx,
            to_idx=idx,
            from_seg=(order[i - 1][1].start, order[i - 1][1].end),
            to_seg=(seg.start, seg.end),
            policy=policy,
            bpm_from=a_from.tempo,
            bpm_to=a_to.tempo,
            bpm_target=bpm,
            key_from=key_from,
            key_to=key_to,
            pitch_shift_semitones=ps,
            xfade_bars=xfade_bars,
        ))
    return plans, kept


# ----------------------- rendering engine ----------------------

def load_audio(path: str, sr: int = 44100) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def ts_audio(y: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    r = max(min(ratio, 1.07), 1/1.07)
    if abs(1 - r) < 1e-3:
        return y
    if HAVE_RB:
        return rb.time_stretch(y, sr, r)
    return librosa.effects.time_stretch(y, r)


def ps_audio(y: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-3:
        return y
    if HAVE_RB:
        return rb.pitch_shift(y, sr, semitones)
    return librosa.effects.pitch_shift(y, sr, semitones)


def to_pydub(y: np.ndarray, sr: int) -> AudioSegment:
    y16 = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    return AudioSegment(y16.tobytes(), frame_rate=sr, sample_width=2, channels=1)


def normalize_lufs(seg: AudioSegment, target_lufs: float = -12.0) -> AudioSegment:
    samples = np.array(seg.get_array_of_samples()).astype(np.float32) / 32768.0
    meter = pyln.Meter(seg.frame_rate)
    loudness = meter.integrated_loudness(samples)
    gain_db = target_lufs - loudness
    return seg.apply_gain(gain_db)


def render_mix(analyses: List[TrackAnalysis], plans: List[TransitionPlan], kept: List[Tuple[int, Tuple[float, float]]], out_wav: str, target_lufs: float = -12.0, sr: int = 44100) -> Dict:
    # pre‑load/prepare segments at target bpm & pitch
    prep: Dict[int, AudioSegment] = {}
    for idx, (track_idx, (s, e)) in enumerate(kept):
        a = analyses[track_idx]
        y = load_audio(a.path, sr)
        # time‑stretch toward median bpm
        ratio = (a.tempo / plans[0].bpm_target) if plans else 1.0
        y = ts_audio(y, sr, ratio)
        # If there is a subsequent plan that pitch‑shifts this incoming track, apply for the segment's start
        ps = 0.0
        for p in plans:
            if p.to_idx == track_idx:
                ps = p.pitch_shift_semitones
        y = ps_audio(y, sr, ps)
        seg = to_pydub(y, sr)[int(s * 1000):int(e * 1000)]
        prep[track_idx] = seg

    # assemble with transitions
    timeline = []
    out = AudioSegment.silent(duration=0)
    order = [k[0] for k in kept]
    for i, track_idx in enumerate(order):
        seg = prep[track_idx]
        seg = normalize_lufs(seg, target_lufs)
        if i == 0:
            out = seg
            timeline.append({"track": analyses[track_idx].path, "in": 0.0, "out": len(seg) / 1000.0})
        else:
            plan = plans[i - 1]
            bpm = plan.bpm_target
            xf_ms = int(plan.xfade_bars * 4 * sec_per_beat(bpm) * 1000)
            xf_ms = min(xf_ms, len(out) - 1, len(seg) - 1) if len(out) and len(seg) else xf_ms
            if plan.policy == "DROP_ON_1":
                out = out.append(seg, crossfade=0)
            else:
                out = out.append(seg, crossfade=max(xf_ms, 0))
            timeline.append({
                "from": analyses[plan.from_idx].path,
                "to": analyses[plan.to_idx].path,
                "policy": plan.policy,
                "xfade_ms": xf_ms,
            })

    os.makedirs(os.path.dirname(out_wav) or '.', exist_ok=True)
    out.export(out_wav, format="wav")
    return {"timeline": timeline}


def write_cue(timeline_json: Dict, out_cue: str):
    with open(out_cue, 'w') as f:
        f.write("FILE \"mix.wav\" WAVE\n")
        track_no = 1
        t_acc = 0.0
        for ev in timeline_json["timeline"]:
            if "track" in ev:
                title = os.path.basename(ev["track"])[:60]
                f.write(f"  TRACK {track_no:02d} AUDIO\n")
                f.write(f"    TITLE \"{title}\"\n")
                mm, ss = divmod(int(t_acc), 60)
                f.write(f"    INDEX 01 {mm:02d}:{ss:02d}:00\n")
                track_no += 1
                t_acc = ev.get("out", t_acc)


# ------------------------ video renderer ----------------------

def render_video(wav_path: str, mp4_path: str, width=1920, height=1080, fps=30):
    audio = AudioFileClip(wav_path)
    dur = audio.duration

    def make_frame(t):
        # simple mono waveform stripe
        # generate a pseudo waveform by sampling audio
        win = 0.05
        t0 = max(0, t - win / 2)
        t1 = min(dur, t + win / 2)
        # sample 400 points
        n = 400
        ts = np.linspace(t0, t1, n)
        samples = audio.to_soundarray(ts).mean(axis=1) if hasattr(audio, 'to_soundarray') else np.zeros(n)
        # normalize
        samples = samples / (np.max(np.abs(samples)) + 1e-6)
        # draw centerline waveform
        img = np.ones((height, width, 3), dtype=np.uint8) * 10
        mid = height // 2
        x_coords = np.linspace(0, width - 1, n).astype(int)
        amp = int(height * 0.25)
        for x, s in zip(x_coords, samples):
            y = int(mid - s * amp)
            y2 = int(mid + s * amp)
            img[min(max(y, 0), height - 1):min(max(y2, 0), height - 1), x, :] = 230
        # add a thin progress bar at bottom
        prog = int((t / dur) * width)
        img[height - 8:height - 4, 0:prog, :] = 200
        return img

    clip = VideoClip(make_frame, duration=dur).set_audio(audio)
    clip.write_videofile(mp4_path, fps=fps, codec='libx264', audio_codec='aac', bitrate="6000k")


# ----------------------------- CLI ----------------------------

def main():
    ap = argparse.ArgumentParser(description="Auto‑DJ for instrumental megamix")
    ap.add_argument('--inputs', nargs='+', required=True, help='List of files or glob(s)')
    ap.add_argument('--out', required=True, help='Output prefix (e.g., out/mix)')
    ap.add_argument('--bpm', default='auto', help='Target BPM or "auto" (median)')
    ap.add_argument('--xfade-bars', type=int, default=8, help='Crossfade length in bars')
    ap.add_argument('--min-keep-bars', type=int, default=8, help='Minimum contiguous kept bars per segment')
    ap.add_argument('--target-lufs', type=float, default=-12.0, help='Target integrated LUFS')
    ap.add_argument('--sr', type=int, default=44100, help='Sample rate for processing')
    ap.add_argument('--genre', default='edm', choices=['edm', 'lofi', 'ambient'], help='Preset for scoring weights')
    args = ap.parse_args()

    # Expand globs
    files = []
    for pat in args.inputs:
        files.extend(glob.glob(pat))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise SystemExit("No input files found.")

    # Genre presets tweak boring quantile & min bars
    if args.genre == 'lofi':
        boring_q = 0.10; min_bars = max(6, args.min_keep_bars); xfb = max(4, args.xfade_bars)
    elif args.genre == 'ambient':
        boring_q = 0.05; min_bars = max(8, args.min_keep_bars); xfb = max(8, args.xfade_bars)
    else:
        boring_q = 0.15; min_bars = args.min_keep_bars; xfb = args.xfade_bars

    print("Analyzing tracks…")
    analyses = [analyze_track(p, sr=args.sr) for p in files]

    target_bpm = None if args.bpm == 'auto' else float(args.bpm)
    plans, kept = plan_mix(analyses, target_bpm=target_bpm, xfade_bars=xfb)

    if not kept:
        raise SystemExit("No usable segments detected. Try lowering --min-keep-bars or boring threshold.")

    out_prefix = args.out
    out_wav = out_prefix + '.wav'
    out_mp4 = out_prefix + '.mp4'
    out_cue = out_prefix + '.cue'
    out_json = out_prefix + '.json'

    print("Rendering audio…")
    timeline = render_mix(analyses, plans, kept, out_wav, target_lufs=args.target_lufs, sr=args.sr)

    print("Writing cue and JSON…")
    with open(out_json, 'w') as f:
        json.dump(timeline, f, indent=2)
    write_cue(timeline, out_cue)

    print("Rendering video…")
    try:
        render_video(out_wav, out_mp4)
    except Exception as e:
        print("Video render failed:", e)
        print("Audio mix is ready; install moviepy/ffmpeg for MP4.")

    print("Done:", out_wav, out_mp4, out_cue, out_json)


if __name__ == '__main__':
    main()

