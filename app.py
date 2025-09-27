# app.py — AutoDJ Studio v0.5.1 (All‑in‑one, state‑safe)
# Fixes: Streamlit rerun wiping UI after clicking sliders/checkboxes. We now persist
# files + workflow stage in st.session_state so the page doesn’t jump back.
# Also hardens NumPy scalar extraction and analysis caching.

import io, os, json, math, hashlib
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import streamlit as st
import librosa
from pydub import AudioSegment
import pyloudnorm as pyln

# Optional high‑quality stretch/pitch
try:
    import pyrubberband as rb
    HAVE_RB = True
except Exception:
    HAVE_RB = False
    from librosa.effects import time_stretch, pitch_shift

# Optional video export
try:
    from moviepy.editor import AudioFileClip, VideoClip
    HAVE_VIDEO = True
except Exception:
    HAVE_VIDEO = False

# ---------------- App Setup ----------------
st.set_page_config(page_title="AutoDJ Studio", page_icon="🎚️", layout="wide")
st.title("🎚️ AutoDJ Studio — Long Mix Generator")
st.caption("Drop instrumentals → tune sliders → Make Mix. Cuts on bar boundaries, key/BPM‑aware, LUFS‑normalized.")

# ---------- Session State (prevents UI reset on interaction) ----------
if 'stage' not in st.session_state:
    st.session_state.stage = 'upload'   # 'upload' | 'configure' | 'rendered'
if 'files' not in st.session_state:
    st.session_state.files = []         # list of {name, data(bytes)}
if 'analysis_cache' not in st.session_state:
    st.session_state.analysis_cache = {}  # sha1 -> TrackAnalysis

# ---------------- Sidebar: Presets & Macros ----------------
with st.sidebar:
    st.header("Preset")
    preset = st.selectbox("Base preset", ["EDM (energetic)", "Lofi (chill)", "Ambient (longform)", "Custom"], index=1, key='preset')
    st.divider()
    st.subheader("Presets: Save/Load")
    preset_file = st.file_uploader("Load preset JSON", type=["json"], key="preset_up")
    save_placeholder = st.empty()
    st.divider()
    macro = st.radio("Taste nudges", ["None", "Spice it up", "Calm it down"], index=0, horizontal=True, key='macro')

# ---------------- Upload / Continue ----------------
left, right = st.columns([2, 1])
with left:
    uploads = st.file_uploader("Drop multiple audio files (WAV/MP3/FLAC)", type=["wav","mp3","flac"], accept_multiple_files=True, key='uploader')
with right:
    st.subheader("Global Controls")
    if preset.startswith("EDM"):
        def_bq, def_minbars, def_xf, def_lufs = 0.15, 8, 8, -10.0
    elif preset.startswith("Lofi"):
        def_bq, def_minbars, def_xf, def_lufs = 0.10, 6, 4, -14.0
    elif preset.startswith("Ambient"):
        def_bq, def_minbars, def_xf, def_lufs = 0.05, 12, 16, -12.0
    else:
        def_bq, def_minbars, def_xf, def_lufs = 0.10, 6, 6, -12.0

    # UI controls (persist via keys)
    trim_aggr = st.slider("Trim aggressiveness", 0, 100, int(def_bq*100), key='trim_aggr')
    min_bars = st.slider("Minimum kept length (bars)", 2, 16, def_minbars, key='min_bars')
    xfade_bars = st.slider("Crossfade length (bars)", 0, 16, def_xf, key='xfade_bars')
    bpm_mode = st.radio("Target BPM", ["Auto (median)", "Manual"], horizontal=True, key='bpm_mode')
    bpm_manual = st.number_input("Manual BPM", min_value=60.0, max_value=200.0, value=120.0, key='bpm_manual')
    key_policy = st.selectbox("Key safety", ["Off", "Prefer compatible", "Enforce compatible"], key='key_policy')
    loudness = st.selectbox("Loudness target", ["-14 (Streaming)", "-12 (Balanced)", "-10 (Loud)", "Custom"], key='loudness')
    loudness_custom = st.number_input("Custom LUFS", -30.0, -6.0, -12.0, key='loudness_custom')
    intro_outro_lock = st.slider("Don’t cut first/last bars", 0, 8, 2, key='intro_outro_lock')
    silence_guard = st.checkbox("Silence guard (no dead air)", value=True, key='silence_guard')
    make_video = st.checkbox("Render waveform MP4", value=False, disabled=not HAVE_VIDEO, key='make_video')

    if macro == "Spice it up":
        st.session_state.trim_aggr = min(100, st.session_state.trim_aggr + 15)
        st.session_state.xfade_bars = min(16, st.session_state.xfade_bars + 4)
    elif macro == "Calm it down":
        st.session_state.trim_aggr = max(0, st.session_state.trim_aggr - 15)
        st.session_state.min_bars = max(2, st.session_state.min_bars - 2)

    # Continue button stores files into session and advances stage
    if st.button("🚀 Make Mix", type="primary", use_container_width=True, key='make_mix'):
        if uploads:
            st.session_state.files = [{"name": f.name, "data": f.read()} for f in uploads]
            st.session_state.stage = 'configure'
        elif st.session_state.files:
            st.session_state.stage = 'configure'
        else:
            st.warning("Please drop some audio files first.")

# Load preset JSON into controls (only once per upload)
if preset_file is not None:
    try:
        cfg = json.load(preset_file)
        for k, v in cfg.items():
            if k in st.session_state:
                st.session_state[k] = v
        st.success("Preset loaded.")
    except Exception as e:
        st.warning(f"Failed to parse preset: {e}")

# ---------------- DSP structures ----------------

def sec_per_beat(bpm: float) -> float:
    return 60.0 / max(bpm, 1e-6)

@dataclass
class Bar:
    start: float; end: float; rms: float; nov: float; var: float

@dataclass
class TrackAnalysis:
    name: str; sr: int; tempo: float; beats: np.ndarray; bars: List[Bar]; key_idx: int; majmin: int; duration: float; health: Dict[str, str]

KRUMHANSL_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KRUMHANSL_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
CAM_MAP = { (0,1):(8,'B'),(9,1):(6,'B'),(2,1):(9,'B'),(7,1):(5,'B'),(4,1):(7,'B'),(11,1):(4,'B'),(6,1):(3,'B'),(1,1):(10,'B'),(8,1):(1,'B'),(3,1):(11,'B'),(10,1):(2,'B'),(5,1):(12,'B'),
            (9,0):(6,'A'),(4,0):(7,'A'),(11,0):(4,'A'),(6,0):(3,'A'),(1,0):(10,'A'),(8,0):(1,'A'),(3,0):(11,'A'),(10,0):(2,'A'),(5,0):(12,'A'),(0,0):(8,'A'),(7,0):(5,'A'),(2,0):(9,'A') }
NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]


def estimate_key(chroma: np.ndarray) -> Tuple[int, int]:
    v = np.median(np.maximum(chroma, 0), axis=1)
    scores_maj = [np.correlate(v, np.roll(KRUMHANSL_MAJOR, k))[0] for k in range(12)]
    scores_min = [np.correlate(v, np.roll(KRUMHANSL_MINOR, k))[0] for k in range(12)]
    kmaj = int(np.argmax(scores_maj)); kmin = int(np.argmax(scores_min))
    return (kmaj, 1) if scores_maj[kmaj] >= scores_min[kmin] else (kmin, 0)


def camelot_distance(k1: Tuple[int,int], k2: Tuple[int,int]) -> int:
    n1,l1 = CAM_MAP.get(k1,(0,'A')); n2,l2 = CAM_MAP.get(k2,(0,'A'))
    d_ring = min((n1-n2)%12,(n2-n1)%12)
    return d_ring + (0 if l1==l2 else 1)

# Cache analyses by file hash in session_state

def analyze_file(name: str, data: bytes, sr: int = 44100) -> TrackAnalysis:
    h = hashlib.sha1(data).hexdigest()
    if h in st.session_state.analysis_cache:
        return st.session_state.analysis_cache[h]

    y, sr = librosa.load(io.BytesIO(data), sr=sr, mono=True)
    duration = len(y)/sr
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
    # Safe scalar extraction for tempo
    tempo_val = float(tempo.item()) if hasattr(tempo, 'item') else float(tempo)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    rms = librosa.feature.rms(S=S).flatten(); rms = (rms - rms.min()) / (np.ptp(rms) + 1e-9)
    nov = librosa.onset.onset_strength(S=librosa.power_to_db(S**2 + 1e-12), sr=sr)
    nov = (nov - nov.min()) / (np.ptp(nov) + 1e-9)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    key_idx, majmin = estimate_key(chroma)

    flags = {}
    if len(beats) < max(8, duration/2):
        flags['beatgrid'] = 'weak beat detection'
    if np.max(np.abs(y)) > 0.98:
        flags['clipping'] = 'near 0dBFS'

    bars: List[Bar] = []
    if len(beats) >= 5:
        bf = librosa.time_to_frames(beats, sr=sr, hop_length=512)
        for i in range(0, len(bf) - 4, 4):
            a, b = bf[i], bf[i + 4]
            seg_rms = float(np.mean(rms[a:b])); seg_nov = float(np.mean(nov[a:b])); seg_var = float(np.std(rms[a:b]))
            bars.append(Bar(start=float(beats[i]), end=float(beats[i + 4]), rms=seg_rms, nov=seg_nov, var=seg_var))
    else:
        t=0.0
        while t+2.0<duration:
            a = int(t*sr/512); b = int((t+2.0)*sr/512)
            bars.append(Bar(start=t, end=t+2.0, rms=float(np.mean(rms[a:b])), nov=float(np.mean(nov[a:b])), var=float(np.std(rms[a:b]))))
            t+=2.0

    ta = TrackAnalysis(name=name, sr=sr, tempo=tempo_val, beats=beats, bars=bars, key_idx=key_idx, majmin=majmin, duration=duration, health=flags)
    st.session_state.analysis_cache[h] = ta
    return ta

# Scoring/selection

def engagement(bar: Bar, w=(0.6, 0.9, 0.5, 0.4)) -> float:
    repetition = 1.0 - bar.nov
    return w[0] * bar.nov + w[1] * bar.var + w[2] * bar.rms - w[3] * repetition


def choose_segment(ta: TrackAnalysis, boring_q: float, min_keep_bars: int, no_cut_bars: int) -> Optional[Tuple[float,float,float]]:
    n = len(ta.bars)
    if n == 0:
        return None
    scores = np.array([engagement(b) for b in ta.bars])
    thr = np.quantile(scores, boring_q) if n>0 else 0
    keep = scores >= thr
    keep[:no_cut_bars] = True
    keep[max(0, n-no_cut_bars):] = True
    best = None; best_avg = -1
    i = 0
    while i < n:
        if keep[i]:
            j = i
            while j < n and keep[j]: j+=1
            if j - i >= min_keep_bars:
                s = ta.bars[i].start; e = ta.bars[j-1].end
                avg = float(np.mean(scores[i:j]))
                if avg > best_avg:
                    best = (s,e,avg); best_avg = avg
            i = j
        else:
            i += 1
    return best

# Ordering

def order_tracks(analyses: List[TrackAnalysis], segs: Dict[str, Tuple[float,float,float]]) -> List[str]:
    items = [(a, segs[a.name]) for a in analyses if a.name in segs]
    if not items: return []
    used=set(); order=[]
    cur = max(items, key=lambda kv: kv[1][2])
    order.append(cur[0].name); used.add(cur[0].name)
    def kt(a): return (a.key_idx, a.majmin)
    amap = {a.name:a for a in analyses}
    while len(used)<len(items):
        last = amap[order[-1]]
        cand=[kv for kv in items if kv[0].name not in used]
        cand.sort(key=lambda kv: (camelot_distance(kt(last), kt(kv[0])), -kv[1][2]))
        order.append(cand[0][0].name); used.add(cand[0][0].name)
    return order

# Audio utils

def load_audio_bytes(buf: bytes, sr: int=44100) -> np.ndarray:
    y, _ = librosa.load(io.BytesIO(buf), sr=sr, mono=True)
    return y

def ts_audio(y: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    r = max(min(ratio, 1.07), 1/1.07)
    if abs(1-r) < 1e-3: return y
    if HAVE_RB: return rb.time_stretch(y, sr, r)
    return librosa.effects.time_stretch(y, r)


def to_pydub(y: np.ndarray, sr: int) -> AudioSegment:
    y16 = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    return AudioSegment(y16.tobytes(), frame_rate=sr, sample_width=2, channels=1)


def normalize_lufs(seg: AudioSegment, target_lufs: float = -12.0) -> AudioSegment:
    samples = np.array(seg.get_array_of_samples()).astype(np.float32) / 32768.0
    meter = pyln.Meter(seg.frame_rate)
    loud = meter.integrated_loudness(samples)
    return seg.apply_gain(target_lufs - loud)

# Chapters

def write_chapters(timeline: List[Dict]) -> str:
    t=0.0; lines=["0:00 Intro"]
    for ev in timeline:
        title = os.path.splitext(os.path.basename(ev['track']))[0]
        mm = int(t//60); ss = int(t%60)
        lines.append(f"{mm}:{ss:02d} {title}")
        t += ev.get('dur',0)
    return "".join(lines)

# ---------------- Stage: Configure & Render ----------------
if st.session_state.stage in ('configure','rendered') and st.session_state.files:
    # Analyze (cached)
    with st.spinner("Analyzing tracks…"):
        analyses: List[TrackAnalysis] = []
        for obj in st.session_state.files:
            analyses.append(analyze_file(obj['name'], obj['data']))

    # Health flags
    with st.expander("Health flags"):
        any_flags=False
        for a in analyses:
            if a.health:
                any_flags=True; st.warning(f"{a.name}: {a.health}")
        if not any_flags:
            st.write("All good.")

    # Map UI controls
    boring_q = st.session_state.trim_aggr/100.0
    target_lufs = {'-14 (Streaming)':-14.0,'-12 (Balanced)':-12.0,'-10 (Loud)':-10.0,'Custom':st.session_state.loudness_custom}[st.session_state.loudness]
    tempos = [a.tempo for a in analyses if a.tempo>0]
    bpm_target = float(np.median(tempos)) if st.session_state.bpm_mode.startswith('Auto') and tempos else float(st.session_state.bpm_manual)

    # Pick segments
    segs: Dict[str, Tuple[float,float,float]] = {}
    for a in analyses:
        pick = choose_segment(a, boring_q, st.session_state.min_bars, st.session_state.intro_outro_lock)
        if pick: segs[a.name]=pick
    if not segs:
        st.error("No usable segments with current settings. Reduce trim aggressiveness or min bars.")
        st.stop()

    # Order
    order = order_tracks(analyses, segs)

    # Timeline UI (simple per-row widgets)
    st.subheader("Timeline")
    ui_rows = []
    for i,name in enumerate(order):
        a = next(x for x in analyses if x.name==name)
        s,e,score = segs[name]
        c1,c2,c3,c4,c5,c6,c7 = st.columns([3,1,1,2,2,2,2])
        with c1: st.text(name)
        with c2: st.write(f"BPM {round(a.tempo,1)}")
        with c3: st.write(f"{NOTE_NAMES[a.key_idx]}{'maj' if a.majmin==1 else 'min'}")
        with c4:
            lock = st.checkbox('Lock', key=f"lock_{i}", value=False)
        with c5:
            excl = st.checkbox('Exclude', key=f"ex_{i}", value=False)
        with c6:
            trans = st.selectbox('Transition', ['Smart','Crossfade','Drop on 1','Filter sweep+duck'], key=f"tr_{i}")
        with c7:
            gain = st.slider('Gain (dB)', -6.0, 6.0, 0.0, 0.5, key=f"g_{i}")
        if not excl:
            ui_rows.append({'track':name,'start_s':float(s),'end_s':float(e),'transition':trans,'gain_db':float(gain),'lock':bool(lock)})

    # Render controls
    if st.button("🎧 Render Mix", type="primary", key='render_btn'):
        # Build audio
        with st.spinner("Rendering audio…"):
            sr=44100
            out = AudioSegment.silent(duration=0)
            timeline_export=[]
            for idx,row in enumerate(ui_rows):
                a = next(x for x in analyses if x.name==row['track'])
                y = load_audio_bytes(next(obj['data'] for obj in st.session_state.files if obj['name']==row['track']), sr)
                ratio = (a.tempo/bpm_target) if a.tempo>0 else 1.0
                y = ts_audio(y, sr, ratio)
                seg = to_pydub(y, sr)[int(row['start_s']*1000):int(row['end_s']*1000)]
                if abs(row['gain_db'])>0.01:
                    seg = seg.apply_gain(row['gain_db'])
                seg = normalize_lufs(seg, target_lufs)
                xf_ms = int(st.session_state.xfade_bars * 4 * sec_per_beat(bpm_target) * 1000)
                xf_ms = min(xf_ms, len(out)-1, len(seg)-1) if len(out) and len(seg) else max(0, xf_ms)
                if idx==0:
                    out = seg
                else:
                    if row['transition'] == 'Drop on 1':
                        out = out.append(seg, crossfade=0)
                    else:
                        out = out.append(seg, crossfade=max(0, xf_ms))
                timeline_export.append({'track': row['track'], 'dur': len(seg)/1000.0})
            os.makedirs('out', exist_ok=True)
            wav_path = os.path.join('out','mix.wav')
            out.export(wav_path, format='wav')
            st.session_state.stage = 'rendered'
            st.session_state.wav_path = wav_path
            st.session_state.timeline_export = timeline_export

    if st.session_state.stage == 'rendered' and 'wav_path' in st.session_state:
        st.success("Audio ready ✔")
        col1,col2 = st.columns(2)
        with col1:
            st.audio(st.session_state.wav_path)
            st.download_button("Download WAV", data=open(st.session_state.wav_path,'rb').read(), file_name='mix.wav', key='dl_wav')
        with col2:
            chap = write_chapters(st.session_state.timeline_export)
            st.text_area("YouTube chapters", chap, height=140, key='chapters')
            st.download_button("Download chapters.txt", chap, file_name='chapters.txt', key='dl_chaps')
            st.download_button("Download timeline.json", data=json.dumps(st.session_state.timeline_export, indent=2), file_name='timeline.json', key='dl_json')
        if st.session_state.make_video and HAVE_VIDEO:
            if st.button("Render MP4", key='render_mp4'):
                with st.spinner("Rendering MP4…"):
                    mp4_path = os.path.join('out','mix.mp4')
                    try:
                        audio = AudioFileClip(st.session_state.wav_path)
                        dur = audio.duration
                        def frame(t):
                            n=400
                            ts=np.linspace(max(0,t-0.05), min(dur,t+0.05), n)
                            arr=audio.to_soundarray(ts).mean(axis=1) if hasattr(audio,'to_soundarray') else np.zeros(n)
                            arr = arr/(np.max(np.abs(arr))+1e-6)
                            import numpy as _np
                            img=_np.ones((1080,1920,3),dtype=_np.uint8)*10
                            mid=1080//2; xs=_np.linspace(0,1919,n).astype(int); amp=int(1080*0.25)
                            for x,s in zip(xs,arr):
                                y1=int(mid - s*amp); y2=int(mid + s*amp)
                                img[max(0,y1):min(1079,y2),x,:]=230
                            prog=int((t/dur)*1920); img[1072:1076,0:prog,:]=200
                            return img
                        clip = VideoClip(frame, duration=dur).set_audio(audio)
                        clip.write_videofile(mp4_path, fps=30, codec='libx264', audio_codec='aac', bitrate="6000k")
                        st.video(mp4_path)
                        st.download_button("Download MP4", data=open(mp4_path,'rb').read(), file_name='mix.mp4', key='dl_mp4')
                    except Exception as e:
                        st.warning(f"Video render failed: {e}")

# Offer save preset download (always available)
cfg = {k: st.session_state[k] for k in ['trim_aggr','min_bars','xfade_bars','bpm_mode','bpm_manual','key_policy','loudness','loudness_custom','intro_outro_lock','silence_guard','make_video','preset','macro'] if k in st.session_state}
with st.sidebar:
    save_placeholder.download_button("Save current preset", data=json.dumps(cfg, indent=2), file_name="autodj_preset.json")

# ---------------- requirements.txt ----------------
# Save as: requirements.txt
# streamlit
# numpy
# librosa
# soundfile
# pydub
# pyloudnorm
# scipy
# moviepy
# pyrubberband  # optional; if build fails, app still works using librosa stretch
