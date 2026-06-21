import streamlit as st
import librosa
import librosa.display
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pickle
import os
import time
import tempfile
from scipy.ndimage import maximum_filter
from collections import Counter
import pandas as pd

# ─── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title='EE200: Audio Fingerprinting',
    page_icon='🎵',
    layout='wide'
)

# ─── Dark theme CSS ───────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

  html, body, [data-testid="stApp"] {
    background-color: #0d0d0d;
    color: #e0e0e0;
    font-family: 'Inter', sans-serif;
  }

  /* Tabs */
  [data-testid="stTabs"] button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #666;
    border-bottom: 2px solid transparent;
    padding: 0.5rem 1.2rem;
  }
  [data-testid="stTabs"] button[aria-selected="true"] {
    color: #00ffcc;
    border-bottom: 2px solid #00ffcc;
    background: transparent;
  }
  [data-testid="stTabs"] [data-testid="stTabsTabList"] {
    border-bottom: 1px solid #222;
  }

  /* Header */
  .app-header {
    padding: 2rem 0 1.5rem 0;
    border-bottom: 1px solid #1e1e1e;
    margin-bottom: 2rem;
  }
  .app-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    color: #00ffcc;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin: 0;
  }
  .app-subtitle {
    font-size: 0.82rem;
    color: #555;
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.08em;
  }

  /* Metric circles */
  .metrics-row {
    display: flex;
    gap: 1rem;
    align-items: center;
    margin: 1.5rem 0;
    flex-wrap: wrap;
  }
  .metric-circle {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 90px;
    height: 90px;
    border-radius: 50%;
    border: 2px solid #1e1e1e;
    background: #111;
  }
  .metric-circle .val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 700;
    color: #00ffcc;
    line-height: 1;
  }
  .metric-circle .lbl {
    font-size: 0.6rem;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
    text-align: center;
    line-height: 1.2;
  }
  .metric-total {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    margin-left: 1rem;
    padding-left: 1rem;
    border-left: 1px solid #222;
  }
  .metric-total .val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff;
  }
  .metric-total .lbl {
    font-size: 0.65rem;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 0.1em;
  }

  /* Match result */
  .match-block {
    margin: 1.5rem 0;
    padding: 1.5rem 2rem;
    border: 1px solid #00ffcc22;
    border-left: 3px solid #00ffcc;
    background: #0a1a15;
  }
  .match-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #00ffcc;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
  }
  .match-title {
    font-size: 2rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0;
    line-height: 1.1;
  }
  .match-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #555;
    margin-top: 0.6rem;
  }

  /* Section headers */
  .section-head {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #444;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin: 2rem 0 0.8rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #1a1a1a;
  }

  /* Song grid */
  .song-chip {
    display: inline-block;
    background: #111;
    border: 1px solid #1e1e1e;
    border-radius: 3px;
    padding: 0.35rem 0.7rem;
    font-size: 0.75rem;
    color: #888;
    margin: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
  }

  /* No match */
  .no-match {
    padding: 1.5rem;
    border: 1px solid #ff334433;
    border-left: 3px solid #ff3344;
    background: #1a0a0a;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: #ff3344;
  }

  /* Uploader */
  [data-testid="stFileUploader"] {
    background: #111;
    border: 1px dashed #222;
    border-radius: 4px;
    padding: 1rem;
  }

  /* Buttons */
  [data-testid="stButton"] button {
    background: #00ffcc11;
    border: 1px solid #00ffcc44;
    color: #00ffcc;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    border-radius: 2px;
  }
  [data-testid="stButton"] button:hover {
    background: #00ffcc22;
    border-color: #00ffcc;
  }

  /* Dataframe */
  [data-testid="stDataFrame"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
  }

  /* Progress bar */
  [data-testid="stProgress"] > div > div {
    background: #00ffcc !important;
  }

  div[data-testid="stMarkdownContainer"] p { color: #aaa; }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <p class="app-title">🎵 EE200 · Audio Fingerprinting</p>
  <p class="app-subtitle">Signals, Systems and Networks · Course Project · Q3B</p>
</div>
""", unsafe_allow_html=True)

# ─── Load database ────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingerprint_db.pkl')

@st.cache_resource
def load_db():
    with open(DB_PATH, 'rb') as f:
        return pickle.load(f)

db = load_db()

# ─── Core pipeline ────────────────────────────────────────────
def get_constellation(y, sr, n_fft=2048, hop=512, n_peaks=3000):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    neighborhood = maximum_filter(S_db, size=20)
    peaks = (S_db == neighborhood) & (S_db > -60)
    freq_idx, time_idx = np.where(peaks)
    amplitudes = S_db[freq_idx, time_idx]
    top = np.argsort(amplitudes)[-n_peaks:]
    freq_idx = freq_idx[top]
    time_idx = time_idx[top]
    times = librosa.frames_to_time(time_idx, sr=sr, hop_length=hop)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)[freq_idx]
    return times, freqs, S_db

def get_hashes(times, freqs, fan_out=15):
    hashes = []
    peaks = sorted(zip(times, freqs), key=lambda x: x[0])
    for i, (t1, f1) in enumerate(peaks):
        for j in range(i + 1, min(i + 1 + fan_out, len(peaks))):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt <= 0 or dt > 10:
                continue
            h = (int(f1 // 10), int(f2 // 10), int(dt * 10))
            hashes.append((h, t1))
    return hashes

def identify_song(audio_path, db):
    t0 = time.time()

    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    t_spec = time.time()

    times, freqs, S_db = get_constellation(y, sr)
    t_const = time.time()

    hashes = get_hashes(times, freqs)
    t_hash = time.time()

    offset_votes = {}
    for h, t_query in hashes:
        if h in db:
            for song, t_db in db[h]:
                offset = round(t_db - t_query, 1)
                if song not in offset_votes:
                    offset_votes[song] = Counter()
                offset_votes[song][offset] += 1
    t_db_search = time.time()

    scores = {song: max(c.values()) for song, c in offset_votes.items()}
    t_score = time.time()

    timings = {
        'spectrogram': t_spec - t0,
        'constellation': t_const - t_spec,
        'hashes': t_hash - t_const,
        'db_search': t_db_search - t_hash,
        'scoring': t_score - t_db_search,
        'total': t_score - t0,
    }

    if not scores:
        return None, {}, times, freqs, S_db, y, sr, offset_votes, timings

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best = ranked[0][0]
    return best, scores, times, freqs, S_db, y, sr, offset_votes, timings

# ─── Plot helpers ─────────────────────────────────────────────
BG = '#0d0d0d'
PANEL = '#111111'
CYAN = '#00ffcc'
DIM = '#333333'

def dark_fig(w, h, nrows=1, ncols=1):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h))
    fig.patch.set_facecolor(BG)
    axlist = [axes] if (nrows == 1 and ncols == 1) else list(np.array(axes).flat)
    for ax in axlist:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors='#666', labelsize=8)
        ax.xaxis.label.set_color('#666')
        ax.yaxis.label.set_color('#666')
        ax.title.set_color('#aaa')
        for spine in ax.spines.values():
            spine.set_edgecolor(DIM)
    return fig, axes

def fmt_ms(s):
    return f'{s*1000:.0f}ms'

# ─── Tabs ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(['LIBRARY', 'IDENTIFY', 'BATCH'])

# ══════════════════════════════════════════════════════════════
# Tab 1 · Library
# ══════════════════════════════════════════════════════════════
with tab1:
    song_names = sorted(set(song for entries in db.values() for song, _ in entries))

    st.markdown(f"""
    <p class="section-head">Indexed songs</p>
    <p style="font-family:'JetBrains Mono',monospace;font-size:0.8rem;color:#555;margin-bottom:1.2rem;">
      {len(db):,} unique hashes &nbsp;·&nbsp; {len(song_names)} songs
    </p>
    """, unsafe_allow_html=True)

    chips_html = ''.join(f'<span class="song-chip">🎵 {s}</span>' for s in song_names)
    st.markdown(chips_html, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# Tab 2 · Identify
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-head">Upload a query clip</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        'Drop any audio clip here',
        type=['mp3', 'wav', 'ogg', 'flac', 'm4a'],
        label_visibility='collapsed'
    )

    if uploaded:
        audio_bytes = uploaded.read()
        st.audio(audio_bytes)

        ext = os.path.splitext(uploaded.name)[-1] or '.mp3'
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        with st.spinner(''):
            best, scores, times, freqs, S_db, y, sr, offset_votes, timings = identify_song(tmp_path, db)
        os.unlink(tmp_path)

        # ── Metrics row ───────────────────────────────────────
        st.markdown('<p class="section-head">Processing times</p>', unsafe_allow_html=True)
        labels = [
            ('spectrogram', 'Spectro-\ngram'),
            ('constellation', 'Constel-\nlation'),
            ('hashes', 'Hashes'),
            ('db_search', 'DB\nSearch'),
            ('scoring', 'Scoring'),
        ]
        circles_html = '<div class="metrics-row">'
        for key, lbl in labels:
            circles_html += f'''
            <div class="metric-circle">
              <span class="val">{fmt_ms(timings[key])}</span>
              <span class="lbl">{lbl}</span>
            </div>'''
        circles_html += f'''
          <div class="metric-total">
            <span class="val">{timings["total"]:.2f}s</span>
            <span class="lbl">Total</span>
          </div>
        </div>'''
        st.markdown(circles_html, unsafe_allow_html=True)

        # ── Match result ──────────────────────────────────────
        if best is None:
            st.markdown('<div class="no-match">NO MATCH FOUND — try a longer or cleaner clip.</div>',
                        unsafe_allow_html=True)
        else:
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_score = ranked[0][1]
            runner_up = ranked[1][1] if len(ranked) > 1 else 0

            st.markdown(f"""
            <div class="match-block">
              <p class="match-label">Match found</p>
              <p class="match-title">{best}</p>
              <p class="match-sub">cluster score {top_score} &nbsp;·&nbsp; {top_score // max(runner_up, 1)}× runner-up ({runner_up})</p>
            </div>
            """, unsafe_allow_html=True)

            # ── Candidate scores bar chart ────────────────────
            st.markdown('<p class="section-head">Candidate scores</p>', unsafe_allow_html=True)
            top10 = ranked[:10]
            songs_plot = [s for s, _ in top10][::-1]
            vals_plot = [v for _, v in top10][::-1]
            colors = [CYAN if s == best else DIM for s in songs_plot]

            fig, ax = dark_fig(10, max(2.5, len(songs_plot) * 0.38))
            bars = ax.barh(songs_plot, vals_plot, color=colors, height=0.55)
            ax.bar_label(bars, fmt='%d', color='#666', padding=5, fontsize=8,
                         fontfamily='monospace')
            ax.set_xlabel('Hash matches at best offset', color='#555', fontsize=8)
            ax.set_xlim(0, max(vals_plot) * 1.18)
            ax.tick_params(axis='y', labelsize=8, colors='#888')
            ax.tick_params(axis='x', labelsize=7, colors='#444')
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # ── Step 1: Spectrogram + Constellation ──────────
            st.markdown('<p class="section-head">Step 1 · Feature extraction</p>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<p style="font-size:0.82rem;color:#555;margin-bottom:1rem;">'
                f'STFT spectrogram (left) → {len(times)} strongest peaks kept as constellation (right)</p>',
                unsafe_allow_html=True
            )

            fig, (ax_s, ax_c) = dark_fig(13, 4, 1, 2)
            librosa.display.specshow(
                S_db, sr=sr, hop_length=512,
                x_axis='time', y_axis='hz',
                ax=ax_s, cmap='magma'
            )
            ax_s.set_title('Spectrogram', fontsize=9)
            ax_s.set_ylim(0, 5000)
            ax_s.tick_params(colors='#666', labelsize=7)

            ax_c.scatter(times, freqs, s=2.5, c=CYAN, alpha=0.6)
            ax_c.set_title(f'Constellation · {len(times)} peaks', fontsize=9)
            ax_c.set_xlabel('Time (s)', fontsize=8)
            ax_c.set_ylabel('Frequency (Hz)', fontsize=8)
            ax_c.set_ylim(0, 5000)

            fig.tight_layout(pad=1.5)
            st.pyplot(fig)
            plt.close(fig)

            # ── Step 2: DB hash scatter with offset highlight ─
            st.markdown('<p class="section-head">Step 2 · Database search — where in the song?</p>',
                        unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:0.82rem;color:#555;margin-bottom:1rem;">'
                'Every hash in the winning song plotted by (query time, database time). '
                'A true match clusters all points onto a single diagonal line — that\'s the offset.</p>',
                unsafe_allow_html=True
            )

            # Reconstruct scatter data for winning song
            best_counter = offset_votes.get(best, Counter())
            best_offset = best_counter.most_common(1)[0][0] if best_counter else 0

            scatter_q, scatter_db = [], []
            for h, t_query in get_hashes(times, freqs):
                if h in db:
                    for song, t_db in db[h]:
                        if song == best:
                            scatter_q.append(t_query)
                            scatter_db.append(t_db)

            scatter_q = np.array(scatter_q)
            scatter_db = np.array(scatter_db)

            fig2, ax2 = dark_fig(12, 4.5)

            if len(scatter_q) > 0:
                # All points dim
                ax2.scatter(scatter_db, scatter_q, s=1.5, c=DIM, alpha=0.4)

                # Highlight the matched offset band
                tol = 0.5
                mask = np.abs((scatter_db - scatter_q) - best_offset) < tol
                if mask.sum() > 0:
                    ax2.scatter(scatter_db[mask], scatter_q[mask],
                                s=4, c=CYAN, alpha=0.9, label=f'offset ≈ {best_offset:.1f}s')
                    ax2.legend(fontsize=8, facecolor='#111', edgecolor='#333',
                               labelcolor='#aaa', markerscale=3)

            ax2.set_xlabel('Song time (s)', fontsize=8)
            ax2.set_ylabel('Query time (s)', fontsize=8)
            ax2.set_title(f'Hash matches — {best}', fontsize=9, color='#aaa')
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

# ══════════════════════════════════════════════════════════════
# Tab 3 · Batch
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-head">Batch identification</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.82rem;color:#555;margin-bottom:1.2rem;">'
        'Upload multiple clips. The app identifies each one and produces '
        '<code style="color:#00ffcc;background:#111;padding:1px 5px;">results.csv</code> '
        'with columns <code style="color:#00ffcc;background:#111;padding:1px 5px;">filename, prediction</code>.</p>',
        unsafe_allow_html=True
    )

    batch_files = st.file_uploader(
        'Upload clips',
        type=['mp3', 'wav', 'ogg', 'flac', 'm4a'],
        accept_multiple_files=True,
        key='batch_uploader',
        label_visibility='collapsed'
    )

    if batch_files and st.button('Run batch'):
        results = []
        prog = st.progress(0)
        status = st.empty()

        for i, f in enumerate(batch_files):
            status.markdown(
                f'<p style="font-family:monospace;font-size:0.8rem;color:#555;">'
                f'Processing {f.name} ({i+1}/{len(batch_files)})</p>',
                unsafe_allow_html=True
            )
            ext = os.path.splitext(f.name)[-1] or '.mp3'
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name

            best, scores, _, _, _, _, _, _, _ = identify_song(tmp_path, db)
            os.unlink(tmp_path)

            # prediction = song name without extension (already stored that way in DB)
            results.append({
                'filename': f.name,
                'prediction': best if best else 'none'
            })
            prog.progress((i + 1) / len(batch_files))

        status.empty()

        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False)
        st.download_button(
            'Download results.csv',
            csv,
            'results.csv',
            'text/csv'
        )
