/* PureStem Studio — Live Synced Karaoke Lyrics Engine (v5.0)
 * - Auto-searches millisecond-synced LRC lyrics via free open-source LRCLIB API (CORS enabled, V-Pop & Global)
 * - Supports manual song search, custom LRC / plain-text paste, .lrc file import, and ±0.5s sync nudge for MVs
 * - Renders smooth progressive Karaoke sweep highlight on both Mixer & Recording stages with tap-to-seek
 */
window.PureStemLyrics = (function () {
  'use strict';

  const DEMO_LRC = `[00:00.20] ♪ Nhạc dạo nhẹ nhàng — chuẩn bị hát ♪
[00:02.10] Chiều bình an nắng rơi bên thềm
[00:05.20] Nghe tiếng đàn ngân vang êm đềm
[00:08.40] Gửi theo gió khúc ca dịu dàng
[00:11.60] Một ngày mới thênh thang bình an
[00:14.60] ♪ Hết đoạn nhạc mẫu PureStem ♪`;

  function cleanQueryFromFilename(rawName) {
    if (!rawName) return '';
    let s = String(rawName)
      .replace(/\.[^.]+$/, '')
      .replace(/\[[^\]]*\]/g, ' ')
      .replace(/\([^)]*(official|mv|video|lyric|lyrics|audio|karaoke|beat|hd|4k|1080p|720p|remix|cover|tiktok|live|full|mp3|mp4|wav|flac|kbps)[^)]*\)/gi, ' ')
      .replace(/\b(official|mv|music\s*video|lyric\s*video|lyrics|audio|karaoke|beat|instrumental|320kbps|128kbps|1080p|720p|4k|y2mate|snaptik|ssstik|tiktok|douyin|rpreplay|final|screenrecording|video)\b/gi, ' ')
      .replace(/[_|]+/g, ' ')
      .replace(/\s*[-–—]\s*/g, ' ')
      .replace(/\s{2,}/g, ' ')
      .trim();

    // Ignore purely numeric / generic iPhone screen-recording names
    if (/^(img|vid|mov|rec|audio|track|download|file|clip|record)?\s*[\d\s\-]+$/i.test(s)) {
      return '';
    }
    return s;
  }

  function parseLRC(text, fallbackDuration = 180) {
    if (!text || !String(text).trim()) return { lines: [], synced: false };
    const rawLines = String(text).split(/\r?\n/);
    const timeTagRe = /\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]/g;
    const parsed = [];

    for (const line of rawLines) {
      let match;
      const times = [];
      timeTagRe.lastIndex = 0;
      while ((match = timeTagRe.exec(line)) !== null) {
        const min = parseInt(match[1], 10) || 0;
        const sec = parseInt(match[2], 10) || 0;
        let ms = 0;
        if (match[3]) {
          ms = match[3].length === 1 ? parseInt(match[3], 10) * 100
            : match[3].length === 2 ? parseInt(match[3], 10) * 10
            : parseInt(match[3], 10);
        }
        times.push(min * 60 + sec + ms / 1000);
      }
      const lyricText = line.replace(timeTagRe, '').trim();
      if (times.length > 0 && lyricText) {
        times.forEach((t) => parsed.push({ time: t, text: lyricText }));
      }
    }

    if (parsed.length > 0) {
      parsed.sort((a, b) => a.time - b.time);
      for (let i = 0; i < parsed.length; i++) {
        const nextT = i + 1 < parsed.length ? parsed[i + 1].time : Math.max(parsed[i].time + 4.5, fallbackDuration);
        parsed[i].end = Math.max(parsed[i].time + 0.6, nextT);
      }
      return { lines: parsed, synced: true };
    }

    // Plain-text fallback: distribute lines evenly across song duration so karaoke still scrolls live!
    const plain = rawLines.map((l) => l.trim()).filter(Boolean);
    if (plain.length === 0) return { lines: [], synced: false };
    const dur = Math.max(20, fallbackDuration || 180);
    const startPad = Math.min(5, dur * 0.05);
    const endPad = Math.min(4, dur * 0.04);
    const span = Math.max(10, dur - startPad - endPad);
    const step = span / plain.length;
    const estLines = plain.map((txt, idx) => ({
      time: startPad + idx * step,
      end: startPad + (idx + 1) * step,
      text: txt
    }));
    return { lines: estLines, synced: false, estimated: true };
  }

  async function searchLRCLIB(query, targetDuration = 0) {
    const q = (query || '').trim();
    if (!q) return [];
    const url = `https://lrclib.net/api/search?q=${encodeURIComponent(q)}`;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 9000);
    try {
      const res = await fetch(url, { signal: ctrl.signal });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const arr = await res.json();
      if (!Array.isArray(arr)) return [];

      // Rank synced lyrics first, then closest match to track duration
      return arr
        .filter((it) => (it.syncedLyrics && it.syncedLyrics.trim()) || (it.plainLyrics && it.plainLyrics.trim()))
        .sort((a, b) => {
          const aSync = a.syncedLyrics ? 1 : 0;
          const bSync = b.syncedLyrics ? 1 : 0;
          if (aSync !== bSync) return bSync - aSync;
          if (targetDuration > 5) {
            const aDiff = Math.abs((a.duration || 0) - targetDuration);
            const bDiff = Math.abs((b.duration || 0) - targetDuration);
            return aDiff - bDiff;
          }
          return 0;
        })
        .slice(0, 10);
    } catch (err) {
      clearTimeout(timer);
      throw err;
    }
  }

  function findActiveLineIndex(lines, sec) {
    if (!lines || lines.length === 0) return -1;
    let idx = -1;
    for (let i = 0; i < lines.length; i++) {
      if (sec >= lines[i].time - 0.12) idx = i;
      else break;
    }
    return idx;
  }

  /**
   * Build interactive lyric list DOM inside a karaoke stage container
   */
  function mountStageLines(stageEl, lines, onSeek) {
    if (!stageEl) return;
    stageEl.innerHTML = '';
    stageEl.dataset.activeIdx = '-2';

    if (!lines || lines.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'karaoke-empty';
      empty.innerHTML = 'Chưa có lời bài hát.<br/><span>Nhập tên bài hát vào ô tìm kiếm phía trên hoặc dán lời để chạy chữ Karaoke trực tiếp!</span>';
      stageEl.appendChild(empty);
      return;
    }

    const list = document.createElement('div');
    list.className = 'karaoke-lines';
    lines.forEach((line, idx) => {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'karaoke-line';
      row.dataset.idx = String(idx);
      const txtSpan = document.createElement('span');
      txtSpan.className = 'karaoke-line-text';
      txtSpan.textContent = line.text;
      const bar = document.createElement('span');
      bar.className = 'karaoke-sweep-bar';
      row.appendChild(txtSpan);
      row.appendChild(bar);
      row.addEventListener('click', () => {
        if (typeof onSeek === 'function') onSeek(line.time);
      });
      list.appendChild(row);
    });
    stageEl.appendChild(list);
  }

  /**
   * High-FPS Karaoke stage updater:
   * - Only scrolls / toggles classes when active index changes
   * - Updates smooth karaoke sweep progress width every frame
   */
  function updateStageTime(stageEl, lines, songSec, countdownEl = null) {
    if (!stageEl || !lines || lines.length === 0) {
      if (countdownEl) countdownEl.textContent = '';
      return;
    }
    const idx = findActiveLineIndex(lines, songSec);
    const prevIdx = parseInt(stageEl.dataset.activeIdx || '-2', 10);
    const rows = stageEl.querySelectorAll('.karaoke-line');

    if (idx !== prevIdx) {
      stageEl.dataset.activeIdx = String(idx);
      rows.forEach((r, i) => {
        r.classList.toggle('active', i === idx);
        r.classList.toggle('past', i < idx);
        r.classList.toggle('upcoming', i === idx + 1);
        if (i !== idx) {
          const bar = r.querySelector('.karaoke-sweep-bar');
          if (bar) bar.style.width = i < idx ? '100%' : '0%';
        }
      });

      // Center active line smoothly inside stage viewport without scrolling outer page!
      const targetRow = idx >= 0 ? rows[idx] : rows[0];
      if (targetRow) {
        const targetTop = targetRow.offsetTop - stageEl.clientHeight * 0.36 + targetRow.clientHeight * 0.5;
        stageEl.scrollTo({ top: Math.max(0, targetTop), behavior: prevIdx === -2 ? 'auto' : 'smooth' });
      }
    }

    // Update progressive karaoke sweep bar on active line
    if (idx >= 0 && rows[idx]) {
      const cur = lines[idx];
      const dur = Math.max(0.5, (cur.end || cur.time + 3.5) - cur.time);
      const frac = Math.min(1, Math.max(0, (songSec - cur.time) / dur));
      const bar = rows[idx].querySelector('.karaoke-sweep-bar');
      if (bar) bar.style.width = `${Math.round(frac * 100)}%`;
    }

    // Pre-verse countdown indicator ("Chuẩn bị vào câu: 3 • 2 • 1")
    if (countdownEl) {
      const nextLine = idx < 0 ? lines[0] : (lines[idx + 1] || null);
      if (nextLine) {
        const wait = nextLine.time - songSec;
        if (wait > 0.15 && wait <= 3.5 && (idx < 0 || songSec > (lines[idx].time + Math.min(2.5, (lines[idx].end - lines[idx].time) * 0.65)))) {
          const dots = Math.ceil(wait);
          countdownEl.textContent = `Chuẩn bị vào câu sau: ${'●'.repeat(Math.min(3, Math.max(1, dots)))}`;
        } else {
          countdownEl.textContent = '';
        }
      } else {
        countdownEl.textContent = '';
      }
    }
  }

  return {
    DEMO_LRC,
    cleanQueryFromFilename,
    parseLRC,
    searchLRCLIB,
    findActiveLineIndex,
    mountStageLines,
    updateStageTime
  };
})();
