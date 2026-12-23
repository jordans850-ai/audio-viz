'use strict';

const $ = id => document.getElementById(id);
const MODE_LABELS = {
  'music-video': ['Music video', 'Letterboxed, cut like a film'],
  rave: ['Rave visuals', 'Lasers, tunnels, LED walls'],
  race: ['Night race', 'Nonstop driving, nitro on the drop'],
  loop: ['Seamless loop', 'From a BPM, no track needed'],
};
const SHAPES = { '16:9': 'Wide 16:9', '9:16': 'Vertical 9:16', '1:1': 'Square 1:1', '4:5': 'Portrait 4:5', '21:9': 'Ultrawide 21:9' };
const FINISHED = ['done', 'error', 'cancelled'];
const pretty = s => s.replace(/[_-]/g, ' ').replace(/^./, c => c.toUpperCase());

let options = null, job = null, timer = null, drawn = 0;

function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
}
const checked = name => document.querySelector(`input[name="${name}"]:checked`)?.value;

async function api(path, init) {
  const res = await fetch('/api' + path, init);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    const err = new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map(x => x.msg).join('. ') : `The server returned an error (${res.status}).`);
    err.status = res.status;
    throw err;
  }
  return body;
}

/* ── build controls ── */
async function init() {
  options = await api('/options');
  for (const id of Object.keys(options.modes)) {
    const [name, desc] = MODE_LABELS[id] || [pretty(id), ''];
    $('modes').append(el('label', {},
      el('input', { type: 'radio', name: 'mode', value: id, checked: id === 'music-video' }),
      el('span', {}, el('b', { textContent: name }), desc)));
  }
  for (const t of options.themes) {
    $('worlds').append(el('label', {},
      el('input', { type: 'radio', name: 'world', value: t.id, checked: t.id === 'neon-cyberpunk' }),
      el('img', { src: `/static/themes/${t.id}.webp`, alt: '', loading: 'lazy' }),
      el('span', { textContent: t.label })));
  }
  const fill = (id, list, label = x => x) => list.forEach(v => $(id).append(el('option', { value: v, textContent: label(v) })));
  fill('aspect', options.aspects, v => SHAPES[v] || v);
  fill('resolution', options.resolutions);
  fill('fps', options.fps, v => `${v} fps`);
  fill('look', Object.keys(options.looks), v => options.looks[v]);
  fill('scene', options.scenes, pretty);
  $('resolution').value = '1080p';

  $('form').addEventListener('input', sync);
  $('form').addEventListener('submit', e => { e.preventDefault(); submit(); });
  document.querySelectorAll('input[name="world"]').forEach(r => r.addEventListener('change', () => { $('theme').value = ''; sync(); }));
  document.querySelectorAll('input[name="mode"]').forEach(r => r.addEventListener('change', onMode));
  setupDrop('audioDrop', 'audio', 'Choose an audio file or drop it here');
  setupDrop('stillsDrop', 'stills', 'Add your own images to cut in (cover art, photos)');
  $('cancel').addEventListener('click', cancel);
  $('again').addEventListener('click', () => { $('seed').value = Number($('seed').value || 1) + 1; submit(); });
  sync();

  const last = localStorage.getItem('viz_job');
  if (last) {
    try { job = await api('/status/' + last); show(); if (!FINISHED.includes(job.status)) poll(); }
    catch { localStorage.removeItem('viz_job'); job = null; }
  }
}

function onMode() {
  // Suggest a world that suits the mode, unless the user described their own
  const pick = { race: 'night-race', rave: 'rave-laser' }[checked('mode')];
  if (pick && !$('theme').value) document.querySelector(`input[name="world"][value="${pick}"]`).checked = true;
  $('fps').value = checked('mode') === 'music-video' ? '24' : '30';
  sync();
}

function setupDrop(boxId, inputId, empty) {
  const box = $(boxId), input = $(inputId), text = box.querySelector('span');
  ['dragenter', 'dragover'].forEach(e => box.addEventListener(e, () => box.classList.add('over')));
  ['dragleave', 'drop'].forEach(e => box.addEventListener(e, () => box.classList.remove('over')));
  input.addEventListener('change', () => {
    const names = [...input.files].map(f => f.name);
    text.textContent = names.length > 2 ? `${names.length} files` : names.join(', ') || empty;
    box.classList.toggle('has', names.length > 0);
  });
}

function sync() {
  const mode = checked('mode'), loop = mode === 'loop', src = checked('source');
  $('sourceBox').hidden = $('titleBox').hidden = $('clipField').hidden = loop;
  $('loopBox').hidden = !loop;
  document.querySelectorAll('[data-source]').forEach(n => { n.hidden = n.dataset.source !== src; });
  $('rangeRow').hidden = loop || $('clip').value !== 'range';
  $('strobeNote').hidden = $('strobe').value !== 'safe';
  $('strobeWarn').hidden = $('strobe').value !== 'full';
  $('intensityOut').textContent = Math.round($('intensity').value * 100) + '%';
  const bpm = Number($('bpm').value);
  $('loopNote').textContent = bpm > 0 ? `${(240 / bpm * Number($('bars').value)).toFixed(1)} seconds. The end dissolves into the start, so it repeats without a jump.` : '';
  if (!job) {
    const t = options.themes.find(x => x.id === checked('world'));
    const own = $('theme').value.trim();
    $('still').src = `/static/themes/${t.id}.webp`;
    $('worldName').textContent = own || t.label;
    $('worldDesc').textContent = own ? 'The world and colours are picked from your description when you render.' : t.desc;
  }
}

/* ── submit ── */
function fail(msg) { $('formError').textContent = msg; $('formError').hidden = !msg; }

async function submit() {
  fail('');
  const mode = checked('mode'), src = checked('source'), data = new FormData();
  if (mode !== 'loop') {
    if (src === 'link') {
      const url = $('url').value.trim();
      if (!url) { fail('Paste a link to your track, upload a file, or pick the demo track.'); $('url').focus(); return; }
      data.append('url', url);
    } else if (src === 'file') {
      if (!$('audio').files[0]) return fail('Choose an audio file first.');
      data.append('audio', $('audio').files[0]);
    } else data.append('demo', 'true');
    const clip = $('clip').value;
    data.append('clip', clip === 'full' || clip === 'range' ? clip : 'highlight');
    if (clip === 'range') { data.append('start', $('start').value || 0); data.append('length', $('length').value || 0); }
    else if (clip !== 'full') data.append('length', clip);
    data.append('title', $('title').value);
    data.append('artist', $('artist').value);
  } else { data.append('bpm', $('bpm').value || 0); data.append('bars', $('bars').value); }
  for (const f of $('stills').files) data.append('stills', f);
  data.append('mode', mode);
  data.append('theme', $('theme').value.trim() || checked('world'));
  for (const id of ['aspect', 'resolution', 'fps', 'quality', 'look', 'scene', 'strobe', 'letterbox', 'intensity']) data.append(id, $(id).value);
  data.append('seed', $('seed').value || 1);

  $('submit').disabled = true;
  try {
    clearTimeout(timer);
    job = await api('/process', { method: 'POST', body: data });
    localStorage.setItem('viz_job', job.id);
    drawn = 0;
    for (const id of ['shots', 'prompts', 'sections']) $(id).replaceChildren();
    show();
    poll();
    if (matchMedia('(max-width: 1000px)').matches) $('monitor').scrollIntoView({ behavior: 'smooth' });
  } catch (e) { fail(e.message); $('submit').disabled = false; }
}

async function cancel() {
  $('cancel').disabled = true;
  try { job = await api('/cancel/' + job.id, { method: 'POST' }); show(); } catch (e) { fail(e.message); }
}

/* ── progress ── */
let misses = 0;
function poll() {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    try { job = await api('/status/' + job.id); misses = 0; show(); }
    catch (e) {
      if (e.status || ++misses > 20) { $('message').textContent = e.status ? e.message : 'Lost contact with the server. Reload to try again.'; $('submit').disabled = false; return; }
      $('message').textContent = 'Reconnecting';
    }
    if (!FINISHED.includes(job.status)) poll();
  }, 1000);
}

const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const eta = s => s == null ? '' : s < 90 ? `about ${Math.max(1, Math.round(s))} s left` : `about ${Math.round(s / 60)} min left`;

function show() {
  const over = FINISHED.includes(job.status), done = job.status === 'done';
  $('status').hidden = false;
  $('caption').hidden = true;
  $('status').classList.toggle('failed', job.status === 'error');
  const r = job.result;
  $('message').textContent = done ? `${job.title || 'Your video'} is ready` : job.message;
  $('eta').textContent = done ? `${r.width}×${r.height}, ${clock(r.duration)}, ${(r.size / 1e6).toFixed(1)} MB` : over ? '' : eta(job.eta) || `${Math.round(job.progress)}%`;
  $('bar').hidden = over;
  $('bar').firstElementChild.style.width = job.progress + '%';
  $('bar').setAttribute('aria-valuenow', Math.round(job.progress));
  $('cancel').hidden = over;
  $('cancel').disabled = false;
  $('again').hidden = !over;
  $('again').textContent = done ? 'Render a different edit' : 'Try again';
  $('download').hidden = !done;
  $('submit').disabled = !over;

  // Board: song sections, then one frame per shot
  $('board').hidden = !job.storyboard.length;
  const dur = job.duration || 1;
  if (!$('sections').childElementCount || drawn === 0) {
    $('sections').replaceChildren(...job.sections.map(s => {
      const n = el('span', { className: s.kind === 'drop' ? 'drop-s' : s.kind, textContent: pretty(s.kind), title: `${pretty(s.kind)}, ${clock(s.start)} to ${clock(s.end)}` });
      n.style.flex = `${Math.max(s.end - s.start, .01)} 1 0`;
      return n;
    }), el('i', { hidden: true }));
  }
  $('sections').hidden = !job.sections.length;
  for (; drawn < job.storyboard.length; drawn++) {
    const s = job.storyboard[drawn];
    $('shots').append(el('li', {}, el('img', { src: `/api/storyboard/${job.id}/${drawn}`, alt: '' }),
      el('b', { textContent: pretty(s.scene) }), ` ${clock(s.start)}`));
  }
  const at = job.frames && job.frame ? job.frame / job.frames * dur : 0;
  if (!over) playhead(at);

  $('promptsBox').hidden = !job.prompts.length;
  if (job.prompts.length && !$('prompts').childElementCount) {
    $('prompts').append(...job.prompts.map(p => el('li', { textContent: `${clock(p.time)}  ${p.prompt}` })));
  }

  // Monitor
  const v = $('video');
  v.hidden = !done;
  $('still').hidden = done;
  $('tag').hidden = over || job.status !== 'rendering';
  $('tag').textContent = job.frame ? `Frame ${job.frame} of ${job.frames}` : '';
  if (done && v.dataset.id !== job.id) {
    v.dataset.id = job.id;
    v.poster = job.storyboard.length ? `/api/storyboard/${job.id}/${Math.min(1, job.storyboard.length - 1)}` : '';
    v.src = '/api/video/' + job.id;
    $('download').href = '/api/download/' + job.id;
    playhead(0);
  } else if (!done) {
    if (v.dataset.id) { v.pause(); v.removeAttribute('src'); delete v.dataset.id; }
    if (job.has_preview && !over) $('still').src = `/api/preview/${job.id}?f=${job.frame}`;
    else if (job.storyboard.length && !job.has_preview) $('still').src = `/api/storyboard/${job.id}/${job.storyboard.length - 1}`;
  }
}

function playhead(t) {
  const dur = job?.duration || 1, mark = $('sections').querySelector('i');
  if (mark) { mark.hidden = false; mark.style.left = Math.min(100, t / dur * 100) + '%'; }
  let now = -1;
  (job?.storyboard || []).forEach((s, i) => { if (t >= s.start && t < s.end) now = i; });
  [...$('shots').children].forEach((n, i) => n.classList.toggle('now', i === now));
}
$('video').addEventListener('timeupdate', () => playhead($('video').currentTime));

init().catch(e => fail(e.message));
