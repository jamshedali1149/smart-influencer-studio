/* ==========================================================================
   Smart Influencer Studio - front-end logic (vanilla JS, no framework)
   Page 1 (home)   : drag & drop upload
   Page 2 (result) : sidebar state, AJAX processing, before/after slider, score UI
   ========================================================================== */
(function () {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const readJSON = (id) => { const el = document.getElementById(id); return el ? JSON.parse(el.textContent) : null; };

  /* ----------------------------------------------------------------------
     HOME : drag & drop upload
     ---------------------------------------------------------------------- */
  const dropzone = $('#dropzone');
  if (dropzone) {
    const input = $('#fileInput');
    const form = $('#uploadForm');
    const errBox = $('#dzError');
    const MAX_MB = 10;
    const okType = /^image\/(jpeg|png|webp|bmp)$/;

    const handleFile = (file) => {
      errBox.textContent = '';
      if (!file) return;
      if (!okType.test(file.type)) { errBox.textContent = 'Please choose a JPG, PNG, WEBP or BMP image.'; return; }
      if (file.size > MAX_MB * 1024 * 1024) { errBox.textContent = 'Image is too large (max ' + MAX_MB + ' MB).'; return; }
      $('#dzPreview').src = URL.createObjectURL(file);
      $('.dz-idle', dropzone).classList.add('d-none');
      $('.dz-busy', dropzone).classList.remove('d-none');
      form.submit();
    };

    input.addEventListener('change', () => handleFile(input.files[0]));
    ['dragenter', 'dragover'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
      e.preventDefault(); dropzone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
      e.preventDefault(); dropzone.classList.remove('dragover');
    }));
    dropzone.addEventListener('drop', (e) => {
      const file = e.dataTransfer.files[0];
      if (!file) return;
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;       // put the dropped file inside the real <input>
      handleFile(file);
    });
  }

  /* ----------------------------------------------------------------------
     RESULT : studio editor
     ---------------------------------------------------------------------- */
  const app = $('#studioApp');
  if (!app) return;

  const DEFAULTS = readJSON('default-options');
  const PRESETS = readJSON('presets-data');
  const ANALYSIS = readJSON('initial-analysis');
  let state = Object.assign({}, DEFAULTS, readJSON('initial-options'));
  let currentPreset = app.dataset.preset || '';
  let busy = false;

  const csrf = $('[name=csrfmiddlewaretoken]', app).value;
  const compare = $('#compare');
  const afterImg = $('#afterImg');
  const loading = $('#loading');
  const errorBox = $('#errorBox');

  /* ---------- sidebar <-> state ---------- */
  function syncUI() {
    $$('[data-opt]', app).forEach((el) => {
      const key = el.dataset.opt;
      if (el.classList.contains('chip-group')) {
        $$('.chip', el).forEach((c) => c.classList.toggle('active', c.dataset.value === String(state[key])));
      } else if (el.type === 'checkbox') {
        el.checked = !!state[key];
      } else {
        el.value = state[key];
      }
    });
    $$('output[data-out]', app).forEach((o) => { o.textContent = state[o.dataset.out]; });
    $$('[data-depends]', app).forEach((row) => row.classList.toggle('off', !state[row.dataset.depends]));
    $('#blurRow').classList.toggle('d-none', state.bg_mode !== 'blur');
    $$('#presetBar .btn-preset').forEach((b) => b.classList.toggle('active', b.dataset.preset === currentPreset));
  }

  function setOpt(key, value) {
    state[key] = value;
    currentPreset = 'Custom';
    syncUI();
  }

  $$('[data-opt]', app).forEach((el) => {
    const key = el.dataset.opt;
    if (el.classList.contains('chip-group')) {
      el.addEventListener('click', (e) => {
        const chip = e.target.closest('.chip');
        if (chip) setOpt(key, chip.dataset.value);
      });
    } else if (el.type === 'checkbox') {
      el.addEventListener('change', () => setOpt(key, el.checked));
    } else if (el.type === 'range') {
      el.addEventListener('input', () => setOpt(key, parseInt(el.value, 10)));
    } else {
      el.addEventListener('change', () => setOpt(key, el.value));
    }
  });

  /* ---------- presets ---------- */
  function applyPreset(name) {
    if (busy || !PRESETS[name]) return;
    // preset = defaults + preset values; the user's chosen crop is kept
    state = Object.assign({}, DEFAULTS, PRESETS[name], { crop: state.crop });
    currentPreset = name;
    syncUI();
    processImage();
  }
  $$('#presetBar .btn-preset').forEach((b) => b.addEventListener('click', () => applyPreset(b.dataset.preset)));
  $('#magicBtn').addEventListener('click', () => applyPreset('Influencer Glow'));
  $('#applyBtn').addEventListener('click', () => processImage());
  $('#resetBtn').addEventListener('click', () => {
    if (busy) return;
    state = Object.assign({}, DEFAULTS);
    currentPreset = '';
    syncUI();
  });

  /* ---------- before / after slider ---------- */
  let dragging = false;
  const setPos = (clientX) => {
    const r = compare.getBoundingClientRect();
    const p = Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100));
    compare.style.setProperty('--pos', p + '%');
  };
  compare.addEventListener('pointerdown', (e) => {
    if (busy) return;
    dragging = true;
    compare.setPointerCapture(e.pointerId);
    setPos(e.clientX);
  });
  compare.addEventListener('pointermove', (e) => { if (dragging) setPos(e.clientX); });
  ['pointerup', 'pointercancel'].forEach((ev) => compare.addEventListener(ev, () => { dragging = false; }));

  const fitAspect = () => {
    if (afterImg.naturalWidth) compare.style.setProperty('--ar', afterImg.naturalWidth / afterImg.naturalHeight);
  };
  afterImg.addEventListener('load', fitAspect);
  if (afterImg.complete) fitAspect();

  /* ---------- score + face rendering ---------- */
  const setBar = (id, pct) => { $(id).style.width = Math.max(0, Math.min(100, pct)) + '%'; };

  function renderScore(score, original) {
    $('#scoreEmpty').classList.add('d-none');
    $('#scoreBox').classList.remove('d-none');
    $('#scoreTotal').textContent = Math.round(score.total);
    setBar('#scoreBar', score.total);
    $('#blurInfo').textContent = '(Laplacian var ' + score.blur_value + ')';
    const bl = $('#blurLabel');
    bl.textContent = score.blur_label;
    bl.className = 'badge ' + (score.blur_label === 'Sharp' ? 'text-bg-success' : 'text-bg-danger');
    $('#brightInfo').textContent = '(mean ' + score.brightness + ')';
    $('#brightPts').textContent = score.bright_pts + ' / 30';
    $('#contrastInfo').textContent = '(std ' + score.contrast + ')';
    $('#contrastPts').textContent = score.contrast_pts + ' / 30';
    setBar('#barSharp', (score.sharp_pts / 40) * 100);
    setBar('#barBright', (score.bright_pts / 30) * 100);
    setBar('#barContrast', (score.contrast_pts / 30) * 100);

    const delta = $('#scoreDelta');
    if (original) {
      const d = Math.round(score.total - original.total);
      delta.textContent = 'Original: ' + Math.round(original.total) + '  (' + (d >= 0 ? '+' : '') + d + ')';
      delta.className = 'small ' + (d >= 0 ? 'text-success' : 'text-warning');
    } else {
      delta.textContent = '';
    }
    const list = $('#tipsList');
    list.innerHTML = '';
    score.tips.forEach((t) => { const li = document.createElement('li'); li.textContent = t; list.appendChild(li); });
  }

  function renderFace(face) {
    const f = $('#faceFound');
    f.textContent = face.found ? 'Yes' : 'No';
    f.className = face.found ? 'text-success' : 'text-danger';
    $('#faceConf').textContent = face.confidence + '%';
    $('#faceMethod').textContent = face.method;
  }

  function renderSteps(steps) {
    const ul = $('#appliedList');
    ul.innerHTML = '';
    steps.forEach((s) => { const li = document.createElement('li'); li.textContent = s; ul.appendChild(li); });
    $('#stepsDone').classList.toggle('d-none', steps.length === 0);
  }

  if (ANALYSIS) renderScore(ANALYSIS, null);

  /* ---------- AJAX processing ---------- */
  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.toggle('d-none', !msg);
  }

  async function processImage() {
    if (busy) return;
    busy = true;
    showError('');
    loading.classList.remove('d-none');
    $('#applyBtn').disabled = true;
    try {
      const res = await fetch(app.dataset.processUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': csrf },
        body: JSON.stringify({ options: state, preset: currentPreset }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || 'Processing failed.');

      await new Promise((resolve) => {
        afterImg.onload = () => { fitAspect(); resolve(); };
        afterImg.onerror = resolve;
        afterImg.src = data.processed_url + '?t=' + Date.now();   // cache-buster
      });
      $('#afterTag').textContent = data.transparent ? 'After (transparent PNG)' : 'After';
      $('#downloadBtn').classList.remove('disabled');
      renderFace(data.face);
      renderScore(data.score, data.original_score);
      renderSteps(data.steps);
      currentPreset = data.preset === 'Custom' ? 'Custom' : data.preset;
      syncUI();
      compare.style.setProperty('--pos', '50%');
    } catch (err) {
      showError(err.message || 'Something went wrong.');
    } finally {
      busy = false;
      loading.classList.add('d-none');
      $('#applyBtn').disabled = false;
    }
  }

  syncUI();
})();
