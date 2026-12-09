
'use strict';

// OpenImageGen Editor — core document, layers, compositing, undo/redo, view.
// Layers each own an offscreen <canvas>. The stage composite is rendered to
// #checker for viewing, while flatten() returns a PNG blob for AI/export.
//
// Two compositing features live here:
//   • Per-layer color-key (chroma-key): pick a color + tolerance that becomes
//     transparent for that layer only, applied at composite time.
//   • Deep inpainting: a coarse→fine, multi-pass inpaint runner that
//     progressively shrinks an expanded mask while rising the denoise strength,
//     reusing the existing /submit_inpainting endpoint.

(() => {
  const MAX_DIM = 4096;

  function authHeaders() {
    const headers = {};
    try {
      const key = localStorage.getItem('oig_api_key_v1');
      if (key) headers['X-API-Key'] = key;
    } catch {}
    return headers;
  }

  function makeCanvas(w, h) {
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.min(MAX_DIM, Math.round(w)));
    c.height = Math.max(1, Math.min(MAX_DIM, Math.round(h)));
    return c;
  }

  // Normalize a dimension to the nearest multiple of 8 (diffusion pipelines
  // require dimensions divisible by 8). Never returns 0.
  function norm8(n) {
    return Math.max(8, Math.round(n / 8) * 8);
  }

  // Parse "#rrggbb" / "rgb(r,g,b)" / [r,g,b] into a clamped [r,g,b] triple.
  function toRgb(value, fallback = [0, 255, 0]) {
    if (Array.isArray(value) && value.length >= 3) {
      return value.slice(0, 3).map(v => Math.max(0, Math.min(255, Math.round(Number(v)))));
    }
    if (typeof value === 'string') {
      const s = value.trim();
      let m = /^#?([0-9a-f]{6})$/i.exec(s.replace('#', ''));
      if (/^#?[0-9a-f]{6}$/i.test(s || '')) {
        const hex = s.replace('#', '');
        return [
          parseInt(hex.slice(0, 2), 16),
          parseInt(hex.slice(2, 4), 16),
          parseInt(hex.slice(4, 6), 16),
        ];
      }
      m = /^rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)$/i.exec(s);
      if (m) return [Number(m[1]), Number(m[2]), Number(m[3])].map(v => Math.max(0, Math.min(255, v)));
    }
    return fallback.slice();
  }

  let uid = 0;
  function newLayerId() { return 'L' + (++uid); }

  // Blend modes understood by the canvas 2D compositor.
  const BLEND_MODES = [
    'source-over', 'multiply', 'screen', 'overlay', 'darken', 'lighten',
    'color-dodge', 'color-burn', 'soft-light', 'hard-light', 'difference',
    'exclusion', 'hue', 'saturation', 'color', 'luminosity',
  ];

  class Layer {
    constructor({ name, width, height, data = null } = {}) {
      this.id = newLayerId();
      this.name = name || `Layer ${uid}`;
      this.canvas = makeCanvas(width, height);
      this.ctx = this.canvas.getContext('2d');
      this.visible = true;
      this.opacity = 1;
      this.blend = 'source-over';
      this.locked = false;
      // Per-layer chroma key. When enabled, pixels whose distance from
      // `color` is within `tolerance` become fully transparent; pixels within
      // `tolerance + softness` fade linearly (anti-aliased edge).
      this.colorKey = { enabled: false, color: [0, 255, 0], tolerance: 16, softness: 24 };
      this._thumb = null;
      this._keyed = null;
      if (data) this.ctx.drawImage(data, 0, 0);
    }
    get width() { return this.canvas.width; }
    get height() { return this.canvas.height; }
    snapshot() {
      const c = document.createElement('canvas');
      c.width = this.canvas.width;
      c.height = this.canvas.height;
      c.getContext('2d').drawImage(this.canvas, 0, 0);
      return c;
    }
    restore(canvas) {
      this.canvas.width = canvas.width;
      this.canvas.height = canvas.height;
      this.ctx = this.canvas.getContext('2d');
      this.ctx.clearRect(0, 0, canvas.width, canvas.height);
      this.ctx.drawImage(canvas, 0, 0);
      this.invalidate();
    }
    // Merge a partial color-key config and drop cached renders.
    setColorKey(opts = {}) {
      this.colorKey = { ...this.colorKey, ...opts };
      this.colorKey.color = toRgb(this.colorKey.color, this.colorKey.color);
      this.colorKey.tolerance = Math.max(0, Math.min(442, Number(this.colorKey.tolerance) || 0));
      this.colorKey.softness = Math.max(0, Math.min(442, Number(this.colorKey.softness) || 0));
      this.invalidate();
      return this.colorKey;
    }
    // Return the canvas to draw during compositing: the raw canvas when no key
    // is active, else a cached chroma-keyed copy.
    keyedCanvas() {
      const ck = this.colorKey;
      if (!ck || !ck.enabled) return this.canvas;
      if (this._keyed) return this._keyed;
      const w = this.canvas.width;
      const h = this.canvas.height;
      const out = makeCanvas(w, h);
      const octx = out.getContext('2d');
      octx.drawImage(this.canvas, 0, 0);
      let img;
      try {
        img = octx.getImageData(0, 0, w, h);
      } catch {
        // Tainted canvas (cross-origin pixels) — fall back to no keying.
        this._keyed = out;
        return out;
      }
      const d = img.data;
      const [kr, kg, kb] = ck.color;
      const tol = ck.tolerance;
      const soft = ck.softness;
      const maxTol = tol + soft;
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] === 0) continue;
        const dr = d[i] - kr;
        const dg = d[i + 1] - kg;
        const db = d[i + 2] - kb;
        const dist = Math.sqrt(dr * dr + dg * dg + db * db);
        if (dist <= tol) {
          d[i + 3] = 0;
        } else if (dist < maxTol && soft > 0) {
          const t = (dist - tol) / soft;
          d[i + 3] = Math.round(d[i + 3] * Math.min(1, Math.max(0, t)));
        }
      }
      octx.putImageData(img, 0, 0);
      this._keyed = out;
      return out;
    }
    thumb() {
      if (this._thumb) return this._thumb;
      const s = 68;
      const ratio = Math.min(s / this.width, s / this.height, 1);
      const tc = document.createElement('canvas');
      tc.width = Math.max(1, Math.round(this.width * ratio));
      tc.height = Math.max(1, Math.round(this.height * ratio));
      tc.getContext('2d').drawImage(this.keyedCanvas(), 0, 0, tc.width, tc.height);
      this._thumb = tc.toDataURL('image/png');
      return this._thumb;
    }
    invalidate() { this._thumb = null; this._keyed = null; }
  }

  class Editor {
    constructor() {
      this.width = 1024;
      this.height = 1024;
      this.layers = [];
      this.activeId = null;
      this.zoom = 1;
      this.panX = 0;
      this.panY = 0;
      this.maskCanvas = null;
      this.selection = null; // {x,y,w,h} for clipboard operations
      this.clipboard = null;
      // Linear history timeline: each entry is a full document snapshot and
      // `cursor` points at the currently-applied state. Entries after the cursor
      // are "future" (redoable) states. undoStack/redoStack are derived getters
      // kept for backward compatibility with the rest of the UI.
      this.timeline = [];
      this.cursor = -1;
      this.MAX_HISTORY = 50;
      this.listeners = { change: [], selection: [], history: [] };
    }

    // Derived views over the timeline. undoStack = states up to and including the
    // cursor; redoStack = states after the cursor, in re-appliable order.
    get undoStack() {
      return this.cursor >= 0 ? this.timeline.slice(0, this.cursor + 1) : [];
    }
    get redoStack() {
      return this.cursor >= 0 ? this.timeline.slice(this.cursor + 1) : this.timeline.slice();
    }

    on(event, cb) { (this.listeners[event] ||= []).push(cb); return this; }
    emit(event) { (this.listeners[event] || []).forEach(cb => { try { cb(this); } catch (e) { console.error(e); } }); }

    init(width, height, bg = 'transparent') {
      this.width = Math.max(1, Math.min(MAX_DIM, Math.round(width)));
      this.height = Math.max(1, Math.min(MAX_DIM, Math.round(height)));
      this.layers = [];
      this.activeId = null;
      this.maskCanvas = makeCanvas(this.width, this.height);
      this.selection = null;
      this.timeline = [];
      this.cursor = -1;
      const base = new Layer({ name: 'Background', width: this.width, height: this.height });
      if (bg !== 'transparent') {
        base.ctx.fillStyle = bg === 'white' ? '#ffffff' : bg === 'black' ? '#000000' : bg;
        base.ctx.fillRect(0, 0, this.width, this.height);
      }
      this.layers.push(base);
      this.activeId = base.id;
      // Seed the timeline with the freshly-initialized document as the base
      // state so the user always has a meaningful origin point to jump back to.
      this._pushTimeline('New document');
      this.cursor = this.timeline.length - 1;
      this.emit('history');
      this.emit('change');
    }

    // Full snapshot of the current document used as a history timeline entry.
    _snapshot(label) {
      return {
        label,
        layers: this.layers.map(l => ({
          id: l.id, name: l.name, visible: l.visible, opacity: l.opacity, blend: l.blend,
          locked: l.locked, data: l.snapshot(),
          colorKey: { ...l.colorKey, color: l.colorKey.color.slice() },
        })),
        activeId: this.activeId,
        width: this.width,
        height: this.height,
      };
    }

    // Append a snapshot to the timeline and enforce the retention cap. The
    // cursor is NOT moved here; callers set it explicitly.
    _pushTimeline(label) {
      this.timeline.push(this._snapshot(label));
      if (this.timeline.length > this.MAX_HISTORY) this.timeline.shift();
    }

    get active() { return this.layers.find(l => l.id === this.activeId) || null; }
    get layerIndex() { return this.layers.findIndex(l => l.id === this.activeId); }
    layerById(id) { return this.layers.find(l => l.id === id) || null; }

    addLayer(opts = {}) {
      const l = new Layer({ width: this.width, height: this.height, ...opts });
      const at = this.layerIndex;
      this.layers.splice(at < 0 ? this.layers.length : at + 1, 0, l);
      this.activeId = l.id;
      this.commit(opts.name ? `Add ${opts.name}` : 'Add layer');
      return l;
    }

    duplicateLayer() {
      const src = this.active;
      if (!src) return;
      const dup = new Layer({ name: src.name + ' copy', width: this.width, height: this.height, data: src.canvas });
      dup.opacity = src.opacity;
      dup.blend = src.blend;
      dup.visible = src.visible;
      dup.colorKey = { ...src.colorKey, color: src.colorKey.color.slice() };
      const at = this.layerIndex;
      this.layers.splice(at + 1, 0, dup);
      this.activeId = dup.id;
      this.commit('Duplicate layer');
    }

    deleteLayer() {
      if (this.layers.length <= 1) return;
      const at = this.layerIndex;
      this.layers.splice(at, 1);
      this.activeId = this.layers[Math.max(0, at - 1)].id;
      this.commit('Delete layer');
    }

    setActive(id) { this.activeId = id; this.emit('selection'); this.emit('change'); }

    // ---- Color key ------------------------------------------------------------
    // Define the chroma-key for a specific layer (or the active one). Passing
    // `{ enabled, color, tolerance, softness }` merges with the current config.
    setLayerColorKey(id, opts = {}) {
      const l = this.layerById(id);
      if (!l) return false;
      l.setColorKey(opts);
      this.commit('Color key');
      return true;
    }
    setActiveColorKey(opts = {}) { return this.setLayerColorKey(this.activeId, opts); }

    // ---- Layer ordering -------------------------------------------------------
    moveLayer(direction) {
      const at = this.layerIndex;
      if (at < 0) return false;
      const target = direction === 'up' ? at + 1 : at - 1;
      if (target < 0 || target >= this.layers.length) return false;
      const [layer] = this.layers.splice(at, 1);
      this.layers.splice(target, 0, layer);
      this.commit(direction === 'up' ? 'Raise layer' : 'Lower layer');
      return true;
    }

    reorderLayer(fromIndex, toIndex) {
      if (fromIndex === toIndex || fromIndex < 0 || toIndex < 0 ||
          fromIndex >= this.layers.length || toIndex >= this.layers.length) return false;
      const [layer] = this.layers.splice(fromIndex, 1);
      this.layers.splice(toIndex, 0, layer);
      this.commit('Reorder layer');
      return true;
    }

    moveLayerToTop() {
      const at = this.layerIndex;
      if (at < 0 || at === this.layers.length - 1) return false;
      const [layer] = this.layers.splice(at, 1);
      this.layers.push(layer);
      this.commit('Move layer to top');
      return true;
    }

    moveLayerToBottom() {
      const at = this.layerIndex;
      if (at <= 0) return false;
      const [layer] = this.layers.splice(at, 1);
      this.layers.unshift(layer);
      this.commit('Move layer to bottom');
      return true;
    }

    // ---- History (linear timeline + cursor) -----------------------------------
    // Record the current document as a new history step. Any redoable "future"
    // states after the cursor are discarded, then the cursor advances onto the
    // newly-recorded state.
    commit(label = 'edit') {
      if (this.cursor >= 0 && this.cursor < this.timeline.length - 1) {
        this.timeline.splice(this.cursor + 1);
      }
      this.timeline.push(this._snapshot(label));
      if (this.timeline.length > this.MAX_HISTORY) this.timeline.shift();
      this.cursor = this.timeline.length - 1;
      this.emit('history');
      this.emit('change');
    }

    _restore(state) {
      this.width = state.width;
      this.height = state.height;
      this.layers = state.layers.map(s => {
        const l = new Layer({ name: s.name, width: state.width, height: state.height, data: s.data });
        l.id = s.id;
        l.visible = s.visible;
        l.opacity = s.opacity;
        l.blend = s.blend;
        l.locked = s.locked;
        if (s.colorKey) {
          l.colorKey = { ...s.colorKey, color: s.colorKey.color.slice() };
        }
        return l;
      });
      if (!this.maskCanvas || this.maskCanvas.width !== state.width || this.maskCanvas.height !== state.height) {
        this.maskCanvas = makeCanvas(state.width, state.height);
      }
      this.activeId = state.activeId;
      this.emit('history');
      this.emit('change');
      this.emit('selection');
    }

    undo() {
      if (this.cursor <= 0) return false;
      this.cursor -= 1;
      this._restore(this.timeline[this.cursor]);
      this.emit('history');
      return true;
    }

    redo() {
      if (this.cursor >= this.timeline.length - 1) return false;
      this.cursor += 1;
      this._restore(this.timeline[this.cursor]);
      this.emit('history');
      return true;
    }

    get historyLabels() {
      return this.undoStack.map(s => s.label);
    }

    // Ordered history entries for the UI. Each entry maps 1:1 to a timeline
    // snapshot with a flag for its relation to the current cursor position.
    historyEntries() {
      return this.timeline.map((snapshot, index) => ({
        index,
        label: snapshot.label,
        active: index === this.cursor,
        future: index > this.cursor,
        past: index < this.cursor,
      }));
    }

    // Jump directly to any timeline position (past OR future), restoring that
    // snapshot and moving the cursor there in one step.
    jumpToHistory(targetIndex) {
      if (targetIndex < 0 || targetIndex >= this.timeline.length) return false;
      if (targetIndex === this.cursor) return true;
      this.cursor = targetIndex;
      this._restore(this.timeline[this.cursor]);
      this.emit('history');
      return true;
    }

    resize(width, height) {
      const w = Math.max(1, Math.min(MAX_DIM, Math.round(width)));
      const h = Math.max(1, Math.min(MAX_DIM, Math.round(height)));
      this.layers.forEach(l => {
        const snapped = l.snapshot();
        l.canvas.width = w;
        l.canvas.height = h;
        l.ctx = l.canvas.getContext('2d');
        l.ctx.drawImage(snapped, 0, 0);
        l.invalidate();
      });
      const oldMask = this.maskCanvas;
      this.maskCanvas = makeCanvas(w, h);
      if (oldMask) this.maskCanvas.getContext('2d').drawImage(oldMask, 0, 0);
      this.width = w;
      this.height = h;
      this.selection = null;
      this.commit('Resize');
    }

    // Scale the document AND all layer content proportionally.
    scale(width, height) {
      const w = Math.max(1, Math.min(MAX_DIM, Math.round(width)));
      const h = Math.max(1, Math.min(MAX_DIM, Math.round(height)));
      this.layers.forEach(l => {
        const snapped = l.snapshot();
        l.canvas.width = w;
        l.canvas.height = h;
        l.ctx = l.canvas.getContext('2d');
        l.ctx.imageSmoothingEnabled = true;
        l.ctx.imageSmoothingQuality = 'high';
        l.ctx.drawImage(snapped, 0, 0, w, h);
        l.invalidate();
      });
      const oldMask = this.maskCanvas;
      this.maskCanvas = makeCanvas(w, h);
      if (oldMask) {
        this.maskCanvas.getContext('2d').drawImage(oldMask, 0, 0, w, h);
      }
      this.width = w;
      this.height = h;
      this.selection = null;
      this.commit('Scale');
    }

    // Composite a rectangular region at a target scale (used for thumbnails/preview).
    compositeRegion(x, y, w, h, scale = 1) {
      const out = makeCanvas(w * scale, h * scale);
      const octx = out.getContext('2d');
      octx.imageSmoothingQuality = 'high';
      // Source coordinates are in full document pixels; the destination is scaled.
      octx.drawImage(this.compositeFull(), x, y, w, h, 0, 0, w * scale, h * scale);
      return out;
    }

    compositeFull() {
      if (!this._compositeCache) {
        this._compositeCache = makeCanvas(this.width, this.height);
      }
      const cache = this._compositeCache;
      if (cache.width !== this.width || cache.height !== this.height) {
        cache.width = this.width;
        cache.height = this.height;
      }
      const octx = cache.getContext('2d');
      octx.clearRect(0, 0, this.width, this.height);
      for (const l of this.layers) {
        if (!l.visible) continue;
        octx.globalAlpha = l.opacity;
        octx.globalCompositeOperation = l.blend;
        octx.drawImage(l.keyedCanvas(), 0, 0);
      }
      octx.globalAlpha = 1;
      octx.globalCompositeOperation = 'source-over';
      return cache;
    }

    // Return a fresh canvas (safe to mutate) of the full composite.
    composite() {
      const full = this.compositeFull();
      const out = makeCanvas(this.width, this.height);
      out.getContext('2d').drawImage(full, 0, 0);
      return out;
    }

    flattenBlob(type = 'image/png', quality = 1) {
      const out = this.composite();
      return new Promise(resolve => out.toBlob(resolve, type, quality));
    }

    // ---- Mask handling --------------------------------------------------------
    clearMask() {
      if (!this.maskCanvas) return;
      this.maskCanvas.getContext('2d').clearRect(0, 0, this.width, this.height);
      this.emit('change');
    }

    invertMask() {
      if (!this.maskCanvas) return;
      const ctx = this.maskCanvas.getContext('2d');
      const img = ctx.getImageData(0, 0, this.width, this.height);
      const d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        const on = d[i + 3] > 8;
        if (on) { d[i] = d[i + 1] = d[i + 2] = 0; d[i + 3] = 0; }
        else { d[i] = d[i + 1] = d[i + 2] = 255; d[i + 3] = 255; }
      }
      ctx.putImageData(img, 0, 0);
      this.emit('change');
    }

    hasMask() {
      if (!this.maskCanvas) return false;
      try {
        const data = this.maskCanvas.getContext('2d').getImageData(0, 0, this.width, this.height).data;
        for (let i = 3; i < data.length; i += 4 * 97) { if (data[i] > 8) return true; }
        return false;
      } catch { return true; }
    }

    exportMask() {
      const out = makeCanvas(this.width, this.height);
      const octx = out.getContext('2d');
      octx.fillStyle = '#000';
      octx.fillRect(0, 0, this.width, this.height);
      octx.drawImage(this.maskCanvas, 0, 0);
      return new Promise(resolve => out.toBlob(resolve, 'image/png'));
    }

    // Grow (dilate) the painted mask by `radius` pixels and optionally feather
    // the edge. Returns a NEW canvas; the live mask is untouched. Used by
    // deepInpaint to give early passes more surrounding context.
    growMask(radius, feather = 0) {
      if (!this.maskCanvas) return null;
      const r = Math.max(0, Math.round(radius));
      const f = Math.max(0, Math.round(feather));
      if (r === 0 && f === 0) return this.maskCanvas;
      const w = this.width;
      const h = this.height;
      const src = this.maskCanvas;
      const dilated = makeCanvas(w, h);
      const dctx = dilated.getContext('2d');
      // A cheap dilation: stamp the source at points around a ring of radius r,
      // then add the original. Overlapping alpha accumulates, so the painted
      // region spreads outward by ~r pixels in every direction.
      const steps = Math.max(8, Math.min(64, r * 2));
      for (let s = 0; s < steps; s++) {
        const a = (s / steps) * Math.PI * 2;
        dctx.drawImage(src, Math.cos(a) * r, Math.sin(a) * r);
      }
      dctx.drawImage(src, 0, 0);
      if (f === 0) return dilated;
      const out = makeCanvas(w, h);
      const octx = out.getContext('2d');
      if ('filter' in octx) octx.filter = `blur(${f}px)`;
      octx.drawImage(dilated, 0, 0);
      return out;
    }

    // Wrap an arbitrary canvas into an image/png Blob for upload.
    maskBlobFromCanvas(canvas, type = 'image/png') {
      return new Promise(resolve => canvas.toBlob(resolve, type));
    }

    // Fit an image element into a fresh canvas at the requested size.
    _imageToCanvas(img, w = img.naturalWidth || img.width, h = img.naturalHeight || img.height) {
      const c = makeCanvas(w, h);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      return c;
    }

    // ---- Deep inpainting ------------------------------------------------------
    // Multi-pass, coarse→fine inpainting over the existing /submit_inpainting
    // endpoint. Each pass:
    //   1. builds a progressively smaller (dilated in early passes) mask,
    //   2. uploads the current best image as the init image,
    //   3. submits an inpaint job with a strength that rises pass over pass,
    //   4. feeds that result into the next pass.
    // The final image is added to the document as a new layer.
    //
    //   options.prompt / negativePrompt / modelName / seed / steps /
    //   guidanceScale   — forwarded to the inpaint request,
    //   options.passes      — number of refinement passes (1–6, default 3),
    //   options.baseStrength— final-pass denoise strength (default 0.85),
    //   options.maxGrow     — starting mask dilation in px (default 3% of min
    //                         dimension; 0 disables the coarse expansion),
    //   options.onProgress  — callback({ pass, passes, progress, message }).
    async deepInpaint(options = {}) {
      const ai = window.OIG_AI;
      if (!ai) throw new Error('AI bridge unavailable (editor_ai.js not loaded).');
      if (!this.hasMask()) throw new Error('Paint a mask before deep inpainting.');

      const passes = Math.max(1, Math.min(6, Math.round(options.passes || 3)));
      const baseStrength = Math.min(1, Math.max(0.05, Number(options.baseStrength) || 0.85));
      const maxGrow = options.maxGrow != null
        ? Math.max(0, Math.round(options.maxGrow))
        : Math.round(Math.min(this.width, this.height) * 0.03);
      const endpoint = options.endpoint || '/submit_inpainting';
      const onProgress = typeof options.onProgress === 'function' ? options.onProgress : null;

      // Diffusion requires dimensions divisible by 8; normalize once so every
      // pass shares identical geometry.
      const reqW = norm8(this.width);
      const reqH = norm8(this.height);

      const baseBody = {
        prompt: options.prompt || '',
        negative_prompt: options.negativePrompt || options.negative_prompt || null,
        model_name: options.modelName || options.model_name || null,
        seed: options.seed != null ? options.seed : null,
        steps: options.steps || null,
        guidance_scale: options.guidanceScale != null ? options.guidanceScale : null,
        width: reqW,
        height: reqH,
      };
      Object.keys(baseBody).forEach(k => { if (baseBody[k] == null) delete baseBody[k]; });

      const uploadId = res => res && (res.image_id || res.id || res.file_id);
      let current = null; // Image element carried between passes.

      for (let p = 0; p < passes; p++) {
        const t = passes === 1 ? 1 : p / (passes - 1); // 0 = coarse … 1 = fine
        const grow = Math.round(maxGrow * (1 - t));
        const feather = grow > 0 ? Math.round(grow / 2) : 0;
        const strength = Math.min(1, baseStrength * (0.65 + 0.35 * t));

        // Prepare the (dilated) mask at request dimensions and upload it to the
        // dedicated mask endpoint so the backend stores it as mask_<id>.png.
        const maskCanvas = this.growMask(grow, feather);
        const maskScaled = makeCanvas(reqW, reqH);
        maskScaled.getContext('2d').drawImage(maskCanvas, 0, 0, reqW, reqH);
        const maskBlob = await this.maskBlobFromCanvas(maskScaled);
        const maskResponse = ai.uploadMask
          ? await ai.uploadMask(maskBlob, `mask_pass${p + 1}.png`)
          : await ai.uploadImage(maskBlob, `mask_pass${p + 1}.png`);
        const maskUpload = maskResponse && (maskResponse.mask_id || maskResponse.image_id || maskResponse.id);
        if (!maskUpload) throw new Error('Mask upload failed.');

        // Prepare the init image (current best → resized to request dimensions).
        const sourceCanvas = current ? this._imageToCanvas(current) : this.composite();
        const initScaled = makeCanvas(reqW, reqH);
        initScaled.getContext('2d').drawImage(sourceCanvas, 0, 0, reqW, reqH);
        const initUpload = uploadId(await ai.uploadImage(await ai.blobFromCanvas(initScaled), `init_pass${p + 1}.png`));
        if (!initUpload) throw new Error('Init image upload failed.');

        const body = { ...baseBody, init_image_id: initUpload, mask_image_id: maskUpload, strength };
        const submitted = await ai.postJSON(endpoint, body);
        const jobId = submitted && (submitted.job_id || submitted.id);
        if (!jobId) throw new Error('Inpainting job was not accepted.');

        const status = await ai.pollJob(jobId, (progress, message) => {
          if (onProgress) onProgress({ pass: p + 1, passes, progress, message });
        });
        const url = (status.image_urls && status.image_urls[0]) || status.image_url;
        if (!url) throw new Error('Inpainting produced no image.');
        current = await ai.loadImageFromUrl(url);
      }

      if (!current) return null;
      const layer = new Layer({ name: 'Deep inpaint', width: this.width, height: this.height });
      layer.ctx.drawImage(current, 0, 0, this.width, this.height);
      const at = this.layerIndex;
      this.layers.splice(at < 0 ? this.layers.length : at + 1, 0, layer);
      this.activeId = layer.id;
      this.commit('Deep inpaint');
      return layer;
    }

    // ---- Selection / clipboard -------------------------------------------------
    setSelection(rect) { this.selection = rect; this.emit('change'); }
    clearSelection() { this.selection = null; this.emit('change'); }

    copySelection() {
      const src = this.active;
      if (!src) return false;
      const sel = this.selection || { x: 0, y: 0, w: this.width, h: this.height };
      const c = makeCanvas(sel.w, sel.h);
      c.getContext('2d').drawImage(src.canvas, sel.x, sel.y, sel.w, sel.h, 0, 0, sel.w, sel.h);
      this.clipboard = c;
      return true;
    }

    cutSelection() {
      if (!this.copySelection()) return false;
      const l = this.active;
      if (!l || l.locked) return false;
      const sel = this.selection || { x: 0, y: 0, w: this.width, h: this.height };
      l.ctx.clearRect(sel.x, sel.y, sel.w, sel.h);
      l.invalidate();
      this.commit('Cut');
      return true;
    }

    pasteClipboard() {
      if (!this.clipboard) return false;
      const l = this.active || this.addLayer({ name: 'Pasted' });
      l.ctx.drawImage(this.clipboard, 0, 0);
      l.invalidate();
      this.commit('Paste');
      return true;
    }

    flattenAll() {
      const flat = this.composite();
      const merged = new Layer({ name: 'Flattened', width: this.width, height: this.height, data: flat });
      this.layers = [merged];
      this.activeId = merged.id;
      this.commit('Flatten');
    }

    clearLayer() {
      const l = this.active;
      if (!l || l.locked) return;
      l.ctx.clearRect(0, 0, l.width, l.height);
      l.invalidate();
      this.commit('Clear layer');
    }

    mergeDown() {
      const at = this.layerIndex;
      if (at <= 0) return;
      const upper = this.layers[at];
      const lower = this.layers[at - 1];
      if (lower.locked) return;
      lower.ctx.save();
      lower.ctx.globalAlpha = upper.opacity;
      lower.ctx.globalCompositeOperation = upper.blend;
      lower.ctx.drawImage(upper.keyedCanvas(), 0, 0);
      lower.ctx.restore();
      lower.invalidate();
      this.layers.splice(at, 1);
      this.activeId = lower.id;
      this.commit('Merge down');
    }

    // Crop the document and all layers to an integer rect {x,y,w,h}.
    crop(rect) {
      const x = Math.max(0, Math.round(rect.x));
      const y = Math.max(0, Math.round(rect.y));
      const w = Math.max(1, Math.min(MAX_DIM, Math.round(rect.w)));
      const h = Math.max(1, Math.min(MAX_DIM, Math.round(rect.h)));
      this.layers.forEach(l => {
        const snapped = l.snapshot();
        l.canvas.width = w;
        l.canvas.height = h;
        l.ctx = l.canvas.getContext('2d');
        l.ctx.clearRect(0, 0, w, h);
        l.ctx.drawImage(snapped, -x, -y);
        l.invalidate();
      });
      const oldMask = this.maskCanvas;
      this.maskCanvas = makeCanvas(w, h);
      if (oldMask) this.maskCanvas.getContext('2d').drawImage(oldMask, -x, -y);
      this.width = w;
      this.height = h;
      this.selection = null;
      this.commit('Crop');
      this.emit('selection');
    }

    // ---- Image loading ---------------------------------------------------------
    loadImage(img, { layerName = 'Image', replace = false } = {}) {
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      if (replace || !this.layers.length) {
        this.width = Math.max(1, Math.min(MAX_DIM, w));
        this.height = Math.max(1, Math.min(MAX_DIM, h));
        this.maskCanvas = makeCanvas(this.width, this.height);
        this.layers = [];
        const l = new Layer({ name: layerName, width: this.width, height: this.height });
        l.ctx.drawImage(img, 0, 0, this.width, this.height);
        this.layers.push(l);
        this.activeId = l.id;
        // Reset history to a single base state for the freshly-loaded image.
        this.timeline = [];
        this.cursor = -1;
        this._pushTimeline('Open image');
        this.cursor = this.timeline.length - 1;
      } else {
        const l = new Layer({ name: layerName, width: this.width, height: this.height });
        l.ctx.drawImage(img, 0, 0);
        this.layers.push(l);
        this.activeId = l.id;
        this.commit('Load image');
      }
      this.emit('history');
      this.emit('change');
      this.emit('selection');
    }
  }

  // Convenience hooks so external UI scripts can trigger the new capabilities
  // without importing the class.
  window.OIG_DEEP_INPAINT = (opts = {}) => {
    if (!window.editor) return Promise.reject(new Error('Editor not ready.'));
    return window.editor.deepInpaint(opts);
  };
  window.OIG_SET_COLOR_KEY = (opts = {}, layerId = null) => {
    if (!window.editor) return false;
    return layerId ? window.editor.setLayerColorKey(layerId, opts) : window.editor.setActiveColorKey(opts);
  };

  window.Editor = Editor;
  window.Layer = Layer;
  window.makeCanvas = makeCanvas;
  window.authHeaders = authHeaders;
  window.BLEND_MODES = BLEND_MODES;
})();
