
'use strict';

// OpenImageGen Editor — AI bridge to the generation backend.
// Wires the editor document into /upload, /submit_img2img, /upload_mask and
// /submit_inpainting, polls /status/{id}, and inserts resulting images as new
// layers. All network calls reuse authHeaders() from editor_core.js.
//
// The generation panel exposes fine-grained parameters (seed, steps, CFG,
// sampler, dimensions, batch, strength, negative prompt) that adapt to the
// selected model's advertised capabilities. Model metadata is fetched from
// /models; the defaults for the current model come from its
// `generation_defaults` block, which the backend already tunes per family.

(() => {
  const AI = { models: {} };

  // ---- Toast helper ------------------------------------------------------
  function toast(message, type = 'info', duration = 4500) {
    const host = document.getElementById('toasts');
    if (!host) { console.log('[editor]', message); return; }
    const el = document.createElement('div');
    el.className = `toast${type === 'error' ? ' err' : type === 'warn' ? ' warn' : ''}`;
    el.textContent = message;
    host.appendChild(el);
    setTimeout(() => el.remove(), duration);
  }
  AI.toast = toast;

  // ---- Networking helpers ------------------------------------------------
  function headers() {
    return typeof authHeaders === 'function' ? authHeaders() : {};
  }

  async function jsonFetch(path, options = {}) {
    const response = await fetch(path, {
      ...options,
      headers: { ...headers(), ...(options.headers || {}) },
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
      const detail = Array.isArray(error.detail)
        ? error.detail.map(item => item.msg || String(item)).join('; ')
        : error.detail;
      throw new Error(detail || `HTTP ${response.status}`);
    }
    return response.json();
  }

  function blobToFile(blob, name) {
    return new File([blob], name, { type: blob.type || 'image/png' });
  }

  async function uploadBlob(blob, endpoint = '/upload') {
    const form = new FormData();
    form.append('file', blobToFile(blob, `editor_${Date.now()}.png`));
    return jsonFetch(endpoint, { method: 'POST', body: form });
  }

  // Upload a Blob as a mask and return its ``mask_id``. Masks MUST be sent to
  // the dedicated /upload_mask endpoint: the backend stores them as
  // ``mask_<id>.png`` (greyscale) and inpainting resolves them by that path,
  // unlike ordinary images uploaded through /upload.
  async function uploadMask(blob, filename = 'mask.png') {
    const fd = new FormData();
    fd.append('file', blob, filename);
    const headers = {};
    try {
      const k = localStorage.getItem('oig_api_key_v1');
      if (k) headers['X-API-Key'] = k;
    } catch {}
    const res = await fetch(API + '/upload_mask', { method: 'POST', headers, body: fd });
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      throw new Error(`Mask upload failed (${res.status}): ${text.slice(0, 300)}`);
    }
    return res.json();
  }

  // ---- Sampler catalog (must match ImageGenerationRequest.sampler Literal) ----
  const SAMPLERS = [
    { value: 'dpmpp_2m_karras', label: 'DPM++ 2M Karras · balanced' },
    { value: 'dpmpp_2m_sde_karras', label: 'DPM++ 2M SDE Karras · quality' },
    { value: 'dpmpp_2m', label: 'DPM++ 2M' },
    { value: 'dpmpp_sde_karras', label: 'DPM++ SDE Karras' },
    { value: 'unipc', label: 'UniPC · fast low-step' },
    { value: 'flowmatch_euler', label: 'FlowMatch Euler · FLUX / SD3 / Qwen' },
    { value: 'euler_a', label: 'Euler Ancestral · Turbo' },
    { value: 'euler', label: 'Euler' },
    { value: 'ddim', label: 'DDIM' },
  ];

  // ---- Model metadata + UI defaults -------------------------------------
  async function loadModels(selectEl) {
    if (!selectEl) return;
    const previous = selectEl.value;
    try {
      const data = await jsonFetch('/models');
      const models = data.available_models || [];
      AI.models = {};
      for (const model of models) AI.models[model.key] = model;
      selectEl.replaceChildren();
      if (!models.length) {
        const opt = document.createElement('option');
        opt.textContent = 'No models configured';
        opt.value = '';
        selectEl.appendChild(opt);
        selectEl.dataset.loaded = 'true';
        return;
      }
      for (const model of models) {
        const opt = document.createElement('option');
        opt.value = model.key;
        const caps = [];
        if (model.supports_img2img) caps.push('img2img');
        if (model.supports_inpainting) caps.push('inpaint');
        if (!caps.length) caps.push('text2img only');
        const loadedState = model.loaded ? ' · loaded' : model.downloaded ? '' : ' · not downloaded';
        opt.textContent = `${model.key} [${caps.join(', ')}]${loadedState}`;
        opt.dataset.img2img = model.supports_img2img ? 'true' : 'false';
        opt.dataset.inpaint = model.supports_inpainting ? 'true' : 'false';
        selectEl.appendChild(opt);
      }
      selectEl.dataset.loaded = 'true';
      if (previous && AI.models[previous]) selectEl.value = previous;
    } catch (error) {
      const opt = document.createElement('option');
      opt.textContent = `Models unavailable: ${error.message}`;
      opt.value = '';
      selectEl.replaceChildren(opt);
    }
  }
  AI.loadModels = loadModels;

  function getModel(key) { return AI.models[key] || null; }
  AI.getModel = getModel;

  // ---- Sub-workflow plugins (editor-callable workflows) -------------------
  async function loadWorkflows(selectEl) {
    if (!selectEl) return;
    const previous = selectEl.value;
    try {
      const data = await jsonFetch('/v1/subworkflows');
      const workflows = (data.subworkflows || []).filter(w => w.editor && w.editor.enabled);
      selectEl.replaceChildren(new Option('— None (use model) —', ''));
      workflows.forEach(w => {
        const opt = new Option(w.name || w.id, w.id);
        opt.title = w.description || w.id;
        selectEl.appendChild(opt);
      });
      if (previous && workflows.some(w => w.id === previous)) selectEl.value = previous;
    } catch (error) {
      console.warn('Could not load sub-workflows:', error);
    }
  }
  AI.loadWorkflows = loadWorkflows;

  async function runSubWorkflow(editor, { subId, prompt, params = {}, mode, onProgress }) {
    const payload = { prompt, ...params };
    if (mode === 'img2img' || mode === 'inpaint') {
      const blob = await new Promise(resolve => editor.composite().toBlob(resolve, 'image/png'));
      const upload = await uploadBlob(blob);
      payload.init_image_id = upload.image_id;
    }
    if (mode === 'inpaint') {
      if (!editor.hasMask()) {
        throw new Error('Paint a mask (🎭 tool) before running an inpaint workflow.');
      }
      const maskBlob = await editor.exportMask();
      const maskUpload = await uploadBlob(maskBlob, '/upload_mask');
      payload.mask_image_id = maskUpload.mask_id;
    }
    const submission = await jsonFetch(`/v1/subworkflows/${encodeURIComponent(subId)}/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const done = await pollJob(submission.job_id, onProgress);
    if (!done.image_urls?.length) throw new Error('Sub-workflow produced no image.');
    return { image: await blobToImage(await downloadResultImage(done.image_urls[0])), job: done };
  }
  AI.runSubWorkflow = runSubWorkflow;

  function setVal(id, value) {
    if (value == null) return;
    const el = document.getElementById(id);
    if (el) el.value = value;
  }

  function toggle(id, visible) {
    const el = document.getElementById(id);
    if (el) el.style.display = visible ? '' : 'none';
  }

  function updateModeUI() {
    const modeEl = document.getElementById('genMode');
    const strengthField = document.getElementById('genStrengthField');
    if (!modeEl) return;
    if (strengthField) strengthField.style.display = modeEl.value === 'new' ? 'none' : '';
    // For edit modes the request dimensions MUST match the current document.
    // The backend resizes the uploaded init image to width/height, so leaving a
    // model-preset 512×512 here would silently downscale a larger canvas and
    // destroy detail before denoising ever starts.
    if (modeEl.value !== 'new' && window.__editor) {
      setVal('genWidth', Math.max(64, Math.round(window.__editor.width / 8) * 8));
      setVal('genHeight', Math.max(64, Math.round(window.__editor.height / 8) * 8));
    }
  }

  function applyModelDefaults(modelKey) {
    const model = getModel(modelKey);
    if (!model) return;
    const defaults = model.generation_defaults || {};
    const type = model.type || '';
    const isRemote = type === 'openai_image';
    const supportsNegative = model.supports_negative_prompt !== false;

    setVal('genWidth', defaults.width);
    setVal('genHeight', defaults.height);
    setVal('genSteps', defaults.num_inference_steps);
    if (typeof defaults.guidance_scale === 'number') setVal('genCfg', defaults.guidance_scale);

    const samplerSelect = document.getElementById('genSampler');
    if (samplerSelect && defaults.sampler) {
      const has = [...samplerSelect.options].some(o => o.value === defaults.sampler);
      if (has) samplerSelect.value = defaults.sampler;
    }

    toggle('genNegativeField', supportsNegative);
    toggle('genSamplerField', !isRemote);
    toggle('genStepsField', !isRemote);
    toggle('genCfgField', !isRemote);

    const modeEl = document.getElementById('genMode');
    if (modeEl) {
      // A workflow plugin owns mode compatibility — the workflow declares what
      // image types it can consume, so never disable modes from the model here.
      const workflowActive = !!(document.getElementById('genWorkflow')?.value);
      if (workflowActive) {
        for (const opt of modeEl.options) opt.disabled = false;
      } else {
        const supportsImg2Img = !!model.supports_img2img;
        const supportsInpaint = !!model.supports_inpainting;
        for (const opt of modeEl.options) {
          if (opt.value === 'img2img') opt.disabled = !supportsImg2Img;
          if (opt.value === 'inpaint') opt.disabled = !supportsInpaint;
        }
        // Fall back to an available mode only when the current one was disabled.
        if (modeEl.selectedOptions[0]?.disabled) {
          modeEl.value = supportsImg2Img ? 'img2img' : 'new';
        }
      }
    }
    updateModeUI();

    const hint = document.getElementById('genModelHint');
    if (hint) {
      const parts = [];
      if (type) parts.push(type);
      if (defaults.width && defaults.height) parts.push(`${defaults.width}×${defaults.height}`);
      if (defaults.num_inference_steps) parts.push(`${defaults.num_inference_steps} steps`);
      if (typeof defaults.guidance_scale === 'number') parts.push(`CFG ${defaults.guidance_scale}`);
      if (defaults.sampler) parts.push(defaults.sampler);
      if (!supportsNegative) parts.push('(no negative prompt)');
      // Diffusers checkpoints (SD1.x / SDXL / PixArt / Sana) cannot render
      // legible text or typographic layouts. Surface this so users editing
      // posters don't assume their prompt is broken — it's the model.
      if (['stable_diffusion', 'stable_diffusion_xl', 'pixart_sigma', 'sana'].includes(type)) {
        parts.push('weak text rendering');
      }
      hint.textContent = parts.length ? `Defaults · ${parts.join(' · ')}` : '—';
    }
  }
  AI.applyModelDefaults = applyModelDefaults;

  function collectParams(mode, editor) {
    const params = {};
    const negative = (document.getElementById('genNegative')?.value || '').trim();
    if (negative) params.negative_prompt = negative;

    const seedRaw = document.getElementById('genSeed')?.value;
    if (seedRaw != null && String(seedRaw).trim() !== '') {
      const seed = parseInt(seedRaw, 10);
      if (Number.isFinite(seed) && seed >= 0) params.seed = seed;
    }

    const steps = parseInt(document.getElementById('genSteps')?.value || '', 10);
    if (Number.isFinite(steps) && steps > 0) params.num_inference_steps = steps;

    const cfg = parseFloat(document.getElementById('genCfg')?.value);
    if (Number.isFinite(cfg) && cfg >= 0) params.guidance_scale = cfg;

    const batch = parseInt(document.getElementById('genBatch')?.value || '', 10);
    if (Number.isFinite(batch) && batch > 0) params.num_images_per_prompt = batch;

    // For edit modes we override W/H with the live document size; for text2img
    // we honour the editable fields. See updateModeUI() for the same rule.
    if ((mode === 'img2img' || mode === 'inpaint') && editor) {
      params.width = Math.max(64, Math.round(editor.width / 8) * 8);
      params.height = Math.max(64, Math.round(editor.height / 8) * 8);
    } else {
      const width = parseInt(document.getElementById('genWidth')?.value || '', 10);
      const height = parseInt(document.getElementById('genHeight')?.value || '', 10);
      if (Number.isFinite(width) && width > 0) params.width = Math.max(64, Math.round(width / 8) * 8);
      if (Number.isFinite(height) && height > 0) params.height = Math.max(64, Math.round(height / 8) * 8);
    }

    const sampler = document.getElementById('genSampler')?.value;
    if (sampler) params.sampler = sampler;

    if (mode === 'img2img' || mode === 'inpaint') {
      const strength = parseFloat(document.getElementById('genStrength')?.value) / 100;
      if (Number.isFinite(strength)) params.strength = Math.max(0.05, Math.min(1, strength));
    }

    const modelKey = document.getElementById('genModel')?.value || '';
    const model = getModel(modelKey);
    // When a workflow plugin is selected it owns sampler / steps / CFG / prompts
    // internally, so do NOT strip params based on the currently-selected model.
    const workflowActive = !!(document.getElementById('genWorkflow')?.value);
    if (model && !workflowActive) {
      if (model.type === 'openai_image') {
        // Remote providers ignore sampler, steps, CFG, and negative prompts.
        delete params.sampler;
        delete params.negative_prompt;
        delete params.num_inference_steps;
        delete params.guidance_scale;
      } else if (model.supports_negative_prompt === false) {
        delete params.negative_prompt;
      }
    }
    return params;
  }
  AI.collectParams = collectParams;

  // ---- Job polling -------------------------------------------------------
  async function pollJob(jobId, onProgress, { intervalMs = 900, timeoutMs = 900000 } = {}) {
    const started = Date.now();
    while (true) {
      if (Date.now() - started > timeoutMs) throw new Error('Generation timed out.');
      const status = await jsonFetch(`/status/${jobId}`);
      if (onProgress) onProgress(status);
      if (status.status === 'completed') return status;
      if (status.status === 'failed') throw new Error(status.message || 'Generation failed.');
      if (status.status === 'cancelled') throw new Error('Generation was cancelled.');
      await new Promise(resolve => setTimeout(resolve, intervalMs));
    }
  }

  async function downloadResultImage(url) {
    const response = await fetch(url, { headers: headers() });
    if (!response.ok) throw new Error(`Could not download generated image (HTTP ${response.status}).`);
    return response.blob();
  }

  async function blobToImage(blob) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(blob);
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('Generated image could not be decoded.')); };
      img.src = url;
    });
  }

  // ---- Generation flows --------------------------------------------------
  async function generateEdit(editor, { model, prompt, params = {}, onProgress }) {
    const blob = await new Promise(resolve => editor.composite().toBlob(resolve, 'image/png'));
    const upload = await uploadBlob(blob);
    const submission = await jsonFetch('/submit_img2img', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...params,
        prompt,
        init_image_id: upload.image_id,
        model_name: model || undefined,
      }),
    });
    const done = await pollJob(submission.job_id, onProgress);
    if (!done.image_urls?.length) throw new Error('Generation produced no image.');
    return { image: await blobToImage(await downloadResultImage(done.image_urls[0])), job: done };
  }

  async function generateInpaint(editor, { model, prompt, params = {}, onProgress }) {
    if (!editor.hasMask()) throw new Error('Paint a mask with the 🎭 tool before inpainting.');
    const compositeBlob = await new Promise(resolve => editor.composite().toBlob(resolve, 'image/png'));
    const maskBlob = await editor.exportMask();
    const [initUpload, maskUpload] = await Promise.all([
      uploadBlob(compositeBlob),
      uploadBlob(maskBlob, '/upload_mask'),
    ]);
    const submission = await jsonFetch('/submit_inpainting', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...params,
        prompt,
        init_image_id: initUpload.image_id,
        mask_image_id: maskUpload.mask_id,
        model_name: model || undefined,
      }),
    });
    const done = await pollJob(submission.job_id, onProgress);
    if (!done.image_urls?.length) throw new Error('Inpainting produced no image.');
    return { image: await blobToImage(await downloadResultImage(done.image_urls[0])), job: done };
  }

  async function generateNew(editor, { model, prompt, params = {}, onProgress }) {
    const defaults = getModel(model)?.generation_defaults || {};
    const body = { ...params, prompt, model_name: model || undefined };
    if (!body.width) body.width = Math.max(64, Math.round((defaults.width || editor.width) / 8) * 8);
    if (!body.height) body.height = Math.max(64, Math.round((defaults.height || editor.height) / 8) * 8);
    const submission = await jsonFetch('/submit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const done = await pollJob(submission.job_id, onProgress);
    if (!done.image_urls?.length) throw new Error('Generation produced no image.');
    return { image: await blobToImage(await downloadResultImage(done.image_urls[0])), job: done };
  }

  // ---- Insertion into editor ---------------------------------------------
  function insertImageAsLayer(editor, image, name = 'Generated') {
    const scale = Math.min(editor.width / image.width, editor.height / image.height);
    const drawW = Math.max(1, Math.round(image.width * scale));
    const drawH = Math.max(1, Math.round(image.height * scale));
    const layer = editor.addLayer({ name });
    const offX = Math.round((editor.width - drawW) / 2);
    const offY = Math.round((editor.height - drawH) / 2);
    layer.ctx.drawImage(image, offX, offY, drawW, drawH);
    layer.invalidate();
    // addLayer() commits *before* pixels are drawn; record the drawn state.
    editor.commit(`Add ${name}`);
    editor.emit('change');
    return layer;
  }

  // ---- Bind UI -----------------------------------------------------------
  function bind(editor) {
    const panel = document.getElementById('genpanel');
    if (!panel) return;
    const modelSelect = document.getElementById('genModel');
    const promptEl = document.getElementById('genPrompt');
    const modeEl = document.getElementById('genMode');
    const button = document.getElementById('genbtn');
    const progressWrap = document.getElementById('genProgress');
    const progressFill = document.getElementById('genProgressFill');
    const statusPill = document.getElementById('statusPill');
    const samplerSelect = document.getElementById('genSampler');
    const strengthInput = document.getElementById('genStrength');
    const strengthVal = document.getElementById('genStrengthVal');

    // Populate the sampler catalog once.
    if (samplerSelect && !samplerSelect.options.length) {
      for (const sampler of SAMPLERS) {
        const opt = document.createElement('option');
        opt.value = sampler.value;
        opt.textContent = sampler.label;
        samplerSelect.appendChild(opt);
      }
    }

    // Strength slider: live numeric label.
    if (strengthInput) {
      const sync = () => {
        const val = (parseFloat(strengthInput.value) / 100).toFixed(2);
        if (strengthVal) strengthVal.textContent = val;
      };
      strengthInput.addEventListener('input', sync);
      sync();
    }

    // Mode change: hide strength control for text-to-image modes.
    modeEl?.addEventListener('change', updateModeUI);

    // Seed randomizer: fill the field with a fresh integer.
    document.getElementById('genSeedRandom')?.addEventListener('click', () => {
      const seedEl = document.getElementById('genSeed');
      if (seedEl) seedEl.value = Math.floor(Math.random() * 2147483646);
    });

    // Model change: apply model-specific defaults and capability toggles
    // (skipped while a workflow plugin owns generation).
    modelSelect?.addEventListener('change', () => {
      if (document.getElementById('genWorkflow')?.value) return;
      applyModelDefaults(modelSelect.value);
    });

    // Refresh button appended inline with the model select (once).
    if (modelSelect && !modelSelect.parentElement?.querySelector('.oig-model-refresh')) {
      const refreshBtn = document.createElement('button');
      refreshBtn.type = 'button';
      refreshBtn.className = 'mini oig-model-refresh';
      refreshBtn.textContent = '↻';
      refreshBtn.title = 'Reload model list';
      refreshBtn.style.flex = '0 0 auto';
      refreshBtn.addEventListener('click', () => {
        loadModels(modelSelect).then(() => {
          if (!document.getElementById('genWorkflow')?.value) {
            applyModelDefaults(modelSelect.value);
          }
        });
      });
      // Wrap in a row so the button sits next to the selector.
      const row = document.createElement('div');
      row.style.display = 'flex';
      row.style.gap = '6px';
      row.style.alignItems = 'center';
      row.style.marginBottom = '7px';
      modelSelect.parentNode?.insertBefore(row, modelSelect);
      modelSelect.style.flex = '1';
      modelSelect.style.marginBottom = '0';
      row.append(modelSelect, refreshBtn);
    }

    // Sub-workflow dropdown: lists editor-enabled workflows. Selecting one
    // overrides model-based generation for the next click.
    const workflowSelect = document.getElementById('genWorkflow');
    loadWorkflows(workflowSelect);

    // Re-sync models AND workflows whenever the Create tab regains focus so
    // sub-workflows saved in the graph editor appear without a page reload.
    document.querySelector('.insp-tab[data-pane="create"]')?.addEventListener('click', () => {
      loadModels(modelSelect).then(() => {
        if (!workflowSelect?.value) applyModelDefaults(modelSelect.value);
      });
      loadWorkflows(workflowSelect);
    });

    // Initial model load, then apply defaults once (unless a workflow is chosen).
    loadModels(modelSelect).then(() => {
      if (!workflowSelect?.value) applyModelDefaults(modelSelect?.value || '');
    });

    workflowSelect?.addEventListener('change', () => {
      const isWf = !!workflowSelect.value;
      const note = document.getElementById('genModelHint');
      if (isWf) {
        const wfName = workflowSelect.selectedOptions[0]?.textContent || workflowSelect.value;
        if (note) note.textContent = `Workflow plugin: ${wfName}. Model, sampler and CFG are read from the workflow itself.`;
      } else {
        applyModelDefaults(modelSelect?.value || '');
      }
      // The workflow plugin owns mode compatibility; re-apply to reflect it.
      if (isWf) {
        const modeEl = document.getElementById('genMode');
        if (modeEl) for (const opt of modeEl.options) opt.disabled = false;
      } else {
        applyModelDefaults(modelSelect?.value || '');
      }
    });

    let busy = false;
    function setBusy(value, message = '') {
      busy = value;
      if (button) {
        button.disabled = value;
        button.textContent = value ? '⏳ Generating…' : '✨ Generate';
      }
      if (progressWrap) progressWrap.classList.toggle('on', value);
      if (statusPill) {
        statusPill.textContent = message || (value ? 'Generating…' : 'Ready');
        statusPill.classList.toggle('busy', value);
      }
      if (!value && progressFill) progressFill.style.width = '0%';
    }

    function onProgress(status) {
      if (progressFill) progressFill.style.width = `${status.progress || 0}%`;
      if (status.message && statusPill) statusPill.textContent = status.message;
    }

    button?.addEventListener('click', async () => {
      if (busy) return;
      const prompt = (promptEl?.value || '').trim();
      if (!prompt) { toast('Enter a prompt.', 'warn'); return; }
      const subId = workflowSelect?.value || '';
      const model = modelSelect?.value || '';
      const mode = modeEl?.value || 'img2img';
      const selectedOption = modelSelect?.selectedOptions?.[0];
      if (!subId && selectedOption && model && mode === 'inpaint' && selectedOption.dataset.inpaint !== 'true') {
        toast(`Model '${model}' does not support inpainting.`, 'warn', 6000);
        return;
      }
      if (!subId && selectedOption && model && mode === 'img2img' && selectedOption.dataset.img2img !== 'true') {
        toast(`Model '${model}' does not support img2img. Switch to Generate a new layer.`, 'warn', 6000);
        return;
      }
      const params = collectParams(mode, editor);
      setBusy(true, 'Preparing…');
      try {
        let result;
        if (subId) {
          result = await runSubWorkflow(editor, { subId, prompt, params, mode, onProgress });
        } else if (mode === 'inpaint') {
          result = await generateInpaint(editor, { model, prompt, params, onProgress });
        } else if (mode === 'new') {
          result = await generateNew(editor, { model, prompt, params, onProgress });
        } else {
          result = await generateEdit(editor, { model, prompt, params, onProgress });
        }
        const layerName = subId
          ? 'Workflow result'
          : (mode === 'new' ? 'Generated' : 'AI edit');
        insertImageAsLayer(editor, result.image, layerName);
        window.__setEditorEmpty?.(false);
        window.OIGHideEmptyState?.();
        window.EditorView?.fit();
        const usedSeed = result.job?.seed_used;
        const seedMsg = usedSeed != null ? ` · seed ${usedSeed}` : '';
        toast(`Generated layer added${seedMsg}.`, 'success', 3200);
        // Reflect the used seed back so the user can reproduce the exact run.
        if (usedSeed != null) {
          const seedEl = document.getElementById('genSeed');
          if (seedEl) seedEl.value = usedSeed;
        }
      } catch (error) {
        toast(`Generation failed: ${error.message}`, 'error', 8000);
      } finally {
        setBusy(false);
      }
    });
  }

  AI.bind = bind;
  AI.insertImageAsLayer = insertImageAsLayer;
  window.EditorAI = AI;
})();
