
'use strict';

// OpenImageGen Editor — Effects panel.
// A small, self-contained floating panel that exposes two editor capabilities
// implemented in editor_core.js:
//   • Per-layer color key (chroma key): pick a color + tolerance that becomes
//     transparent for the ACTIVE layer only.
//   • Deep inpainting: a coarse→fine, multi-pass inpaint run over the painted
//     mask, driven by Editor.deepInpaint().
// The panel injects its own DOM and styling so it needs no markup in editor.html
// beyond this one script include.

(() => {
  const PANEL_ID = 'oig-effects-panel';

  // ---- Style ---------------------------------------------------------------
  function injectStyle() {
    if (document.getElementById(PANEL_ID + '-style')) return;
    const style = document.createElement('style');
    style.id = PANEL_ID + '-style';
    style.textContent = `
      #${PANEL_ID} {
        position: fixed; top: 64px; right: 16px; z-index: 9000;
        width: 260px; background: #141a21; color: #e6edf3;
        border: 1px solid #2a3441; border-radius: 10px;
        font: 12px/1.4 system-ui, sans-serif;
        box-shadow: 0 10px 30px rgba(0,0,0,.45);
        user-select: none;
      }
      #${PANEL_ID} .oigfx-head {
        display: flex; align-items: center; justify-content: space-between;
        padding: 8px 10px; cursor: pointer; font-weight: 600;
        background: #1b2430; border-radius: 10px 10px 0 0;
        border-bottom: 1px solid #2a3441;
      }
      #${PANEL_ID}.oigfx-collapsed .oigfx-body { display: none; }
      #${PANEL_ID} .oigfx-body { padding: 10px; display: grid; gap: 10px; }
      #${PANEL_ID} .oigfx-section { display: grid; gap: 6px; }
      #${PANEL_ID} .oigfx-title {
        font-size: 11px; text-transform: uppercase; letter-spacing: .04em;
        color: #8ea0b5; font-weight: 700;
      }
      #${PANEL_ID} label.oigfx-row {
        display: flex; align-items: center; justify-content: space-between; gap: 8px;
      }
      #${PANEL_ID} input[type="color"] {
        width: 34px; height: 22px; padding: 0; border: 1px solid #2a3441;
        background: #0d1218; border-radius: 5px;
      }
      #${PANEL_ID} input[type="range"] { width: 130px; accent-color: #34d399; }
      #${PANEL_ID} input[type="number"] {
        width: 64px; background: #0d1218; color: #e6edf3;
        border: 1px solid #2a3441; border-radius: 5px; padding: 3px 6px;
      }
      #${PANEL_ID} textarea {
        width: 100%; min-height: 44px; resize: vertical; box-sizing: border-box;
        background: #0d1218; color: #e6edf3; border: 1px solid #2a3441;
        border-radius: 6px; padding: 6px; font: inherit;
      }
      #${PANEL_ID} button {
        background: #223041; color: #e6edf3; border: 1px solid #33465c;
        border-radius: 6px; padding: 6px 8px; cursor: pointer; font: inherit;
      }
      #${PANEL_ID} button:hover { background: #2b3c50; }
      #${PANEL_ID} button.oigfx-primary {
        background: #1f6f4a; border-color: #2c8a5f; font-weight: 600;
      }
      #${PANEL_ID} button.oigfx-primary:hover { background: #25845a; }
      #${PANEL_ID} button:disabled { opacity: .55; cursor: not-allowed; }
      #${PANEL_ID} .oigfx-status {
        font-size: 11px; color: #9fb2c2; min-height: 14px; white-space: pre-wrap;
      }
      #${PANEL_ID} .oigfx-value { color: #34d399; font-variant-numeric: tabular-nums; }
    `;
    document.head.appendChild(style);
  }

  // ---- Helpers -------------------------------------------------------------
  function waitForEditor(timeoutMs = 8000) {
    return new Promise(resolve => {
      const start = Date.now();
      const tick = () => {
        if (window.editor) return resolve(window.editor);
        if (Date.now() - start > timeoutMs) return resolve(null);
        setTimeout(tick, 120);
      };
      tick();
    });
  }

  function findPromptValue(selectors) {
    for (const selector of selectors) {
      const element = document.querySelector(selector);
      if (element && typeof element.value === 'string' && element.value.trim()) {
        return element.value;
      }
    }
    return '';
  }

  function rgbToHex(rgb) {
    const [r, g, b] = rgb;
    return '#' + [r, g, b].map(v => v.toString(16).padStart(2, '0')).join('');
  }

  // ---- Panel construction --------------------------------------------------
  function buildPanel(editor) {
    const panel = document.createElement('div');
    panel.id = PANEL_ID;
    panel.innerHTML = `
      <div class="oigfx-head"><span>🎨 Effects</span><span class="oigfx-caret">▾</span></div>
      <div class="oigfx-body">
        <div class="oigfx-section" data-role="color-key">
          <div class="oigfx-title">Layer color key</div>
          <label class="oigfx-row">Enabled
            <input type="checkbox" data-role="ck-enabled">
          </label>
          <label class="oigfx-row">Key color
            <input type="color" data-role="ck-color" value="#00ff00">
          </label>
          <label class="oigfx-row">Tolerance <span class="oigfx-value" data-role="ck-tol-val">16</span>
            <input type="range" min="0" max="442" step="1" value="16" data-role="ck-tol">
          </label>
          <label class="oigfx-row">Softness <span class="oigfx-value" data-role="ck-soft-val">24</span>
            <input type="range" min="0" max="442" step="1" value="24" data-role="ck-soft">
          </label>
          <button data-role="ck-sample">Use center pixel</button>
        </div>

        <hr style="border:none;border-top:1px solid #2a3441;margin:0">

        <div class="oigfx-section" data-role="deep-inpaint">
          <div class="oigfx-title">Deep inpaint</div>
          <label class="oigfx-row">Passes
            <input type="number" min="1" max="6" step="1" value="3" data-role="di-passes">
          </label>
          <label class="oigfx-row">Base strength <span class="oigfx-value" data-role="di-str-val">0.85</span>
            <input type="range" min="0.05" max="1" step="0.05" value="0.85" data-role="di-str">
          </label>
          <label class="oigfx-row">Max mask grow <span class="oigfx-value" data-role="di-grow-val">32</span>
            <input type="range" min="0" max="128" step="4" value="32" data-role="di-grow">
          </label>
          <textarea data-role="di-prompt" placeholder="Prompt (optional)…"></textarea>
          <button class="oigfx-primary" data-role="di-run">Deep inpaint</button>
          <div class="oigfx-status" data-role="di-status"></div>
        </div>
      </div>
    `;
    document.body.appendChild(panel);

    const q = role => panel.querySelector(`[data-role="${role}"]`);

    // Collapse/expand.
    panel.querySelector('.oigfx-head').addEventListener('click', () => {
      panel.classList.toggle('oigfx-collapsed');
      panel.querySelector('.oigfx-caret').textContent =
        panel.classList.contains('oigfx-collapsed') ? '▸' : '▾';
    });

    // ---- Color key wiring --------------------------------------------------
    const ckEnabled = q('ck-enabled');
    const ckColor = q('ck-color');
    const ckTol = q('ck-tol');
    const ckSoft = q('ck-soft');
    const ckTolVal = q('ck-tol-val');
    const ckSoftVal = q('ck-soft-val');

    function loadColorKeyIntoPanel() {
      const layer = editor.active;
      const ck = (layer && layer.colorKey) || { enabled: false, color: [0, 255, 0], tolerance: 16, softness: 24 };
      ckEnabled.checked = !!ck.enabled;
      ckColor.value = rgbToHex(ck.color);
      ckTol.value = ck.tolerance;
      ckSoft.value = ck.softness;
      ckTolVal.textContent = ck.tolerance;
      ckSoftVal.textContent = ck.softness;
    }

    function applyColorKey() {
      if (!editor.active) return;
      editor.setActiveColorKey({
        enabled: ckEnabled.checked,
        color: ckColor.value,
        tolerance: Number(ckTol.value),
        softness: Number(ckSoft.value),
      });
    }

    ckEnabled.addEventListener('change', applyColorKey);
    ckColor.addEventListener('input', applyColorKey);
    ckTol.addEventListener('input', () => { ckTolVal.textContent = ckTol.value; applyColorKey(); });
    ckSoft.addEventListener('input', () => { ckSoftVal.textContent = ckSoft.value; applyColorKey(); });

    q('ck-sample').addEventListener('click', () => {
      const layer = editor.active;
      if (!layer) return;
      try {
        const cx = Math.floor(layer.width / 2);
        const cy = Math.floor(layer.height / 2);
        const pixel = layer.ctx.getImageData(cx, cy, 1, 1).data;
        ckColor.value = rgbToHex([pixel[0], pixel[1], pixel[2]]);
        applyColorKey();
      } catch {
        /* tainted canvas — ignore */
      }
    });

    // Reflect the active layer's color key whenever the selection changes.
    editor.on('selection', loadColorKeyIntoPanel);
    editor.on('change', loadColorKeyIntoPanel);
    loadColorKeyIntoPanel();

    // ---- Deep inpaint wiring ----------------------------------------------
    const diPasses = q('di-passes');
    const diStr = q('di-str');
    const diStrVal = q('di-str-val');
    const diGrow = q('di-grow');
    const diGrowVal = q('di-grow-val');
    const diPrompt = q('di-prompt');
    const diRun = q('di-run');
    const diStatus = q('di-status');

    diStr.addEventListener('input', () => { diStrVal.textContent = diStr.value; });
    diGrow.addEventListener('input', () => { diGrowVal.textContent = diGrow.value; });

    diRun.addEventListener('click', async () => {
      if (!editor.hasMask()) {
        diStatus.textContent = 'Paint a mask first.';
        return;
      }
      diRun.disabled = true;
      diStatus.textContent = 'Starting…';
      try {
        const prompt = (diPrompt.value || '').trim()
          || findPromptValue(['#prompt-input', '#prompt', 'textarea[name="prompt"]', '.prompt-input textarea', 'textarea']);
        await editor.deepInpaint({
          prompt,
          passes: Number(diPasses.value),
          baseStrength: Number(diStr.value),
          maxGrow: Number(diGrow.value),
          onProgress: ({ pass, passes, progress, message }) => {
            diStatus.textContent = `Pass ${pass}/${passes} · ${progress}%${message ? ' · ' + message : ''}`;
          },
        });
        diStatus.textContent = 'Done — result added as a new layer.';
      } catch (error) {
        diStatus.textContent = 'Failed: ' + (error && error.message ? error.message : String(error));
      } finally {
        diRun.disabled = false;
      }
    });
  }

  // ---- Bootstrap -----------------------------------------------------------
  async function main() {
    injectStyle();
    const editor = await waitForEditor();
    if (!editor) return; // Editor never initialized; silently do nothing.
    if (document.getElementById(PANEL_ID)) return;
    buildPanel(editor);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', main);
  } else {
    main();
  }
})();
