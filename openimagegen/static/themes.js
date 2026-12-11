
/*
 * OpenImageGen — shared theme engine.
 *
 * A single source of truth for color themes across the Studio (editor.html),
 * the Settings page and the Workflow editor. The three pages historically
 * used three DIFFERENT CSS variable naming schemes, so every palette here is
 * expanded into the union of all three conventions plus a few helper tokens.
 *
 * Behaviour:
 *   - Injects a <style id="oig-theme-style"> into <head> with one
 *     `:root[data-theme="<id>"]` block per palette (wins the cascade).
 *   - Applies the saved theme (localStorage, shared key `oig_theme_v1`).
 *   - If a page already has a `#themeSelect` (workflow editor) it is repopulated
 *     and wired to the shared engine; otherwise a small floating dock is mounted.
 *
 * Exposed API (window.OIGThemes): list(), has(), apply(), applyCurrent(),
 * syncPicker().
 */
(function () {
    'use strict';

    var STORAGE_KEY = 'oig_theme_v1';
    var DEFAULT_DARK = 'aurora-dark';
    var DEFAULT_LIGHT = 'aurora-light';

    /* --------------------------------------------------------------------- *
     * Palettes. Each theme uses six-digit hex colors so the engine can derive
     * alpha-bearing helper tokens (#rrggbb + aa).
     * --------------------------------------------------------------------- */
    var THEMES = [
        {
            id: 'aurora-dark', label: 'Aurora · Dark', dark: true,
            bg: '#090c10', panel: '#11161c', panel2: '#171e26', panel3: '#202934', input: '#0d1218',
            border: '#29333e', borderStrong: '#3a4754',
            text: '#edf2f7', text2: '#9aa7b4', text3: '#647181',
            accent: '#10b981', accent2: '#06b6d4', danger: '#ef4444', warn: '#f59e0b'
        },
        {
            id: 'aurora-light', label: 'Aurora · Light', dark: false,
            bg: '#f4f6f9', panel: '#ffffff', panel2: '#edf1f6', panel3: '#e2e8f0', input: '#ffffff',
            border: '#d7dee8', borderStrong: '#aeb9c7',
            text: '#18212c', text2: '#526172', text3: '#7c8998',
            accent: '#059669', accent2: '#0891b2', danger: '#dc2626', warn: '#d97706'
        },
        {
            id: 'nebula-dark', label: 'Nebula · Dark', dark: true,
            bg: '#0c0914', panel: '#151020', panel2: '#211832', panel3: '#2a2040', input: '#110c1b',
            border: '#372a50', borderStrong: '#554073',
            text: '#f5f2ff', text2: '#b8add0', text3: '#81759b',
            accent: '#a78bfa', accent2: '#22d3ee', danger: '#fb7185', warn: '#fbbf24'
        },
        {
            id: 'nebula-light', label: 'Nebula · Light', dark: false,
            bg: '#f7f5fc', panel: '#ffffff', panel2: '#eee9f8', panel3: '#e4dcf4', input: '#ffffff',
            border: '#dcd3eb', borderStrong: '#b8a9d2',
            text: '#251c35', text2: '#5c4f72', text3: '#8b7fa1',
            accent: '#7c3aed', accent2: '#0891b2', danger: '#e11d48', warn: '#d97706'
        },
        {
            id: 'midnight-dark', label: 'Midnight · Dark', dark: true,
            bg: '#070b16', panel: '#0e1526', panel2: '#131d33', panel3: '#1b2842', input: '#0a1120',
            border: '#1e2c45', borderStrong: '#2e4266',
            text: '#eaf1ff', text2: '#9fb2d4', text3: '#647697',
            accent: '#3b82f6', accent2: '#22d3ee', danger: '#f87171', warn: '#fbbf24'
        },
        {
            id: 'nord-dark', label: 'Nord · Dark', dark: true,
            bg: '#2e3440', panel: '#3b4252', panel2: '#434c5e', panel3: '#4c566a', input: '#2e3440',
            border: '#4c566a', borderStrong: '#616e88',
            text: '#eceff4', text2: '#d8dee9', text3: '#a0aabb',
            accent: '#88c0d0', accent2: '#8fbcbb', danger: '#bf616a', warn: '#ebcb8b'
        },
        {
            id: 'forest-dark', label: 'Forest · Dark', dark: true,
            bg: '#0a1410', panel: '#0f1f17', panel2: '#14291d', panel3: '#1c3626', input: '#0c1810',
            border: '#1f3a29', borderStrong: '#2f5640',
            text: '#e8f5ec', text2: '#a7c9b3', text3: '#6d9480',
            accent: '#22c55e', accent2: '#14b8a6', danger: '#ef4444', warn: '#f59e0b'
        },
        {
            id: 'sunset-dark', label: 'Sunset · Dark', dark: true,
            bg: '#150b0a', panel: '#21110f', panel2: '#2d1814', panel3: '#3d211a', input: '#190d0b',
            border: '#3a211b', borderStrong: '#5a3228',
            text: '#fdeee6', text2: '#d3a99a', text3: '#9a7365',
            accent: '#f97316', accent2: '#f43f5e', danger: '#ef4444', warn: '#fbbf24'
        },
        {
            id: 'rose-dark', label: 'Rose · Dark', dark: true,
            bg: '#150910', panel: '#200e19', panel2: '#2c1423', panel3: '#3d1c31', input: '#190b13',
            border: '#3a1f30', borderStrong: '#5a2f4a',
            text: '#fdeaf3', text2: '#d3a7c1', text3: '#9a7088',
            accent: '#ec4899', accent2: '#a855f7', danger: '#ef4444', warn: '#fbbf24'
        },
        {
            id: 'daylight-light', label: 'Daylight · Warm', dark: false,
            bg: '#faf7f2', panel: '#ffffff', panel2: '#f3ede3', panel3: '#ece3d4', input: '#ffffff',
            border: '#e4d9c7', borderStrong: '#cbbba0',
            text: '#2b241a', text2: '#6b5f4d', text3: '#9a8c78',
            accent: '#b45309', accent2: '#0f766e', danger: '#dc2626', warn: '#d97706'
        },
        {
            id: 'ocean-light', label: 'Ocean · Light', dark: false,
            bg: '#eef6fb', panel: '#ffffff', panel2: '#e3eff7', panel3: '#d6e8f4', input: '#ffffff',
            border: '#c9dfee', borderStrong: '#9fc3da',
            text: '#0c2536', text2: '#3f5d72', text3: '#6b869a',
            accent: '#0284c7', accent2: '#0891b2', danger: '#dc2626', warn: '#d97706'
        }
    ];

    var BY_ID = {};
    THEMES.forEach(function (t) { BY_ID[t.id] = t; });

    /* --------------------------------------------------------------------- *
     * Helpers
     * --------------------------------------------------------------------- */
    function hexAlpha(hex, aa) { return hex + aa; }

    function buildVars(t) {
        var panel3 = t.panel3 || t.panel2;
        var shadow = t.dark ? '0 12px 32px #00000099' : '0 12px 30px #26364a20';
        var shadowSm = t.dark ? '0 4px 14px #00000088' : '0 4px 14px #26364a14';
        return {
            /* workflow editor (short names) */
            '--bg': t.bg,
            '--panel': t.panel,
            '--panel-2': t.panel2,
            '--input': t.input,
            '--border': t.border,
            '--border-strong': t.borderStrong,
            '--text': t.text,
            '--muted': t.text2,
            '--dim': t.text3,
            '--accent': t.accent,
            '--accent-2': t.accent2,
            '--danger': t.danger,
            '--warning': t.warn,
            '--shadow': shadow,
            '--panel-alpha': hexAlpha(t.panel, 'f2'),
            '--hover': t.panel3 || t.panel2,
            '--overlay': hexAlpha(t.bg, 'f5'),
            '--grid': hexAlpha(t.accent, '14'),
            '--toast': hexAlpha(t.panel2, 'f2'),
            /* settings page */
            '--panel-3': panel3,
            '--border-2': t.borderStrong,
            '--text-secondary': t.text2,
            '--text-tertiary': t.text3,
            '--warn': t.warn,
            /* studio editor */
            '--bg-root': t.bg,
            '--bg-secondary': t.panel,
            '--bg-tertiary': t.panel2,
            '--bg-input': t.input,
            '--text-primary': t.text,
            '--accent-soft': hexAlpha(t.accent, '26'),
            '--accent-glow': hexAlpha(t.accent, '55'),
            '--shadow-sm': shadowSm
        };
    }

    function rule(t) {
        var vars = buildVars(t);
        var body = Object.keys(vars)
            .map(function (k) { return k + ':' + vars[k] + ';'; })
            .join('');
        return ':root[data-theme="' + t.id + '"]{color-scheme:' +
            (t.dark ? 'dark' : 'light') + ';' + body + '}';
    }

    function injectStyles() {
        if (document.getElementById('oig-theme-style')) return;
        var style = document.createElement('style');
        style.id = 'oig-theme-style';
        style.textContent =
            THEMES.map(rule).join('\n') +
            '\nbody{transition:background-color .25s ease,color .25s ease;}' +
            '\n.oig-theme-dock{position:fixed;right:14px;bottom:14px;z-index:99999;display:flex;' +
            'align-items:center;gap:8px;padding:8px 10px;border-radius:10px;' +
            'background:var(--panel-alpha,var(--panel,#11161c));border:1px solid var(--border,#29333e);' +
            'box-shadow:0 10px 30px #0007;font:12px/1.2 system-ui,sans-serif;color:var(--text,#edf2f7);}' +
            '\n.oig-theme-dock label{font-weight:600;color:var(--muted,var(--text-secondary,#9aa7b4));}' +
            '\n.oig-theme-dock select{min-height:30px;padding:5px 26px 5px 8px;' +
            'color:var(--text,#edf2f7);background:var(--input,#0d1218);border:1px solid var(--border,#29333e);' +
            'border-radius:7px;font-size:12px;font-weight:600;cursor:pointer;}';
        (document.head || document.documentElement).appendChild(style);
    }

    /* --------------------------------------------------------------------- *
     * State resolution
     * --------------------------------------------------------------------- */
    function has(id) { return Object.prototype.hasOwnProperty.call(BY_ID, id); }

    function readSaved() {
        try {
            var raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || 'null');
            if (has(raw)) return raw;
        } catch (e) { /* ignore malformed storage */ }
        return null;
    }

    function resolveCurrent() {
        var saved = readSaved();
        if (saved) return saved;
        var fromDom = document.documentElement.dataset.theme;
        if (has(fromDom)) return fromDom;
        var prefersLight = window.matchMedia &&
            window.matchMedia('(prefers-color-scheme: light)').matches;
        return prefersLight ? DEFAULT_LIGHT : DEFAULT_DARK;
    }

    /* --------------------------------------------------------------------- *
     * Apply / sync
     * --------------------------------------------------------------------- */
    function apply(id, persist) {
        if (!has(id)) return;
        document.documentElement.dataset.theme = id;
        if (persist !== false) {
            try { localStorage.setItem(STORAGE_KEY, JSON.stringify(id)); } catch (e) { /* ignore */ }
        }
        var pickers = document.querySelectorAll('#themeSelect, #oig-theme-floating');
        for (var i = 0; i < pickers.length; i++) {
            if (pickers[i].value !== id) pickers[i].value = id;
        }
    }

    function applyCurrent(persist) { apply(resolveCurrent(), persist === true); }

    function fillSelect(select) {
        if (!select) return;
        select.innerHTML = '';
        THEMES.forEach(function (t) {
            var opt = document.createElement('option');
            opt.value = t.id;
            opt.textContent = t.label;
            select.appendChild(opt);
        });
        select.value = resolveCurrent();
    }

    function syncPicker(select) { fillSelect(select); }

    /* --------------------------------------------------------------------- *
     * Floating dock for pages without their own picker
     * --------------------------------------------------------------------- */
    function mountDock() {
        if (document.getElementById('oig-theme-dock')) return;
        var dock = document.createElement('div');
        dock.id = 'oig-theme-dock';
        dock.className = 'oig-theme-dock';

        var label = document.createElement('label');
        label.setAttribute('for', 'oig-theme-floating');
        label.textContent = 'Theme';

        var select = document.createElement('select');
        select.id = 'oig-theme-floating';
        select.setAttribute('aria-label', 'Color theme');

        dock.appendChild(label);
        dock.appendChild(select);
        document.body.appendChild(dock);

        fillSelect(select);
        select.addEventListener('change', function () { apply(select.value); });
    }

    /* --------------------------------------------------------------------- *
     * Init — split into an EARLY synchronous phase (runs the moment the script
     * is parsed in <head>, so the palette is injected and data-theme set before
     * the first paint → zero flash) and a LATE phase (wire the picker / dock
     * once the body exists).
     * --------------------------------------------------------------------- */
    function initLate() {
        var nativeSelect = document.getElementById('themeSelect');
        if (nativeSelect) {
            fillSelect(nativeSelect);
            nativeSelect.addEventListener('change', function () { apply(nativeSelect.value); });
        } else if (document.body) {
            mountDock();
        }
    }

    window.OIGThemes = {
        list: function () { return THEMES.slice(); },
        has: has,
        apply: apply,
        applyCurrent: applyCurrent,
        syncPicker: syncPicker
    };

    /* EARLY: inject palette + apply saved theme right away (no flash). */
    injectStyles();
    applyCurrent(false);

    /* [LOLLMS_DEBUG] startup trace — remove once theming is confirmed in-browser. */
    try {
        console.log('[LOLLMS_DEBUG] themes.js loaded; script src =',
            (document.currentScript && document.currentScript.src) || 'unknown',
            '| applied data-theme =', document.documentElement.dataset.theme,
            '| style tag present =', !!document.getElementById('oig-theme-style'),
            '| THEMES count =', THEMES.length);
    } catch (e) { /* ignore */ }

    /* LATE: mount picker UI once the DOM is ready. */
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initLate);
    } else {
        initLate();
    }
})();
