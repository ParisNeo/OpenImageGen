
'use strict';

/**
 * OpenImageGen first-run onboarding tour.
 *
 * Self-mounting by design: earlier versions bailed out when a hard-coded
 * `#onboardingBtn` was missing, so the tour silently never appeared. This
 * version injects its own launcher (bottom-right "?" pill) on any page, adapts
 * its steps to the current surface, and gracefully degrades when optional UI
 * anchors are absent. It never throws if a referenced element is missing.
 */
(() => {
    const STORAGE_KEY = 'oig_onboarding_completed_v2';
    const AUTO_DELAY_MS = 600;

    /* ---------- page detection ---------- */
    function detectSurface() {
        const path = (location.pathname || '/').toLowerCase();
        if (path.includes('/settings')) return 'settings';
        if (path.includes('/workflow')) return 'workflow';
        if (path === '/' || path.includes('/editor') || path.includes('/studio') || path.includes('/static/editor')) return 'studio';
        return 'general';
    }

    /* ---------- safe helpers ---------- */
    function safeGet(key) { try { return localStorage.getItem(key); } catch { return null; } }
    function safeSet(key, value) { try { localStorage.setItem(key, value); } catch { /* storage disabled */ } }
    function isCompleted() {
        if (new URLSearchParams(location.search).get('tour') === '1') return false;
        return safeGet(STORAGE_KEY) === 'true';
    }
    function markCompleted() { safeSet(STORAGE_KEY, 'true'); }
    function focusEl(id) { const el = document.getElementById(id); if (el && typeof el.focus === 'function') { el.focus(); return true; } return false; }

    /* ---------- step definitions ---------- */
    const SHARED_STEPS = [
        {
            title: 'Generate from a prompt',
            body: 'Describe the subject, style, lighting, and composition. Pick a model, adjust size and steps, then press <strong>Generate</strong> (or <kbd>Ctrl</kbd>+<kbd>Enter</kbd>).',
            callout: 'Local models download on first use — watch the header progress or the <strong>Downloads</strong> panel. Hosted (OpenAI-compatible) models skip local weights.',
        },
        {
            title: 'Configure models & hosted APIs',
            body: 'Open <strong>Settings</strong> to add local models, choose a default, and set defaults for steps, guidance, and size. Hosted image APIs (OpenAI, etc.) live in the <strong>API models</strong> section.',
            callout: 'Provider secrets are read from <em>server environment variables</em> — never paste an API key into the model form. The header API-key field is for OpenImageGen auth only.',
            links: [{ label: 'Open Settings', href: '/settings', primary: true }],
        },
        {
            title: 'Build reusable workflows',
            body: 'The <strong>Workflow</strong> editor wires prompts, models, samplers, LoRAs, and image transforms into a typed graph you can re-run and share.',
            callout: 'Start from a prompt-starter graph, then customize. Use <strong>Back to Studio</strong> to return.',
            links: [
                { label: 'Open Workflow editor', href: '/workflow', primary: true },
                { label: 'Workflow docs', href: '/help/workflows.html' },
            ],
        },
    ];

    const EDITOR_STEPS = [
        {
            title: 'Welcome to the Studio',
            body: 'This is your paint & edit surface. Draw with the tool rail on the left, tweak brush size/opacity/hardness in the options bar, and manage layers on the right.',
            callout: 'Pan with <kbd>Space</kbd>+drag; zoom with the mouse wheel or <kbd>Ctrl</kbd>+<kbd>+</kbd>/<kbd>-</kbd>.',
            action: () => focusEl('brushSize'),
        },
        {
            title: 'Save & reopen projects',
            body: 'Use <strong>Save Project</strong> to store everything (layers, mask, history) locally in your browser, and <strong>Open Project</strong> to resume later. <strong>Export</strong> writes a flat PNG.',
        },
    ];

    function stepsForSurface(surface) {
        if (surface === 'studio') return [...EDITOR_STEPS, ...SHARED_STEPS];
        if (surface === 'settings') return [
            {
                title: 'Settings at a glance',
                body: 'Pick the default model, tune generation defaults, manage auth users, and control where files are written. Changes apply to new jobs.',
            },
            ...SHARED_STEPS.slice(1),
        ];
        if (surface === 'workflow') return [
            {
                title: 'Workflow editor',
                body: 'Drag nodes from the palette, connect their typed ports, and press <strong>Run</strong>. Subworkflows can be nested and reused.',
                callout: 'Use <strong>Back to Studio</strong> to return to painting.',
            },
            ...SHARED_STEPS.slice(2),
        ];
        return SHARED_STEPS;
    }

    /* ---------- styles ---------- */
    function injectStyles() {
        if (document.getElementById('oig-tour-style')) return;
        const style = document.createElement('style');
        style.id = 'oig-tour-style';
        style.textContent = `
            .oig-tour{position:fixed;inset:0;z-index:270;display:flex;align-items:center;justify-content:center;padding:24px;background:#000c;backdrop-filter:blur(7px)}
            .oig-tour[hidden]{display:none}
            .oig-tour-card{width:min(720px,100%);max-height:90vh;overflow:auto;background:var(--bg-secondary,#16181d);color:var(--text-primary,#e7e9ee);border:1px solid var(--border-strong,#33373f);border-radius:16px;box-shadow:0 24px 60px #0009}
            .oig-tour-header{display:flex;align-items:center;justify-content:space-between;padding:20px 24px;border-bottom:1px solid var(--border,#2a2d34)}
            .oig-tour-eyebrow{color:var(--accent,#7aa2ff);font-size:10px;font-weight:750;letter-spacing:.1em;text-transform:uppercase}
            .oig-tour-header h2{margin:4px 0 0;font-size:21px}
            .oig-tour-close{border:0;background:none;color:inherit;font-size:22px;cursor:pointer;line-height:1;padding:4px 8px}
            .oig-tour-body{padding:24px}
            .oig-tour-step{display:none}
            .oig-tour-step.active{display:block;animation:oig-tour-in .2s ease}
            @keyframes oig-tour-in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
            .oig-tour-step h3{font-size:18px;margin:0 0 10px}
            .oig-tour-step p{color:var(--text-secondary,#a7abb6);font-size:13px;line-height:1.65;margin:0 0 12px}
            .oig-tour-callout{padding:13px 15px;margin:14px 0;background:var(--bg-input,#0f1115);border:1px solid var(--border,#2a2d34);border-left:3px solid var(--accent,#7aa2ff);border-radius:7px;color:var(--text-secondary,#a7abb6);font-size:12px;line-height:1.55}
            .oig-tour-callout code{color:var(--accent,#7aa2ff)}
            .oig-tour-links{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}
            .oig-tour-link{display:inline-flex;align-items:center;justify-content:center;padding:8px 13px;border:1px solid var(--border,#2a2d34);border-radius:7px;background:var(--bg-tertiary,#1d2026);color:inherit;font-size:12px;font-weight:650;text-decoration:none;cursor:pointer}
            .oig-tour-link.primary{border-color:var(--accent,#7aa2ff);background:color-mix(in srgb,var(--accent,#7aa2ff) 15%,transparent);color:var(--accent,#7aa2ff)}
            .oig-tour-footer{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:16px 24px;border-top:1px solid var(--border,#2a2d34)}
            .oig-tour-dots{display:flex;gap:7px}
            .oig-tour-dot{width:7px;height:7px;border-radius:50%;background:var(--border-strong,#33373f);cursor:pointer}
            .oig-tour-dot.active{background:var(--accent,#7aa2ff)}
            .oig-tour-nav{display:flex;gap:8px}
            .oig-tour-nav button{min-width:84px}
            .oig-tour-launcher{position:fixed;right:18px;bottom:18px;z-index:200;width:44px;height:44px;border-radius:50%;border:1px solid var(--border-strong,#33373f);background:var(--bg-tertiary,#1d2026);color:var(--text-primary,#e7e9ee);font-size:20px;font-weight:700;cursor:pointer;box-shadow:0 8px 22px #0007;display:flex;align-items:center;justify-content:center}
            .oig-tour-launcher:hover{border-color:var(--accent,#7aa2ff);color:var(--accent,#7aa2ff)}
            @media(max-width:520px){.oig-tour{padding:12px}.oig-tour-header,.oig-tour-body,.oig-tour-footer{padding:16px}.oig-tour-nav button{min-width:66px}.oig-tour-launcher{right:12px;bottom:12px}}
        `;
        document.head.appendChild(style);
    }

    /* ---------- overlay ---------- */
    function buildOverlay(steps) {
        injectStyles();
        const overlay = document.createElement('div');
        overlay.className = 'oig-tour';
        overlay.hidden = true;
        overlay.setAttribute('role', 'dialog');
        overlay.setAttribute('aria-modal', 'true');
        overlay.setAttribute('aria-labelledby', 'oigTourTitle');

        const header = document.createElement('header');
        header.className = 'oig-tour-header';
        header.innerHTML = '<div><div class="oig-tour-eyebrow">OpenImageGen</div><h2 id="oigTourTitle">Guided tour</h2></div>';
        const closeBtn = document.createElement('button');
        closeBtn.className = 'oig-tour-close';
        closeBtn.type = 'button';
        closeBtn.setAttribute('aria-label', 'Close guide');
        closeBtn.textContent = '×';
        header.appendChild(closeBtn);

        const body = document.createElement('div');
        body.className = 'oig-tour-body';
        const stepEls = steps.map((step, index) => {
            const section = document.createElement('section');
            section.className = 'oig-tour-step' + (index === 0 ? ' active' : '');
            const h3 = document.createElement('h3');
            h3.textContent = step.title;
            section.appendChild(h3);
            if (step.body) {
                const p = document.createElement('p');
                p.innerHTML = step.body;
                section.appendChild(p);
            }
            if (step.callout) {
                const callout = document.createElement('div');
                callout.className = 'oig-tour-callout';
                callout.innerHTML = step.callout;
                section.appendChild(callout);
            }
            if (step.links && step.links.length) {
                const links = document.createElement('div');
                links.className = 'oig-tour-links';
                step.links.forEach(link => {
                    const a = document.createElement('a');
                    a.className = 'oig-tour-link' + (link.primary ? ' primary' : '');
                    a.href = link.href;
                    a.textContent = link.label;
                    if (link.href.startsWith('http')) { a.target = '_blank'; a.rel = 'noopener'; }
                    links.appendChild(a);
                });
                section.appendChild(links);
            }
            body.appendChild(section);
            return section;
        });

        const footer = document.createElement('footer');
        footer.className = 'oig-tour-footer';
        const dots = document.createElement('div');
        dots.className = 'oig-tour-dots';
        dots.setAttribute('aria-label', 'Guide progress');
        const dotEls = steps.map((_, index) => {
            const dot = document.createElement('span');
            dot.className = 'oig-tour-dot' + (index === 0 ? ' active' : '');
            dot.setAttribute('role', 'button');
            dot.tabIndex = 0;
            dot.addEventListener('click', () => go(index));
            dots.appendChild(dot);
            return dot;
        });

        const nav = document.createElement('div');
        nav.className = 'oig-tour-nav';
        const backBtn = document.createElement('button');
        backBtn.className = 'oig-tour-link';
        backBtn.type = 'button';
        backBtn.textContent = 'Back';
        backBtn.disabled = true;
        const nextBtn = document.createElement('button');
        nextBtn.className = 'oig-tour-link primary';
        nextBtn.type = 'button';
        nextBtn.textContent = 'Next';
        nav.append(backBtn, nextBtn);
        footer.append(dots, nav);

        const card = document.createElement('section');
        card.className = 'oig-tour-card';
        card.append(header, body, footer);
        overlay.appendChild(card);
        document.body.appendChild(overlay);

        let current = 0;
        let previouslyFocused = null;

        function render() {
            stepEls.forEach((el, i) => el.classList.toggle('active', i === current));
            dotEls.forEach((el, i) => el.classList.toggle('active', i === current));
            backBtn.disabled = current === 0;
            nextBtn.textContent = current === steps.length - 1 ? 'Start creating' : 'Next';
            card.scrollTop = 0;
            const step = steps[current];
            if (step.action) { try { step.action(); } catch { /* optional */ } }
        }
        function go(index) {
            current = Math.max(0, Math.min(steps.length - 1, index));
            render();
        }
        function open() {
            previouslyFocused = document.activeElement;
            current = 0;
            render();
            overlay.hidden = false;
            closeBtn.focus();
        }
        function close(completed = true) {
            overlay.hidden = true;
            if (completed) markCompleted();
            if (previouslyFocused && typeof previouslyFocused.focus === 'function') previouslyFocused.focus();
        }

        closeBtn.addEventListener('click', () => close());
        backBtn.addEventListener('click', () => go(current - 1));
        nextBtn.addEventListener('click', () => {
            if (current === steps.length - 1) {
                close();
                focusEl('prompt');
                return;
            }
            go(current + 1);
        });
        overlay.addEventListener('click', event => { if (event.target === overlay) close(); });
        document.addEventListener('keydown', event => {
            if (overlay.hidden) return;
            if (event.key === 'Escape') close();
            else if (event.key === 'ArrowRight' && current < steps.length - 1) go(current + 1);
            else if (event.key === 'ArrowLeft' && current > 0) go(current - 1);
        });

        return { open, close };
    }

    /* ---------- launcher ---------- */
    function mountLauncher(openTour) {
        // Reuse a page-provided trigger if present, else inject a floating pill.
        const existing = document.getElementById('onboardingBtn');
        if (existing) {
            existing.addEventListener('click', openTour);
            return;
        }
        if (document.getElementById('oigTourLauncher')) return;
        const launcher = document.createElement('button');
        launcher.id = 'oigTourLauncher';
        launcher.className = 'oig-tour-launcher';
        launcher.type = 'button';
        launcher.title = 'Show the guided tour';
        launcher.setAttribute('aria-label', 'Show the guided tour');
        launcher.textContent = '?';
        launcher.addEventListener('click', openTour);
        document.body.appendChild(launcher);
    }

    /* ---------- boot ---------- */
    function boot() {
        const steps = stepsForSurface(detectSurface());
        const tour = buildOverlay(steps);
        mountLauncher(() => tour.open());
        if (!isCompleted()) {
            setTimeout(() => tour.open(), AUTO_DELAY_MS);
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', boot, { once: true });
    } else {
        boot();
    }
})();
