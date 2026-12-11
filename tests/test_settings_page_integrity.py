
"""Guard: the Settings page must ship exactly one model-cache migration UI.

Past refactors duplicated the Runtime migration controls and the
``runModelMigration`` handler across the whole page (4 buttons, 2 handlers,
orphaned code after the IIFE close), which broke the page while the Python
suite stayed green. This test locks the invariants that keep it working.
"""

from __future__ import annotations

import re
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "openimagegen" / "static" / "settings.html").read_text(
    encoding="utf-8"
)

# External includes such as <script src="/static/themes.js"></script> are added
# by the shared theme engine and are not the page's inline logic. Strip them so
# the invariants below keep guarding the single inline IIFE script block.
_INLINE_HTML = re.sub(r"<script\b[^>]*\bsrc=[^>]*>\s*</script>", "", HTML)

# Position of the inline IIFE's closing </script> (external tags removed).
_INLINE_SCRIPT_CLOSE = _INLINE_HTML.find("</script>")


def test_single_migration_controls():
    assert HTML.count('id="migrateTarget"') == 1
    assert HTML.count('id="migrateModelsBtn"') == 1
    assert HTML.count('id="migrateStatus"') == 1


def test_single_migration_handler_and_endpoint():
    assert HTML.count("async function runModelMigration") == 1
    assert HTML.count("/v1/runtime/migrate-models") == 1


def test_single_iife_and_script_close():
    assert HTML.count("})();") == 1
    # Exactly one inline <script> block once external includes are excluded.
    assert _INLINE_HTML.count("<script") == 1
    assert _INLINE_HTML.count("</script>") == 1
    assert HTML.count("</html>") == 1


def test_boot_calls_are_inside_the_iife():
    # The Boot block (and its load calls) must run before the IIFE closes,
    # otherwise the page renders but never fetches its data.
    boot = HTML.find("// ---------- Boot ----------")
    close = HTML.find("})();")
    assert boot != -1 and close != -1
    assert boot < close


def test_button_binding_precedes_script_close():
    binding = HTML.find("addEventListener('click', runModelMigration)")
    close = _INLINE_SCRIPT_CLOSE
    assert binding != -1 and close != -1
    assert binding < close


def test_no_orphaned_duplicate_after_iife():
    # Nothing but whitespace may follow the single IIFE close before </script>.
    close = HTML.find("})();")
    after = HTML[close + len("})();"): HTML.find("</script>")]
    assert after.strip() == "", f"orphaned JS after IIFE close: {after[:200]!r}"
