"""
redact.py
=========
Produces a redacted copy of a text given a list of Findings. Redaction
replaces the ORIGINAL raw span (not the normalized value) so formatting
and document layout are preserved.

Two output forms:
    redact_text()  plain text — safe for programmatic re-use, greppable.
    redact_html()  an HTML rendering with the SAME markers, but each one
                   colour-highlighted by confidence tier (red/orange/yellow
                   for HIGH/MEDIUM/LOW) so a reviewer can scan a long
                   document visually or Ctrl+F for a specific tier.
"""

from __future__ import annotations
import html
from typing import List
from .confidence import Finding

CONFIDENCE_COLORS = {
    "HIGH": {"bg": "#5c1a1c", "border": "#e5484d", "text": "#ffd7d8"},
    "MEDIUM": {"bg": "#5c3d14", "border": "#e8b44c", "text": "#ffe4b0"},
    "LOW": {"bg": "#4a4318", "border": "#d6c945", "text": "#f5efb0"},
}


def redact_text(text: str, findings: List[Finding], placeholder_fmt: str = "[REDACTED:{type}]") -> str:
    # Replace from the end backwards so earlier span indices stay valid.
    ordered = sorted(findings, key=lambda f: f.start, reverse=True)
    out = text
    for f in ordered:
        placeholder = placeholder_fmt.format(type=f.id_type)
        out = out[:f.start] + placeholder + out[f.end:]
    return out


def redact_html(text: str, findings: List[Finding], title: str = "Redacted document") -> str:
    """Render `text` as a standalone HTML page with each redaction marker
    colour-highlighted by confidence tier. Markers are searchable plain
    text (e.g. "[REDACTED: AADHAAR - HIGH CONFIDENCE]") so Ctrl+F for
    "HIGH CONFIDENCE" jumps straight to every high-risk finding."""
    return _build_html_page(text, findings, title)


def _build_html_page(text: str, findings: List[Finding], title: str) -> str:
    ordered = sorted(findings, key=lambda f: f.start, reverse=True)
    # Walk findings from the end of the text backwards, escaping each
    # untouched chunk of plain text as we go and splicing in unescaped
    # HTML spans at the (still-valid, since we go end-to-start) offsets.
    result = []
    pos = len(text)
    for f in ordered:
        colors = CONFIDENCE_COLORS.get(f.confidence, CONFIDENCE_COLORS["LOW"])
        label = f"[REDACTED: {f.id_type} \u2013 {f.confidence} CONFIDENCE]"
        chunk = html.escape(text[f.end:pos])
        result.append(chunk)
        span = (
            f'<span class="redaction redaction-{f.confidence}" '
            f'style="background:{colors["bg"]};border:1px solid {colors["border"]};'
            f'color:{colors["text"]};padding:1px 4px;border-radius:3px;" '
            f'title="{html.escape(f.reason)}">{html.escape(label)}</span>'
        )
        result.append(span)
        pos = f.start
    result.append(html.escape(text[:pos]))
    result.reverse()
    body = "".join(result)

    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:18px;'
        f'font-size:13px;color:#8FA3AA;"><span style="width:12px;height:12px;border-radius:3px;'
        f'background:{c["border"]};display:inline-block;"></span>{tier}</span>'
        for tier, c in CONFIDENCE_COLORS.items()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{html.escape(title)}</title>
<style>
  body {{ background:#10161A; color:#EDF2F4; font-family:'IBM Plex Mono',monospace;
          font-size:13.5px; line-height:1.7; padding:32px 40px; white-space:pre-wrap; word-wrap:break-word; }}
  h1 {{ font-family: sans-serif; font-size:18px; margin-bottom:4px; }}
  .subtitle {{ color:#8FA3AA; font-family: sans-serif; font-size:13px; margin-bottom:20px; }}
  .legend {{ margin-bottom:22px; padding-bottom:14px; border-bottom:1px solid #2A363C; }}
  .redaction {{ font-weight:600; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="subtitle">{len(findings)} finding(s) redacted &middot; hover a highlight for details &middot; Ctrl+F "HIGH CONFIDENCE" to jump between the riskiest items</div>
<div class="legend">{legend}</div>
<div class="content">{body}</div>
</body>
</html>"""
