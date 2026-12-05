"""Shared Markdown-to-HTML renderer for the offline manual."""

from __future__ import annotations

import html
import re
from typing import Any

import markdown

from .config import SETTING_DESCRIPTIONS, SETTING_MAP

STYLE = """
body { background: #15191F; color: #DCE2EC; font-family: Helvetica, Arial, sans-serif;
       font-size: 15px; line-height: 1.6; margin: 0; }
.article { background: #1F252E; border: 1px solid #455061; margin: 16px; padding: 28px; }
.eyebrow { color: #C99572; font-size: 11px; font-weight: bold; letter-spacing: 2px; }
h1 { color: #F2EFEA; font-size: 28px; line-height: 1.2; margin: 12px 0 22px; }
h2 { color: #E0B495; font-size: 22px; margin: 36px 0 16px;
     padding-top: 18px; border-top: 1px solid #455061; }
h3 { color: #F2EFEA; font-size: 18px; margin: 24px 0 10px; }
p { margin: 12px 0; }
a { color: #D6A685; text-decoration: underline; }
ul, ol { padding-left: 26px; margin: 14px 0; }
li { margin: 8px 0; }
table { width: 100%; border-collapse: collapse; margin: 20px 0; font-size: 13px; }
th { background: #323B47; color: #F2EFEA; text-align: left; font-weight: bold; }
th, td { padding: 12px; border: 1px solid #455061; vertical-align: top; }
tr:nth-child(even) { background: #272E38; }
tr.setting-focus td { background: #3D252E; border-color: #C99572; color: #FFFFFF; }
code { font-family: Courier, monospace; font-size: 12px; background: #2C3440; color: #F2EFEA; }
pre { background: #15191F; border: 1px solid #455061; border-left: 3px solid #C99572; padding: 16px;
      white-space: pre-wrap; font-size: 12px; color: #E6EBF2; }
blockquote { background: #272E38; border-left: 4px solid #C99572;
             margin: 20px 0; padding: 12px 18px; color: #DCE2EC; }
hr { border: 0; border-top: 1px solid #455061; margin: 28px 0; }
"""


def render_tutorial(
    source: str,
) -> tuple[str, list[tuple[int, str, str]], dict[str, str]]:
    converter = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"])
    content = converter.convert(source)
    headings: list[tuple[int, str, str]] = []

    def collect(tokens: list[dict[str, Any]]) -> None:
        for token in tokens:
            headings.append(
                (token["level"], html.unescape(token["name"]), token["id"])
            )
            collect(token["children"])

    collect(converter.toc_tokens)
    settings: dict[str, str] = {}

    def anchor(match: re.Match[str]) -> str:
        field = html.unescape(match[1])
        target = "setting-" + field.replace(".", "-").replace("_", "-")
        settings[field] = target
        return f'<tr id="{target}"><td><code>{match[1]}</code>'

    start = content.find('<h2 id="settings-explained">')
    if start >= 0:
        end = content.find("<h2 ", start + 1)
        end = len(content) if end < 0 else end
        section = re.sub(r"<tr>\s*<td><code>([a-z][a-z0-9_.]*)</code>", anchor, content[start:end])
        missing_rows: list[str] = []
        for field in SETTING_MAP:
            if field not in settings:
                target = "setting-" + field.replace(".", "-").replace("_", "-")
                settings[field] = target
                desc = html.escape(SETTING_DESCRIPTIONS.get(field, "Configuration setting."))
                missing_rows.append(
                    f'<tr id="{target}"><td><code>{html.escape(field)}</code></td>'
                    f"<td>{desc}</td></tr>"
                )
        if missing_rows:
            section += (
                "<table><thead><tr><th>Setting</th><th>Meaning</th></tr></thead>"
                f"<tbody>{''.join(missing_rows)}</tbody></table>"
            )
        content = content[:start] + section + content[end:]
    page = (
        '<!DOCTYPE html><html><head><meta charset="utf-8" />'
        f'<title>Tango Posture Manual</title><style>{STYLE}</style></head><body>'
        '<div class="article"><div class="eyebrow">TANGO POSTURE / LEARN &amp; PRACTISE</div>'
        f"{content}</div></body></html>"
    )
    return page, headings, settings
