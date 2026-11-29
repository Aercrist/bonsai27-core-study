#!/usr/bin/env python3
"""Put every document of the repository into one HTML file with navigation.

    python3 tools/build_report.py            writes docs/report.html
    python3 tools/build_report.py OUT.html   writes OUT.html

The documents are the README and docs/*.md, in reading order. Each keeps its own headings; a sidebar
lists the documents and their sections. Links between documents become links inside the file, and
links to other files in the repository point at them on GitHub. Nothing is fetched: the file opens
offline. Needs the `markdown` package.
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/Aercrist/bonsai27-core-study/blob/main/"

# (file, id, label in the sidebar), in reading order.
DOCS = [
    ("README.md", "readme", "Overview (README)"),
    ("docs/00_hypotheses.md", "hypotheses", "00 · Hypotheses"),
    ("docs/01_workload.md", "workload", "01 · Workload"),
    ("docs/02_budget.md", "budget", "02 · Budget"),
    ("docs/sources.md", "sources", "Sources"),
    ("docs/note_factsheet.md", "factsheet", "Fact sheet of the note"),
]
BY_PATH = {path: doc_id for path, doc_id, _ in DOCS}


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def resolve(target: str, src: str) -> str | None:
    """Repository path a relative link in document `src` points at, or None for an absolute link."""
    if re.match(r"^[a-z]+:", target) or target.startswith("#"):
        return None
    if not target:
        return None
    return os.path.normpath(os.path.join(os.path.dirname(src), target)).replace(os.sep, "/")


def rewrite_links(body: str, src: str, doc_id: str) -> str:
    def fix(m: re.Match) -> str:
        href = html.unescape(m.group(1))
        if href.startswith("#"):
            return f'href="#{doc_id}-{href[1:]}"'
        path, _, frag = href.partition("#")
        target = resolve(path, src)
        if target is None:
            return m.group(0)
        target = str(Path(target).as_posix())
        if target in BY_PATH:
            return f'href="#{BY_PATH[target]}-{frag}"' if frag else f'href="#{BY_PATH[target]}"'
        return f'href="{REPO}{target}{("#" + frag) if frag else ""}"'
    return re.sub(r'href="([^"]*)"', fix, body)


def render(path: str, doc_id: str):
    text = (ROOT / path).read_text()
    text = re.sub(r"^<!--.*?-->\s*", "", text, flags=re.S)  # the "generated from" comment
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                           extension_configs={"toc": {"permalink": False}})
    body = md.convert(text)
    body = re.sub(r'id="([^"]+)"', lambda m: f'id="{doc_id}-{m.group(1)}"', body)
    body = rewrite_links(body, path, doc_id)
    body = re.sub(r"<table>", '<div class="scroll"><table>', body).replace("</table>", "</table></div>")
    sections = []

    def walk(tokens):
        for t in tokens:
            if t["level"] == 2:
                sections.append((f"{doc_id}-{t['id']}", html.unescape(t["name"])))
            walk(t["children"])
    walk(md.toc_tokens)
    return body, sections


CSS = """
:root{--bg:#f7faf9;--panel:#ffffff;--ink:#14231f;--ink2:#4d6159;--rule:#d8e3df;--accent:#0b7a5a;
--code:#eef3f1;--nav:#eef4f2}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0e1513;--panel:#131c19;
--ink:#e3ece8;--ink2:#9db1a9;--rule:#24332e;--accent:#4fc39c;--code:#1a2522;--nav:#101917}}
:root[data-theme="dark"]{--bg:#0e1513;--panel:#131c19;--ink:#e3ece8;--ink2:#9db1a9;--rule:#24332e;
--accent:#4fc39c;--code:#1a2522;--nav:#101917}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:16px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,
"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
a{color:var(--accent)}
nav{position:fixed;top:0;left:0;bottom:0;width:290px;overflow-y:auto;background:var(--nav);
border-right:1px solid var(--rule);padding:20px 16px 40px;font-size:14px}
nav .title{font-weight:600;font-size:15px;line-height:1.35;margin:0 0 4px}
nav .meta{color:var(--ink2);font-size:12px;margin:0 0 16px}
nav ol{list-style:none;margin:0;padding:0}
nav > ol > li{margin:0 0 10px}
nav > ol > li > a{font-weight:600;color:var(--ink);text-decoration:none}
nav ol ol{margin:4px 0 0 10px;border-left:1px solid var(--rule);padding-left:10px}
nav ol ol a{color:var(--ink2);text-decoration:none;display:block;padding:1px 0}
nav a:hover,nav a.on{color:var(--accent)}
main{margin-left:290px;padding:24px 40px 80px;max-width:1100px}
section.doc{background:var(--panel);border:1px solid var(--rule);border-radius:8px;padding:8px 32px 24px;
margin:0 0 28px}
.docpath{color:var(--ink2);font:12px ui-monospace,SFMono-Regular,Menlo,monospace;margin:18px 0 0}
h1{font-size:28px;line-height:1.2;margin:6px 0 14px}
h2{font-size:21px;margin:30px 0 10px;padding-top:6px;border-top:1px solid var(--rule)}
h3{font-size:17px;margin:22px 0 8px}
code{background:var(--code);padding:1px 5px;border-radius:4px;font:0.88em ui-monospace,SFMono-Regular,
Menlo,monospace}
pre{background:var(--code);padding:12px 14px;border-radius:6px;overflow-x:auto}
pre code{padding:0;background:none}
.scroll{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;font-size:13.5px;min-width:100%}
th,td{border-bottom:1px solid var(--rule);padding:6px 10px;text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;white-space:nowrap}
td[align=right],th[align=right]{text-align:right;font-variant-numeric:tabular-nums}
blockquote{margin:12px 0;padding:2px 16px;border-left:3px solid var(--rule);color:var(--ink2)}
.toggle{position:fixed;top:12px;right:12px;display:none;background:var(--panel);color:var(--ink);
border:1px solid var(--rule);border-radius:6px;padding:6px 10px;font:inherit;font-size:14px}
@media (max-width:900px){nav{position:static;width:auto;border-right:none;border-bottom:1px solid
var(--rule);max-height:none}nav.closed ol{display:none}nav .title{padding-right:120px}.toggle{display:block}main{margin-left:0;
padding:16px 16px 60px}section.doc{padding:4px 16px 16px}}
@media print{nav,.toggle{display:none}main{margin:0;padding:0;max-width:none}section.doc{border:none;
padding:0;break-before:page}.scroll{overflow:visible}table{font-size:10.5px}th{white-space:normal}
tr{break-inside:avoid}a{color:inherit}}
"""

JS = """
const links=[...document.querySelectorAll('nav a[href^="#"]')];
const map=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const obs=new IntersectionObserver(es=>{for(const e of es){if(e.isIntersecting){links.forEach(a=>
a.classList.remove('on'));const a=map.get(e.target.id);if(a)a.classList.add('on');}}},
{rootMargin:'0px 0px -75% 0px'});
document.querySelectorAll('section.doc[id], section.doc h2[id]').forEach(el=>obs.observe(el));
const nav=document.querySelector('nav'),btn=document.querySelector('.toggle');
btn.addEventListener('click',()=>{nav.classList.toggle('closed');btn.textContent=nav.classList.contains(
'closed')?'Contents':'Hide contents';});
if(matchMedia('(max-width:900px)').matches){nav.classList.add('closed');btn.textContent='Contents';}
"""


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/report.html"
    rev = commit()
    nav, parts = [], []
    for path, doc_id, label in DOCS:
        body, sections = render(path, doc_id)
        subs = "".join(f'<li><a href="#{sid}">{html.escape(name)}</a></li>' for sid, name in sections)
        nav.append(f'<li><a href="#{doc_id}">{html.escape(label)}</a>{f"<ol>{subs}</ol>" if subs else ""}</li>')
        parts.append(f'<section class="doc" id="{doc_id}"><p class="docpath">{html.escape(path)}</p>{body}</section>')
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bonsai study report</title><style>{CSS}</style></head><body>
<button class="toggle" type="button">Hide contents</button>
<nav aria-label="Contents"><p class="title">Ternary Bonsai 2.5 27B on purpose-built silicon</p>
<p class="meta">All documents of <a href="https://github.com/Aercrist/bonsai27-core-study">Aercrist/bonsai27-core-study</a>
at {rev}, in one file</p><ol>{''.join(nav)}</ol></nav>
<main>{''.join(parts)}</main><script>{JS}</script></body></html>
"""
    out.write_text(page)
    print(f"wrote {out} ({len(page):,} bytes, {len(DOCS)} documents, commit {rev})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
