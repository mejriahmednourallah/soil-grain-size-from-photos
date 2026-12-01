"""Render the executed notebook to a self-contained HTML page.

No markdown library is installed, so this handles exactly the constructs the report uses: raw HTML blocks,
## headings, paragraphs, bold/italic/inline code, and ordered/unordered lists. Figures are inlined as data
URIs so the page is a single portable file.
"""
import base64
import html
import re

import nbformat

SRC = "/home/ahmednour/Desktop/Kaggle/soil/soil_grain_size_report.ipynb"
OUT = "/home/ahmednour/Desktop/Kaggle/soil/soil_grain_size_report.html"

PAGE_CSS = """
:root { --page:#ffffff; --surface:#ffffff; --ink:#0b0b0b; --muted:#52514e;
        --rule:#e2e1dc; --accent:#eb6834; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
       font:400 16px/1.65 -apple-system, "Segoe UI", Roboto, "DejaVu Sans", sans-serif; }
main { max-width: 880px; margin: 0 auto; padding: 48px 28px 96px; }
h2 { font-size: 22px; margin: 44px 0 10px; border-top:1px solid var(--rule); padding-top:22px; }
p { margin: 0 0 14px; }
li { margin: 4px 0; }
code { background:var(--surface); border:1px solid var(--rule); border-radius:4px;
       padding:1px 5px; font-size:.9em; }
strong { font-weight:650; }
img { max-width:100%; height:auto; display:block; margin:18px 0; }
.stream { background:var(--surface); border:1px solid var(--rule); border-left:3px solid var(--accent);
          border-radius:4px; padding:10px 14px; margin:14px 0; white-space:pre-wrap;
          font:400 13px/1.55 ui-monospace, "DejaVu Sans Mono", monospace; }
.nb-cell { margin: 0 0 8px; }
table.rep { border-collapse:collapse; font-size:14px; margin:14px 0; background:var(--surface); }
table.rep th { text-align:left; border-bottom:2px solid var(--rule); padding:7px 12px;
               color:var(--muted); font-weight:600; }
table.rep td { border-bottom:1px solid var(--rule); padding:6px 12px; }
table.rep td.num { text-align:right; font-variant-numeric:tabular-nums; }
.card { display:inline-block; vertical-align:top; min-width:150px; background:var(--surface);
        border:1px solid var(--rule); border-radius:6px; padding:12px 16px; margin:6px 8px 6px 0; }
footer { margin-top:42px; color:var(--muted); font-size:13px; }
"""


def inline(t):
    t = html.escape(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t


def md_to_html(src):
    out, para, mode = [], [], None
    def flush():
        nonlocal para
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para = []
    for raw in src.splitlines():
        line = raw.rstrip()
        if not line:
            flush()
            if mode in ("ul", "ol"):
                out.append(f"</{mode}>")
                mode = None
            continue
        if line.lstrip().startswith("<"):
            flush()
            if mode:
                out.append(f"</{mode}>"); mode = None
            out.append(line)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            flush()
            if mode:
                out.append(f"</{mode}>"); mode = None
            lvl = min(len(m.group(1)), 4)
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
            continue
        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            flush()
            if mode != "ul":
                if mode:
                    out.append(f"</{mode}>")
                out.append("<ul>"); mode = "ul"
            out.append(f"<li>{inline(m.group(1))}</li>")
            continue
        m = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if m:
            flush()
            if mode != "ol":
                if mode:
                    out.append(f"</{mode}>")
                out.append("<ol>"); mode = "ol"
            out.append(f"<li>{inline(m.group(1))}</li>")
            continue
        para.append(line)
    flush()
    if mode:
        out.append(f"</{mode}>")
    return "\n".join(out)


nb = nbformat.read(SRC, as_version=4)
body = []
for cell in nb.cells:
    if cell.cell_type == "markdown":
        body.append(f'<section class="nb-cell">{md_to_html(cell.source)}</section>')
        continue
    parts = []
    for o in cell.outputs:
        if o.output_type == "stream" and o.name == "stdout":
            parts.append(f'<div class="stream">{html.escape(o.text.rstrip())}</div>')
        elif o.output_type == "display_data":
            if "image/png" in o.data:
                b64 = o.data["image/png"]
                parts.append(f'<img alt="figure" src="data:image/png;base64,{b64}">')
            if "text/html" in o.data:
                parts.append(o.data["text/html"])
    if parts:
        body.append(f'<section class="nb-cell">{"".join(parts)}</section>')

doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Soil grain size from photographs — 31st of 1071</title>
<style>{PAGE_CSS}</style></head>
<body><main>
{"".join(body)}
<footer>Generated from <code>soil_grain_size_report.ipynb</code>, all cells executed.
Private score 11.64900, rank 31 of 1071.</footer>
</main></body></html>"""

with open(OUT, "w") as f:
    f.write(doc)
print("wrote", OUT, f"{len(doc)/1024:.0f} KB, images embedded:", doc.count("data:image/png"))
