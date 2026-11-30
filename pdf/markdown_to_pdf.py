from pathlib import Path
import markdown
from weasyprint import HTML

source = Path("input.md").resolve()
output = source.with_suffix(".pdf")

markdown_text = source.read_text(encoding="utf-8")

html_body = markdown.markdown(
    markdown_text,
    extensions=[
        "tables",
        "fenced_code",
        "sane_lists",
    ],
)

html = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <style>
    @page {{
      size: A4;
      margin: 18mm;
    }}

    body {{
      font-family: sans-serif;
      font-size: 11pt;
      line-height: 1.45;
    }}

    img {{
      max-width: 100%;
      height: auto;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0;
    }}

    th, td {{
      border: 1px solid #777;
      padding: 6px 8px;
      vertical-align: top;
    }}

    th {{
      background: #eee;
    }}

    tr {{
      page-break-inside: avoid;
    }}

    pre {{
      white-space: pre-wrap;
      background: #f5f5f5;
      padding: 10px;
    }}

    h1, h2, h3 {{
      page-break-after: avoid;
    }}
  </style>
</head>
<body>
{html_body}
</body>
</html>
"""

HTML(
    string=html,
    base_url=str(source.parent),
).write_pdf(output)

print(output)