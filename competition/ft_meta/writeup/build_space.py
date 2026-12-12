"""Render WRITEUP.md to space/index.html for a static Hugging Face Space.

    uv run --no-project --with markdown python competition/ft_meta/writeup/build_space.py
"""

from pathlib import Path

import markdown

HERE = Path(__file__).parent
STYLE = """body{max-width:52rem;margin:2rem auto;padding:0 1rem;font:16px/1.55 system-ui,sans-serif;color:#1d1d1f}
table{border-collapse:collapse;margin:1rem 0;font-size:.92em}th,td{border:1px solid #ccc;padding:.3rem .55rem;text-align:left}
th{background:#f3f3f3}code{background:#f3f3f3;padding:0 .2rem;border-radius:3px}pre{background:#f6f6f6;padding:.8rem;overflow-x:auto}"""


def main() -> None:
    body = markdown.markdown((HERE / "WRITEUP.md").read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    html = f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>Glimmer-Triton-30B</title><style>{STYLE}</style></head>\n<body>\n{body}\n</body></html>\n'
    (HERE / "space" / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {HERE / 'space' / 'index.html'} ({len(html)} bytes)")


if __name__ == "__main__":
    main()
