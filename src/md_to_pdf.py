"""Собрать report/otchet_lr3.pdf из Markdown через HTML и Edge."""

import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "report" / "otchet_lr3.md"
HTML = ROOT / "report" / "otchet_lr3.html"
PDF = ROOT / "report" / "otchet_lr3.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
@page { size: A4; margin: 12mm 12mm 14mm 12mm; }
html { font-family: "Times New Roman", Times, serif; font-size: 10.5pt; }
body { line-height: 1.28; color: #111; max-width: 186mm; margin: 0 auto; }
h1 { font-size: 15pt; text-align: center; margin: 0 0 0.25em; }
h2 { font-size: 12pt; margin: 0.7em 0 0.25em; page-break-after: avoid; }
p, li { orphans: 2; widows: 2; }
table { border-collapse: collapse; width: 100%; margin: 0.4em 0 0.7em; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #222; padding: 2pt 4pt; vertical-align: top; }
th { background: #f3f3f3; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.5pt; }
img { max-width: 100%; max-height: 48mm; height: auto; }
"""


def main() -> None:
    body = markdown.markdown(
        MD.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html = (
        "<!DOCTYPE html><html lang=\"ru\"><head><meta charset=\"utf-8\">"
        f"<title>Лабораторная работа 3</title><style>{CSS}</style></head><body>"
        f"{body}</body></html>"
    )
    HTML.write_text(html, encoding="utf-8")
    if PDF.exists():
        PDF.unlink()
    profile = ROOT / "report" / ".edge-pdf-profile"
    profile.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(EDGE),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            f"--print-to-pdf={PDF}",
            HTML.resolve().as_uri(),
        ],
        check=True,
    )
    data = PDF.read_bytes()
    if not data.startswith(b"%PDF"):
        raise SystemExit("Edge не записал PDF")
    pages = data.count(b"/Type /Page")
    print(f"{PDF} ({len(data)} байт, около {pages} страниц)")


if __name__ == "__main__":
    main()
