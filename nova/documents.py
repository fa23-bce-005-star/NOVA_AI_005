import csv, io, itertools
from pypdf import PdfReader
from docx import Document
from pptx import Presentation

TYPES = (".pdf", ".docx", ".pptx", ".txt", ".md", ".csv")

def extract_text(name, data, limit=18000):
    ext = "." + name.lower().rsplit(".", 1)[-1]
    if ext == ".pdf":
        text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    elif ext == ".docx":
        d = Document(io.BytesIO(data))
        rows = [" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows]
        text = "\n".join([p.text for p in d.paragraphs] + rows)
    elif ext == ".pptx":
        text = "\n".join(s.text for sl in Presentation(io.BytesIO(data)).slides
                         for s in sl.shapes if hasattr(s, "text"))
    elif ext == ".csv":
        reader = csv.reader(io.StringIO(data.decode("utf-8", "replace")))
        text = "\n".join(", ".join(r) for r in itertools.islice(reader, 200))
    else:
        text = data.decode("utf-8", "replace")
    return text.strip()[:limit]
