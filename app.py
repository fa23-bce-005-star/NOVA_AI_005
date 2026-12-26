import base64, hmac, io, json, os, re, tempfile
from pathlib import Path
from urllib.parse import unquote
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from nova import documents, llm, sudoku, tools

app = FastAPI(title="NOVA AI")
ROOT = Path(__file__).parent
IMAGES = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}
MAX_BYTES = 4_000_000  # Vercel request bodies are capped at about 4.5 MB

@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/health")
def health():
    return {"ok": True, "token_configured": bool(os.getenv("HF_TOKEN"))}

def parse_history(raw):
    try:
        return [{"role": m["role"], "content": str(m["content"])[:2000]}
                for m in json.loads(raw)[-8:] if m["role"] in ("user", "assistant")]
    except (ValueError, KeyError, TypeError):
        return []

def reply(answer, tool, image=None):
    return {"answer": answer, "tool": tool, "image": image}

@app.post("/api/chat")
def chat(message: str = Form(""), history: str = Form("[]"), file: UploadFile | None = File(None),
         x_access_code: str = Header("")):
    code = os.getenv("ACCESS_CODE", "")
    if code and not hmac.compare_digest(unquote(x_access_code).encode(), code.encode()):
        raise HTTPException(401, "Wrong access code.")
    text = message.strip()[:6000]
    past = parse_history(history)
    try:
        if file and file.filename:
            data = file.file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "File must be under 4 MB.")
            ext = Path(file.filename).suffix.lower()
            if ext in IMAGES:
                if any(k in text.lower() for k in ("maze", "labyrinth")):
                    with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
                        tmp.write(data); tmp.flush()
                        solved = tools.solve_maze_image(tmp.name)
                    out = io.BytesIO()
                    solved["image"].thumbnail((900, 900))
                    solved["image"].save(out, "PNG")
                    url = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
                    return reply(solved["message"], "OpenCV + BFS", url)
                url = f"data:image/{IMAGES[ext]};base64," + base64.b64encode(data).decode()
                return reply(llm.chat(text or "Describe this image.", past, url), "Vision model")
            if ext not in documents.TYPES:
                raise HTTPException(415, "Unsupported file type.")
            body = documents.extract_text(file.filename, data)
            if not body:
                return reply("No text found. Scanned PDFs are not supported.", "Document")
            task = text or "Summarize with headings and key points."
            return reply(llm.chat(f"{task}\n\nUse this document:\n{body}", past), "Document")
        if not text:
            raise HTTPException(400, "Enter a message or attach a file.")
        if "sudoku" in text.lower():
            digits = [int(d) for d in re.sub(r"(?i)sudoku|solve|[^0-9a-z.]", "", text).replace(".", "0") if d.isdigit()]
            if len(digits) == 81:
                try:
                    solved = sudoku.solve_sudoku([digits[i:i + 9] for i in range(0, 81, 9)])
                except ValueError as e:
                    return reply(str(e), "Sudoku")
                grid = "\n".join(" ".join(map(str, r)) for r in solved) if solved else "No solution."
                return reply(grid, "Sudoku backtracking")
        plan = tools.plan_task(text)
        if plan["tool"] == "maze_text":
            res = tools.solve_maze(tools.parse_maze_text(text))
            grid = "\n".join("".join(map(str, r)) for r in res["visual"])
            return reply(f"{res['message']}\n\n{grid}", "Maze BFS")
        if plan["tool"] != "llm":
            try:
                result = tools.TOOL_REGISTRY[plan["tool"]](plan["args"])
                return reply(str(result["result"]), result["tool"])
            except (ValueError, SyntaxError, TypeError, ArithmeticError):
                pass  # the router misread a sentence, so let the model answer
        return reply(llm.chat(text, past), "Hugging Face")
    except HTTPException:
        raise
    except Exception as e:
        return reply(f"NOVA could not complete this task: {str(e)[:250]}", "Error")
