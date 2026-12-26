"""Hugging Face Inference Providers client. The token stays on the server."""
import os
import httpx

URL = "https://router.huggingface.co/v1/chat/completions"
TEXT_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct"]
VISION_MODELS = ["Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"]
SYSTEM = ("You are NOVA AI, a careful university assistant. Use clear steps, state assumptions, "
          "and never claim a tool ran when it did not.")

def chat(prompt, history=None, image_url=None):
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        return "HF_TOKEN is not set. Add it in Vercel → Settings → Environment Variables, then redeploy."
    custom = os.getenv("HF_VISION_MODEL" if image_url else "HF_MODEL", "").strip()
    models = [custom] if custom else (VISION_MODELS if image_url else TEXT_MODELS)
    content = prompt[:20000]
    if image_url:
        content = [{"type": "text", "text": content}, {"type": "image_url", "image_url": {"url": image_url}}]
    messages = [{"role": "system", "content": SYSTEM}, *(history or []), {"role": "user", "content": content}]
    error = "no model tried"
    for model in models:
        try:
            r = httpx.post(URL, headers={"Authorization": f"Bearer {token}"}, timeout=50,
                           json={"model": model, "messages": messages, "max_tokens": 700, "temperature": 0.5})
        except httpx.HTTPError as e:
            return f"Could not reach Hugging Face ({type(e).__name__}). Please retry."
        if r.status_code == 200:
            return r.json()["choices"][0]["message"].get("content") or "Empty response, please retry."
        if r.status_code == 401:
            return "Hugging Face rejected the token. Check HF_TOKEN."
        if r.status_code == 402:
            return "Your Hugging Face inference credits are used up."
        if r.status_code == 403:
            return "The token needs the 'Make calls to Inference Providers' permission."
        error = f"{model}: HTTP {r.status_code} {r.text[:200]}"
    return f"Model request failed. {error}"
