# NOVA AI
Multi-purpose assistant: deterministic Python tools (math, maze, puzzles) plus Hugging Face models, on FastAPI.

## Run locally
    pip install -r requirements.txt uvicorn
    export HF_TOKEN=your_token      # PowerShell: $env:HF_TOKEN="your_token"
    uvicorn app:app --reload

## Deploy
1. Create a token at https://huggingface.co/settings/tokens (fine-grained, "Make calls to Inference Providers").
2. Push this folder to GitHub.
3. In Vercel: Add New → Project → import the repo.
4. Add environment variable `HF_TOKEN` (and `ACCESS_CODE` to stop strangers using your credits), then Deploy.

Never commit your token. `HF_MODEL` / `HF_VISION_MODEL` override the default models.

## Differences from the Colab notebook
Models run through the Hugging Face API instead of a local GPU; the Gradio UI is replaced by a web page;
OCR for scanned files is not included; uploads are limited to 4 MB. The original is in `notebooks/`.
