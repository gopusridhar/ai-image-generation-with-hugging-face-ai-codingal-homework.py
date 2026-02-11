import config
import requests
from typing import Optional

MODELS = getattr(
    config,
    "HF_MODELS",
    ["meta-llama/Llama-3.1-8B-Instruct"],
)


def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> Optional[str]:
    key = getattr(config, "HF_API_KEY", None)
    if not key:
        return "Error: HF_API_KEY missing in config.py"

    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}

    last_err = None
    for m in MODELS:
        try:
            url = f"https://api-inference.huggingface.co/models/{m}"
            payload = {
                "inputs": prompt,
                "parameters": {"temperature": float(temperature), "max_new_tokens": int(max_tokens)},
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            # HF may return different shapes: a dict with 'generated_text' or a list of dicts
            if isinstance(data, dict) and "generated_text" in data:
                return data["generated_text"]
            if isinstance(data, list) and data and isinstance(data[0], dict):
                # try common keys
                for key_name in ("generated_text", "text", "generated_texts"):
                    if key_name in data[0]:
                        return data[0][key_name]
                # some models return a plain string in the first element
                if "generated_text" in data[0]:
                    return data[0]["generated_text"]
            # Fallback: if response is a string
            if isinstance(data, str):
                return data

            # If none of the above, return the raw JSON as a string for debugging
            return str(data)

        except Exception as e:
            last_err = e

    return (
        "Hugging Face model failed.\n"
        f"Tried models: {MODELS}\n"
        "Fix: \n"
        "1. Ensure `HF_API_KEY` is set in `config.py` and has inference access.\n"
        "2. Replace `HF_MODELS` in `config.py` with a served inference model.\n"
        f"Details: {type(last_err).__name__}: {last_err}"
    )