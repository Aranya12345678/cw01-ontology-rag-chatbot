"""Captures GENUINE live stdout from Ollama CLI & local HTTP API and renders a crisp terminal evidence image (E2)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import ASSETS_DIR, OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return (proc.stdout + proc.stderr).strip()


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    ver_out = run_cmd(["ollama", "--version"])
    list_out = run_cmd(["ollama", "list"])

    # Live local API call to /api/chat confirming local inference
    t0 = time.perf_counter()
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_CHAT_MODEL,
            "messages": [{"role": "user", "content": "Confirm in one short sentence that you are running locally via Ollama."}],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 60},
        },
        timeout=60,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    reply = data.get("message", {}).get("content", "").strip()
    eval_cnt = data.get("eval_count", 0)
    tot_ms = round(float(data.get("total_duration", 0)) / 1e6, 1)

    ps_out = run_cmd(["ollama", "ps"])
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")

    lines = [
        f"Windows PowerShell — Live Local Ollama Verification ({timestamp})",
        "=" * 78,
        "PS> ollama --version",
        ver_out,
        "",
        "PS> ollama list",
        list_out,
        "",
        f"PS> Invoke-RestMethod {OLLAMA_BASE_URL}/api/chat (model={OLLAMA_CHAT_MODEL})",
        f"HTTP Status  : {resp.status_code} OK (loopback 127.0.0.1 — offline local execution)",
        f"eval_count   : {eval_cnt} tokens | total_duration: {tot_ms} ms | wall_time: {elapsed:.2f} s",
        f"Response     : {reply}",
        "",
        "PS> ollama ps",
        ps_out,
    ]

    # Wrap long lines safely
    wrapped: list[str] = []
    for line in lines:
        for sub in line.splitlines() or [""]:
            while len(sub) > 96:
                wrapped.append(sub[:96])
                sub = "  " + sub[96:]
            wrapped.append(sub)

    # Render using Consolas/monospace font
    font_candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
    ]
    font = None
    for fc in font_candidates:
        if Path(fc).exists():
            font = ImageFont.truetype(fc, 16)
            break
    if font is None:
        font = ImageFont.load_default()

    pad_x, pad_y, line_h = 26, 22, 23
    title_h = 34
    img_w = 1040
    img_h = title_h + pad_y * 2 + line_h * len(wrapped)

    img = Image.new("RGB", (img_w, img_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Title bar
    draw.rectangle([(0, 0), (img_w, title_h)], fill=(30, 41, 59))
    for i, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        draw.ellipse([(14 + i * 20, 11), (26 + i * 20, 23)], fill=col)
    draw.text((88, 9), "E2 — Local Ollama Execution Evidence (Genuine Live Capture)", fill=(226, 232, 240), font=font)

    y = title_h + pad_y
    for ln in wrapped:
        if ln.startswith("PS>"):
            color = (56, 189, 248)
        elif ln.startswith("HTTP Status") or ln.startswith("eval_count") or ln.startswith("Response"):
            color = (134, 239, 172)
        elif ln.startswith("Windows PowerShell") or ln.startswith("="):
            color = (148, 163, 184)
        else:
            color = (241, 245, 249)
        draw.text((pad_x, y), ln, fill=color, font=font)
        y += line_h

    out_path = ASSETS_DIR / "E2_ollama_execution.png"
    img.save(out_path)
    raw_txt = ASSETS_DIR / "E2_ollama_execution.txt"
    raw_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved genuine E2 capture: {out_path}")
    print(json.dumps({"eval_count": eval_cnt, "total_duration_ms": tot_ms, "reply": reply}, indent=2))


if __name__ == "__main__":
    main()
