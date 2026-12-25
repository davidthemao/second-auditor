"""Starts llama-server for one model file and waits until it answers. $RESEARCH_LLAMA_DIR and $RESEARCH_MODEL_DIR name the folders of the program and of the model files."""
import hashlib
import os
import pathlib
import subprocess
import time

import requests

PORT = 8080
URL = f"http://127.0.0.1:{PORT}"
CHECKED = set()


def folder(name, default):
    return pathlib.Path(os.environ.get(name, default))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for piece in iter(lambda: fh.read(1 << 22), b""):
            h.update(piece)
    return h.hexdigest()


def answers():
    try:
        return requests.get(URL + "/health", timeout=3).json().get("status") == "ok"
    except (requests.RequestException, ValueError):
        return False


def start(model, slots, card=True, off=(), wait=900):
    """model: its entry in models.json. The file is checked against its SHA-256 when it is first used. card: on the graphics card with all layers, or on the processor alone.
    off: parts of the card's faster and coarser arithmetic that are switched off."""
    path = folder("RESEARCH_MODEL_DIR", "models") / model["file"]
    assert path in CHECKED or sha256(path) == model["sha256"], "this is another file"
    CHECKED.add(path)
    assert not answers(), "an old server is still running"
    layers, place = ("99", []) if card else ("0", ["-dev", "none"])
    args = [str(folder("RESEARCH_LLAMA_DIR", "llama") / "llama-server.exe"), "-m", str(path), "-ngl", layers, "-c", str(512 * slots), "--host", "127.0.0.1", "--port", str(PORT),
            "-t", "8", "--parallel", str(slots), "--no-webui", "--cache-ram", "0", *model.get("server", []), *place]  # without "--cache-ram 0" the server keeps up to 8 GB of old prompts
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ | {x: "1" for x in off})
    end = time.time() + wait
    while time.time() < end and proc.poll() is None:
        if answers():
            return proc
        time.sleep(2)
    stop(proc)
    raise RuntimeError(f"the server did not start: {model['file']}")


def stop(proc):
    proc.kill()
    proc.wait(timeout=30)
    time.sleep(2)
