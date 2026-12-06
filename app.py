#!/usr/bin/env python3
"""Frost Chat - interface local e leve para FrostWolfAI/Frost-Cyber-Mini-Uncensored-v1.1.

Sem dependencias externas (so biblioteca padrao do Python 3.8+).
Fluxo: baixa o GGUF + chat template do Hugging Face -> inicia o `llama-server`
(llama.cpp) -> serve a UI em http://127.0.0.1:7860 e repassa o chat em streaming.
"""
import argparse
import atexit
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPO = "FrostWolfAI/Frost-Cyber-Mini-Uncensored-v1.1"
GGUF_REPO = REPO + "-GGUF"
HF = "https://huggingface.co"
MAX_BODY = 16 * 1024 * 1024
ALLOWED_ROLES = {"system", "user", "assistant"}
ALLOWED_PARAMS = ("temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "seed")

INSTALL_HINT = (
    "llama-server (llama.cpp) nao encontrado. Instale e rode de novo:\n"
    "  Windows: winget install llama.cpp\n"
    "  macOS:   brew install llama.cpp\n"
    "  Linux:   baixe o release em github.com/ggml-org/llama.cpp/releases e coloque no PATH\n"
    "Ou passe o caminho com --llama-server /caminho/llama-server"
)

state_lock = threading.Lock()
state = {
    "phase": "starting",  # starting | downloading | loading | ready | error
    "message": "Iniciando...",
    "file": "",
    "done": 0,
    "total": 0,
    "log": [],
}
engine_log = collections.deque(maxlen=60)
child = {"proc": None}


def set_state(**kw):
    with state_lock:
        state.update(kw)


def snapshot():
    with state_lock:
        s = dict(state)
    s["log"] = list(engine_log)[-12:]
    return s


# ---------------------------------------------------------------- download
def download(url, dest: Path, label):
    """Download com retomada (Range) e progresso."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "frost-chat/1.0"}
    if have:
        headers["Range"] = f"bytes={have}-"
    set_state(phase="downloading", message=f"Baixando {label}", file=label, done=have, total=0)
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and part.exists():  # ja estava completo
            part.replace(dest)
            return
        raise RuntimeError(f"Falha ao baixar {label}: HTTP {e.code}")
    status = resp.status
    length = int(resp.headers.get("Content-Length") or 0)
    if status != 206:
        have = 0  # servidor ignorou Range: recomeca
    total = have + length
    mode = "ab" if have else "wb"
    done = have
    last = 0.0
    with open(part, mode) as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last > 0.3:
                set_state(done=done, total=total)
                last = now
    if total and done < total:
        raise RuntimeError(f"Download de {label} incompleto ({done}/{total}). Rode de novo para retomar.")
    part.replace(dest)
    set_state(done=done, total=total)


# ---------------------------------------------------------------- engine
def find_llama_server(explicit):
    names = ["llama-server.exe", "llama-server"] if os.name == "nt" else ["llama-server"]
    if explicit:
        p = Path(explicit).expanduser()
        return str(p.resolve()) if p.is_file() else None
    env = os.environ.get("LLAMA_SERVER")
    if env and Path(env).expanduser().is_file():
        return str(Path(env).expanduser().resolve())
    for n in names:
        w = shutil.which(n)
        if w:
            return w
    roots = [APP_DIR / "llama.cpp"]
    if os.name == "nt":  # instalacao via winget: o PATH so atualiza em terminais novos
        la = os.environ.get("LOCALAPPDATA")
        if la:
            winget = Path(la) / "Microsoft" / "WinGet"
            pk = winget / "Packages"
            roots += [winget / "Links"]
            if pk.is_dir():
                roots += [d for d in sorted(pk.iterdir()) if "llama" in d.name.lower()]
    for root in roots:
        if root.is_dir():
            for n in names:
                hit = next(root.rglob(n), None)
                if hit:
                    return str(hit)
    return None


def http_ok(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def pump_output(proc):
    for line in iter(proc.stdout.readline, b""):
        text = line.decode("utf-8", "replace").rstrip()
        if text:
            engine_log.append(text)
    proc.stdout.close()


def start_engine(exe, model, template, ctx, ngl, port, extra):
    base = ["-m", str(model), "--jinja", "--chat-template-file", str(template),
            "-c", str(ctx), "-ngl", str(ngl), "--host", "127.0.0.1", "--port", str(port), "-np", "1"]
    # Flags do card do modelo; builds antigas podem nao conhecer -> tenta de novo sem elas.
    opt = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--reasoning-budget", "8192"]
    for attempt, flags in enumerate((base + opt + extra, base + extra)):
        engine_log.clear()
        set_state(phase="loading", message="Carregando o modelo na memoria..." + (" (modo compativel)" if attempt else ""))
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen([exe] + flags, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
        child["proc"] = proc
        threading.Thread(target=pump_output, args=(proc,), daemon=True).start()
        deadline = time.time() + 900
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            if http_ok(f"http://127.0.0.1:{port}/health"):
                return True
            time.sleep(1)
        else:
            proc.terminate()
        if proc.poll() is None:
            proc.terminate()
    return False


def stop_engine():
    p = child.get("proc")
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()


def bootstrap(args):
    try:
        if args.llama_url:
            set_state(phase="loading", message=f"Conectando em {args.llama_url}...")
            for _ in range(120):
                if http_ok(args.llama_url + "/health") or http_ok(args.llama_url + "/v1/models"):
                    set_state(phase="ready", message="Pronto")
                    return
                time.sleep(1)
            raise RuntimeError(f"Sem resposta de {args.llama_url}")

        exe = find_llama_server(args.llama_server)
        if not exe:
            raise RuntimeError(INSTALL_HINT)

        models = APP_DIR / "models"
        if args.model:
            model = Path(args.model).expanduser()
            if not model.is_file():
                raise RuntimeError(f"Arquivo nao encontrado: {model}")
        else:
            fname = f"Frost-Cyber-Mini-Uncensored-v1.1-{args.quant}.gguf"
            model = models / fname
            download(f"{HF}/{GGUF_REPO}/resolve/main/{fname}", model, fname)
        template = models / "chat_template.jinja"
        download(f"{HF}/{REPO}/resolve/main/chat_template.jinja", template, "chat_template.jinja")

        ok = start_engine(exe, model, template, args.ctx, args.ngl, args.engine_port, args.extra_args)
        if not ok:
            raise RuntimeError("O llama-server nao subiu. Veja o log abaixo (talvez precise atualizar o llama.cpp).")
        set_state(phase="ready", message="Pronto")
    except Exception as e:  # noqa: BLE001
        set_state(phase="error", message=str(e))


# ---------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "FrostChat/1.0"

    def log_message(self, *a):
        pass

    # protecao contra DNS rebinding / CSRF de outros sites
    def _allowed(self):
        host = (self.headers.get("Host") or "").lower()
        if host not in self.server.allowed_hosts:
            return False
        origin = self.headers.get("Origin")
        if origin and origin.lower() not in {f"http://{h}" for h in self.server.allowed_hosts}:
            return False
        return True

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed():
            return self._json(403, {"error": "forbidden"})
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            data = (APP_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/status":
            self._json(200, snapshot())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return self._json(403, {"error": "forbidden"})
        if self.path.split("?", 1)[0] != "/api/chat":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._json(400, {"error": "corpo invalido"})
        try:
            data = json.loads(self.rfile.read(n))
            msgs = [
                {"role": m["role"], "content": str(m["content"])}
                for m in data["messages"]
                if isinstance(m, dict) and m.get("role") in ALLOWED_ROLES
            ]
        except Exception:  # noqa: BLE001
            return self._json(400, {"error": "JSON invalido"})
        if not msgs:
            return self._json(400, {"error": "sem mensagens"})
        if snapshot()["phase"] != "ready":
            return self._json(503, {"error": "O modelo ainda nao esta pronto."})

        payload = {k: data[k] for k in ALLOWED_PARAMS if k in data}
        payload.update(messages=msgs, stream=True, model=self.server.model_name,
                       stream_options={"include_usage": True})
        req = urllib.request.Request(
            self.server.upstream + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            up = urllib.request.urlopen(req, timeout=900)
        except urllib.error.HTTPError as e:
            body = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        except Exception as e:  # noqa: BLE001
            return self._json(502, {"error": f"Motor indisponivel: {e}"})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while True:
                line = up.readline()
                if not line:
                    break
                self.wfile.write(line)
                self.wfile.flush()
        except OSError:
            pass  # cliente fechou (botao Parar): fechar o upstream cancela a geracao
        finally:
            up.close()


def main():
    ap = argparse.ArgumentParser(description="Chat local para Frost-Cyber-Mini-Uncensored-v1.1")
    ap.add_argument("--quant", default="Q8_0", help="quantizacao do GGUF (Q8_0, Q6_K, Q4_K_M, ...). Padrao: Q8_0")
    ap.add_argument("--model", help="usar um .gguf local em vez de baixar")
    ap.add_argument("--ctx", type=int, default=16384, help="contexto em tokens (padrao 16384)")
    ap.add_argument("--ngl", type=int, default=99, help="camadas na GPU (0 = so CPU)")
    ap.add_argument("--port", type=int, default=7860, help="porta da UI")
    ap.add_argument("--engine-port", type=int, default=8081, help="porta interna do llama-server")
    ap.add_argument("--llama-server", help="caminho do binario llama-server")
    ap.add_argument("--llama-url", help="usar um servidor OpenAI-compativel ja rodando (llama-server, Ollama, LM Studio...)")
    ap.add_argument("--model-name", default="frost-cyber-mini", help="campo 'model' enviado ao servidor (util com --llama-url)")
    ap.add_argument("--no-browser", action="store_true", help="nao abrir o navegador")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[], help="args extras para o llama-server (deixe por ultimo)")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_]+", args.quant):
        sys.exit("--quant invalido")
    if args.llama_url:
        args.llama_url = args.llama_url.rstrip("/")

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    srv.allowed_hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    srv.upstream = args.llama_url or f"http://127.0.0.1:{args.engine_port}"
    srv.model_name = args.model_name

    atexit.register(stop_engine)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    threading.Thread(target=bootstrap, args=(args,), daemon=True).start()

    url = f"http://127.0.0.1:{args.port}"
    print(f"Frost Chat em {url}  (Ctrl+C para sair)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_engine()


if __name__ == "__main__":
    main()
