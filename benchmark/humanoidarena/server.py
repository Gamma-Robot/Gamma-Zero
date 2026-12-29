"""A sequential policy interface for the stock HumanoidArena HTTP client.

Evaluation uses a loopback bridge and one long-lived, local or SSH worker.
The worker never opens a network port. Only explicit 'serve' mode runs HTTP
directly in the inference process.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import threading
import traceback
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from benchmark.humanoidarena.catalog import BY_ENVIRONMENT, ROOT, TASKS, require

MAX_REQUEST = 3_000_000


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


class Service:
    def __init__(self, mode, *, eager, task=None):
        from benchmark.humanoidarena.policy import Policy

        self.policy = Policy(mode, eager=eager)
        self.fixed = task
        self.policy.prepare(task or next(iter(TASKS)))

    def dispatch(self, path, data):
        p = self.policy
        if path == "/health":
            return p.info(), None
        if path == "/prepare":
            key = data["task"]
            require(key in TASKS and self.fixed in (None, key), "Unexpected task")
            info = p.prepare(key)
            return info, {"event": "ready", **info}
        if path == "/reset":
            p.reset(data.get("seed"))
            return {"ok": True}, {
                "event": "reset",
                "episode_seed": p.seed,
                "requested": data.get("seed"),
            }
        if path == "/infer":
            key = BY_ENVIRONMENT[data["task"]]
            if key != p.task:
                require(self.fixed is None and p.call == 0, "Reset before switching tasks")
                seed = p.seed
                p.prepare(key)
                p.reset(seed)
            return p.step(data)
        raise ValueError("Unknown endpoint")


def worker(mode, eager, task):
    # Reserve stdout for one JSON response per request, even when a library prints.
    channel = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    service = Service(mode, eager=eager, task=task)
    for raw in sys.stdin.buffer:
        try:
            path, data = json.loads(raw)
            output, event = service.dispatch(path, data)
            response = {"output": output, "event": event}
        except Exception as exc:
            traceback.print_exc()
            response = {"error": f"{type(exc).__name__}: {exc}"}
        channel.write(encode(response))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, code, data):
        body = encode(data)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlsplit(self.path).path != "/health":
            return self.respond(404, {"error": "Unknown endpoint"})
        self.handle_call("/health", {})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/infer", "/reset", "/prepare"):
            return self.respond(404, {"error": "Unknown endpoint"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= MAX_REQUEST, "Missing or invalid Content-Length")
            data = json.loads(self.rfile.read(size))
            require(isinstance(data, dict), "Request must be a JSON object")
        except (TypeError, ValueError) as exc:
            return self.respond(400, {"error": str(exc)})
        self.handle_call(path, data)

    def handle_call(self, path, data):
        try:
            output, event = self.server.service.dispatch(path, data)
            if event is not None and self.server.journal is not None:
                self.server.journal.write(encode(event))
                self.server.journal.flush()
        except (KeyError, TypeError, ValueError) as exc:
            return self.respond(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            return self.respond(500, {"error": str(exc)})
        self.respond(200, output)


class Endpoint(HTTPServer):
    def __init__(self, address, service, journal=None):
        super().__init__(address, Handler)
        self.service = service
        self.journal = journal

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(30)
        return conn, addr


def serve(args):
    service = Service(args.mode, eager=args.eager, task=args.task)
    with Endpoint(("127.0.0.1", args.port), service) as server:
        print(json.dumps(service.policy.info()), flush=True)
        print(f"Serving on http://127.0.0.1:{server.server_port}", flush=True)
        if args.log:
            with Path(args.log).open("xb") as journal:
                server.journal = journal
                server.serve_forever()
        else:
            server.serve_forever()


def command(args, task):
    cmd = ["./run.sh", "worker", args.mode]
    if task:
        cmd.extend(["--task", task])
    if args.eager:
        cmd.append("--eager")
    if args.policy_gpu is not None:
        cmd.extend(["--policy-gpu", str(args.policy_gpu)])
    if not args.ssh:
        return cmd
    require(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", args.ssh), "Use an SSH alias or user@host"
    )
    require(args.remote_root, "Set --remote-root to the gamma-zero directory on the policy host")
    ssh = ["ssh", "-T", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"]
    if args.ssh_port:
        ssh.extend(["-p", str(args.ssh_port)])
    if args.ssh_config:
        ssh.extend(["-F", str(Path(args.ssh_config).expanduser().resolve(strict=True))])
    return [*ssh, args.ssh, "cd " + shlex.quote(args.remote_root) + " && exec " + shlex.join(cmd)]


class Channel:
    def __init__(self, child):
        self.child = child
        self.lock = threading.Lock()

    def dispatch(self, path, data):
        with self.lock:
            self.child.stdin.write(encode([path, data]))
            self.child.stdin.flush()
            line = self.child.stdout.readline()
        if not line:
            raise RuntimeError(
                "Inference worker closed its stream. Check the policy host and stderr."
            )
        packet = json.loads(line)
        if "error" in packet:
            raise RuntimeError(packet["error"])
        return packet["output"], packet["event"]


@contextmanager
def bridge(args, tasks):
    first = tasks[0] if len(tasks) == 1 else None
    env = os.environ.copy()
    if not args.ssh:
        env.setdefault("GAMMA_ZERO_PYTHON", sys.executable)
    else:
        # System OpenSSH must load its own libcrypto, independent of the simulator.
        for name in ("LD_PRELOAD", "LD_LIBRARY_PATH"):
            env.pop(name, None)
    child = subprocess.Popen(
        command(args, first), cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        with Endpoint(("127.0.0.1", 0), Channel(child)) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield server
            finally:
                server.shutdown()
                thread.join()
    finally:
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        child.stdout.close()
