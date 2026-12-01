"""Cloud lab for YuE2_Studio_Cloudflare.ipynb.

Builds nothing itself: it runs the notebook's own launch_studio() against a
prebuilt bundle, then checks the path a browser takes through the Cloudflare
tunnel - public Host header, page Origin, Vite proxy, authenticated Rust
service. A CPU-only runner is enough because inference is not exercised.

Usage:
    python tests/studio_ui_lab.py --bundle /tmp/bundle --work /tmp/lab \
        --cloudflared /tmp/cloudflared
"""
import argparse
import ast
from http.client import HTTPConnection
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "YuE2_Studio_Cloudflare.ipynb"
PUBLIC_HOST = "lab-test.trycloudflare.com"
URL_PATTERN = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def extract_launch_studio():
    """Return the notebook's launch_studio() definition, exactly as shipped."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = "".join(cells[1]["source"])
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "launch_studio":
            segment = ast.get_source_segment(source, node)
            if segment is not None:
                return segment
    raise SystemExit("FAIL: the notebook has no launch_studio() definition")


def local(port, path, host=None, origin=None, headers=None, method="GET", body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    sent = {"Accept": "*/*"}
    sent.update(headers or {})
    if host:
        sent["Host"] = host
    if origin:
        sent["Origin"] = origin
    payload = None if body is None else json.dumps(body).encode()
    if payload is not None:
        sent["Content-Type"] = "application/json"
    try:
        connection.request(method, path, body=payload, headers=sent)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def expect(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label} {detail}".strip())
    print(f"PASS {label}", flush=True)


def check_public_tunnel(port, cloudflared, work):
    if not cloudflared or not Path(cloudflared).is_file():
        print("SKIP the real Cloudflare tunnel: no cloudflared binary supplied", flush=True)
        return
    log = subprocess.Popen([str(cloudflared), "tunnel", "--url", f"http://127.0.0.1:{port}",
                            "--no-autoupdate"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, bufsize=1)
    found = []
    seen = []
    log_file = open(Path(work) / "cloudflared.log", "w")

    def read():
        for line in log.stdout:
            seen.append(line)
            log_file.write(line)
            log_file.flush()
            match = URL_PATTERN.search(line)
            if match:
                found.append(match.group(0))
                return

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(timeout=90)
    try:
        if not found:
            print("SKIP the real Cloudflare tunnel: it did not announce a URL", flush=True)
            print("".join(seen[-20:]), flush=True)
            return
        url = found[0]
        print(f"Tunnel: {url}", flush=True)
        page = b""
        for attempt in range(15):
            try:
                status, page = fetch(url + "/")
            except Exception as error:
                status = 0
                print(f"  attempt {attempt + 1}: {error}", flush=True)
            if status == 200 and b"<div id=\"root\"" in page:
                break
            time.sleep(2)
        expect("public page is the Studio shell", b"<div id=\"root\"" in page,
               f"(HTTP {status}, {len(page)} bytes)")
        status, payload = 0, b""
        for attempt in range(10):
            status, payload = fetch(url + "/v1/capabilities")
            if status == 200:
                break
            time.sleep(2)
        expect("public /v1/capabilities is accepted", status == 200,
               f"(HTTP {status}: {payload[:400]})")
        expect("public capabilities are JSON", payload.startswith(b"{"),
               payload[:200].decode("utf-8", "replace"))
        status, payload = fetch(url + "/setup/status")
        expect("public /setup/status is accepted", status == 200,
               f"(HTTP {status}: {payload[:400]})")
        status, payload = fetch(url + "/health")
        expect("public /health answers the probe the UI calls liveness",
               status == 200 and b'"status"' in payload,
               f"(HTTP {status}: {payload[:400]})")
    finally:
        log.terminate()
        try:
            log.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.kill()
        log_file.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--cloudflared", default="")
    options = parser.parse_args()
    bundle = Path(options.bundle)
    work = Path(options.work)
    work.mkdir(parents=True, exist_ok=True)
    node = shutil.which("node")
    if not node:
        raise SystemExit("FAIL: node is not on PATH")
    namespace = {"os": __import__("os"), "json": json, "shutil": shutil,
                 "subprocess": subprocess, "time": time,
                 "urllib": __import__("urllib.request")}
    exec(compile(extract_launch_studio(), "<launch_studio>", "exec"), namespace)
    launch = namespace["launch_studio"]
    # Kaggle unzips the runtime dataset with Python's zipfile, which drops the
    # Unix permission bits, so the binaries land as mode 0644 and Popen raises
    # PermissionError. Reproduce that here: the lab must fail unless
    # launch_studio restores the executable bit itself.
    for relative in ("music-server", "yue2-cpp/yue-server"):
        binary = bundle / relative
        if binary.is_file():
            binary.chmod(0o644)
            print(f"Stripped the executable bit from {binary}", flush=True)
    print("Starting the Studio exactly as the notebook does...", flush=True)
    studio = launch(bundle, work / "YuE2-Studio", work / "data", work / "shared",
                    str(Path(node).parent), work)
    try:
        origin = f"https://{PUBLIC_HOST}"
        status, page = local(3791, "/", host=PUBLIC_HOST)
        expect("dev server answers the tunnel Host header", status == 200, f"(HTTP {status})")
        expect("the page is not a Vite host-check refusal", b"Blocked request" not in page,
               page[:300].decode("utf-8", "replace"))
        expect("the page is the Studio shell", b"<div id=\"root\"" in page)

        status, payload = local(3791, "/v1/capabilities", host=PUBLIC_HOST, origin=origin)
        expect("proxied /v1/capabilities with the page Origin", status == 200,
               f"(HTTP {status}: {payload[:400]})")
        expect("capabilities are JSON", payload.startswith(b"{"),
               payload[:200].decode("utf-8", "replace"))

        status, payload = local(3791, "/setup/status", host=PUBLIC_HOST, origin=origin)
        expect("proxied /setup/status with the page Origin", status == 200,
               f"(HTTP {status}: {payload[:400]})")

        status, payload = local(3791, "/engine/options", host=PUBLIC_HOST, origin=origin)
        expect("proxied /engine/options with the page Origin", status == 200,
               f"(HTTP {status}: {payload[:400]})")

        status, payload = local(8791, "/v1/capabilities",
                               headers={"X-Forwarded-For": "203.0.113.7"})
        expect("the service refuses a forwarded call without the key", status == 401,
               f"(HTTP {status}: {payload[:300]})")

        status, payload = local(8791, "/v1/capabilities",
                               headers={"X-Forwarded-For": "203.0.113.7",
                                        "Authorization": f"Bearer {studio['key']}"})
        expect("the service accepts the forwarded call with the key", status == 200,
               f"(HTTP {status}: {payload[:300]})")

        status, payload = local(8791, "/v1/capabilities", origin="https://evil.example")
        expect("the service refuses another site's page", status == 403,
               f"(HTTP {status}: {payload[:300]})")

        check_public_tunnel(3791, options.cloudflared, work)
    finally:
        for process in (studio["ui"], studio["server"]):
            if process.poll() is None:
                process.terminate()
        for process in (studio["ui"], studio["server"]):
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
    print("ALL STUDIO LAB CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
