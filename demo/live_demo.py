"""The demo page with XFOIL running live. Start it with live_demo.bat, or: python demo/live_demo.py

A web page cannot start XFOIL. So this small program shows the page at an address that only this computer can reach
(127.0.0.1) and runs XFOIL for the shape on the screen. It needs Python 3.8 or newer and no extra packages.

Every angle follows the rule that made the training labels (scripts/settle_labels.py): solved on its own and in a sweep
from 0 degrees, with a sweep down from 15 degrees if those two disagree.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

HERE = Path(__file__).resolve().parent
ANGLES = range(-5, 16)
REYNOLDS = (300_000, 500_000, 800_000)
TIMEOUT_S = 20
one_shape_at_a_time = Lock()


def find_xfoil():
    for path in (os.environ.get("XFOIL_EXE"), HERE / "xfoil" / "xfoil.exe", shutil.which("xfoil")):
        if path and Path(path).is_file():
            return str(path)
    return None


def solve(exe, points, re, angles):
    """{angle: (C_L, C_D, C_M)} for the angles where one XFOIL run, going through them in order, finds an answer."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        (folder / "af.dat").write_text("airfoil\n" + "".join(f"{x:.6f} {y:.6f}\n" for x, y in points))
        lines = ["PLOP", "G F", "", "LOAD af.dat", "PANE", "OPER", "VPAR", "N 9", "", "ITER 100", f"VISC {re}",
                 "PACC", "polar.txt", "", *[f"ALFA {a}" for a in angles], "PACC", "", "QUIT", ""]
        env = dict(os.environ)
        if "XFOIL_PRELOAD" in env:
            env["LD_PRELOAD"] = env["XFOIL_PRELOAD"]
        try:
            subprocess.run([exe], input="\n".join(lines).encode(), cwd=folder, env=env, capture_output=True, timeout=TIMEOUT_S,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            pass                                    # the angles solved so far are already in the file
        answers = {}
        if (folder / "polar.txt").exists():
            for line in (folder / "polar.txt").read_text().partition("------")[2].splitlines()[1:]:
                try:                                # columns: alpha CL CD CDp CM ...
                    values = [float(v) for v in line.split()[:5]]
                    answers[int(values[0])] = (values[1], values[2], values[4])
                except (IndexError, ValueError):
                    continue
        return answers


def agree(a, b):
    return a is not None and b is not None and abs(a[1] - b[1]) <= 0.05 * min(a[1], b[1])


def settle(alone, swept, down, re):
    """The answer that two ways support and none contradicts with more drag, or None."""
    if agree(alone, swept) or agree(alone, down):
        answer = alone
    elif agree(swept, down):
        answer = swept
    else:
        return None
    if any(w is not None and w[1] > 1.05 * answer[1] for w in (alone, swept, down)):
        return None
    return answer if answer[1] >= 2 * 1.328 / math.sqrt(re) else None


def analyse(exe, points, re):
    """One checked (C_L, C_D, C_M) or None for each of the 21 angles."""
    jobs = [range(0, 16), range(0, -6, -1)] + [[a] for a in ANGLES]
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        up, left, *single = pool.map(lambda angles: solve(exe, points, re, angles), jobs)
    swept = {**left, **up}
    alone = {a: s.get(a) for a, s in zip(ANGLES, single)}
    unsure = any(not agree(alone[a], swept.get(a)) for a in ANGLES)
    down = solve(exe, points, re, ANGLES[::-1]) if unsure else {}
    return [settle(alone[a], swept.get(a), down.get(a), re) for a in ANGLES]


def read_request(raw):
    """Check what the page sent, so that only an outline and a known Reynolds number reach XFOIL."""
    q = json.loads(raw)
    numbers, re = [float(v) for v in q["points"]], int(q["re"])
    if len(numbers) != 402 or not all(math.isfinite(v) and abs(v) < 2 for v in numbers) or re not in REYNOLDS:
        raise ValueError("this is not an airfoil outline with a known Reynolds number")
    return list(zip(numbers[::2], numbers[1::2])), re


class Handler(BaseHTTPRequestHandler):
    page, exe = b"", None

    def reply(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def from_this_page(self):                       # other web sites must not be able to use it
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def do_GET(self):
        ok = self.from_this_page() and self.path == "/"
        self.reply(200 if ok else 404, self.page if ok else b"{}", "text/html" if ok else "application/json")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.from_this_page() or self.path != "/xfoil" or not 0 < size < 50_000:
            return self.reply(404, b"{}")
        try:
            points, re = read_request(self.rfile.read(size))
        except (ValueError, KeyError, TypeError) as error:
            return self.reply(400, json.dumps({"error": str(error)}).encode())
        if not self.exe:
            return self.reply(503, json.dumps({"error": "XFOIL was not found. Put xfoil.exe in the folder demo/xfoil."}).encode())
        with one_shape_at_a_time:
            start = time.time()
            answers = analyse(self.exe, points, re)
        self.reply(200, json.dumps({"answers": answers, "seconds": time.time() - start}).encode())

    def log_message(self, *args):
        pass


def make_server(exe):
    Handler.page, Handler.exe = (HERE / "airfoil_predictor.html").read_bytes(), exe
    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-browser", action="store_true", help="only print the address")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as local:
        xfoil = find_xfoil()
        if xfoil and xfoil.endswith(".exe"):        # a copy on the computer's own disk starts faster than one on Google Drive
            xfoil = shutil.copy(xfoil, local)
        server = make_server(xfoil)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"The page is at {url}")
        print("XFOIL is ready." if xfoil else "XFOIL was not found, so the page will have no XFOIL answers.")
        print("Keep this window open while you use the page. Close it to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
