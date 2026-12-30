"""Install release artifacts in fresh environments and test their normal entry points."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from secrets import token_urlsafe

ROOT = Path(__file__).resolve().parents[1]


def smoke(wheel: Path, npm_tarball: Path) -> None:
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        raise RuntimeError("npm is required for the package smoke test")
    with tempfile.TemporaryDirectory() as directory:
        workspace = Path(directory)
        env_dir = workspace / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(env_dir)], check=True)
        bin_dir = env_dir / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        cli = bin_dir / ("dibidb.exe" if os.name == "nt" else "dibidb")
        subprocess.run([str(python), "-m", "pip", "install", str(wheel)], cwd=workspace, check=True)
        subprocess.run(
            [str(python), "-c", "from dibidb import VectorDatabase; assert VectorDatabase('test', 2).search([1, 0]) == []"],
            cwd=workspace, check=True,
        )
        subprocess.run([str(cli), "--help"], cwd=workspace, check=True)
        subprocess.run(
            [npm, "install", "--offline", "--ignore-scripts", "--no-audit", "--no-fund",
             "--cache", str(workspace / "npm-cache"), str(npm_tarball)],
            cwd=workspace, check=True,
        )
        client_script = workspace / "smoke_client.mjs"
        shutil.copyfile(ROOT / "scripts/smoke_client.mjs", client_script)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "DIBIDB_API_KEY": token_urlsafe(32), "DIBIDB_TEST_URL": url}
        with subprocess.Popen(
            [str(cli), "--port", str(port), "--data-dir", str(workspace / "data")],
            cwd=workspace, env=env,
        ) as server:
            try:
                for _ in range(100):
                    if server.poll() is not None:
                        raise RuntimeError("DiBiDB server stopped before becoming ready")
                    try:
                        with urllib.request.urlopen(f"{url}/health", timeout=1):
                            break
                    except (urllib.error.URLError, TimeoutError):
                        time.sleep(0.1)
                else:
                    raise RuntimeError("DiBiDB server did not become ready")
                subprocess.run(["node", str(client_script)], cwd=workspace, env=env, check=True)
            finally:
                server.terminate()
                server.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("npm_tarball", type=Path)
    args = parser.parse_args()
    smoke(args.wheel.resolve(strict=True), args.npm_tarball.resolve(strict=True))


if __name__ == "__main__":
    main()
