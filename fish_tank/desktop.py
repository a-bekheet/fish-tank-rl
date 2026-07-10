from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser
from urllib.request import urlopen


def _inject_if_missing(args: list[str], option: str, value: str) -> None:
    option_with_equals = option + "="
    has_option = any(arg == option or arg.startswith(option_with_equals) for arg in args)
    if not has_option:
        args.extend([option, value])


def _build_launch_command(
    python_executable: str,
    viewer_args: list[str],
    *,
    sim_host: str,
    sim_port: int,
    viewer_host: str,
    viewer_port: int,
) -> list[str]:
    return [
        python_executable,
        "-m",
        "fish_tank.launch",
        "--sim-host",
        sim_host,
        "--sim-port",
        str(sim_port),
        "--viewer-host",
        viewer_host,
        "--viewer-port",
        str(viewer_port),
        *viewer_args,
    ]


def _wait_for_service(url: str, timeout_seconds: float = 8.0) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=0.3) as response:
                return 200 <= response.status < 300
        except Exception:
            time.sleep(0.1)
    return False


def _run_in_webview(url: str, title: str) -> None:
    try:
        import webview
    except Exception as error:
        raise ImportError("pywebview is required for desktop mode") from error
    webview.create_window(title, url, width=1440, height=900, min_size=(1024, 720))
    webview.start(gui="cocoa")


def _terminate_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGINT)
    except (ProcessLookupError, OSError):
        process.terminate()
    try:
        process.wait(timeout=3.0)
    except Exception:
        process.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch fish_tank as a desktop window.")
    parser.add_argument(
        "--sim-host",
        default="127.0.0.1",
        help="Address where the Python websocket server should bind.",
    )
    parser.add_argument(
        "--sim-port",
        type=int,
        default=8765,
        help="Port where the Python websocket server should bind.",
    )
    parser.add_argument(
        "--viewer-host",
        default="127.0.0.1",
        help="Address where the web viewer should bind.",
    )
    parser.add_argument(
        "--viewer-port",
        type=int,
        default=5173,
        help="Port where the web viewer should bind.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used for the simulation server.",
    )
    parser.add_argument(
        "--title", default="Fish Tank RL", help="Window title in desktop mode."
    )
    parser.add_argument(
        "--open-external",
        action="store_true",
        help="Open the simulator URL in the default browser instead of embedded webview.",
    )
    args, viewer_args = parser.parse_known_args()

    _inject_if_missing(viewer_args, "--host", args.sim_host)
    _inject_if_missing(viewer_args, "--port", str(args.sim_port))

    launch_command = _build_launch_command(
        args.python,
        list(viewer_args),
        sim_host=args.sim_host,
        sim_port=args.sim_port,
        viewer_host=args.viewer_host,
        viewer_port=args.viewer_port,
    )
    url = f"http://{args.viewer_host}:{args.viewer_port}/?ws=ws://{args.sim_host}:{args.sim_port}"

    process = subprocess.Popen(launch_command, start_new_session=True)
    try:
        if not _wait_for_service(f"http://{args.viewer_host}:{args.viewer_port}"):
            print("Timed out waiting for the local preview server to start.")
        if args.open_external:
            webbrowser.open(url)
            print("Opened external simulator URL:", url)
            process.wait()
            return
        try:
            _run_in_webview(url, args.title)
        except ImportError:
            print("pywebview is missing. Falling back to external browser URL:")
            print(f"  {url}")
            webbrowser.open(url)
            process.wait()
    finally:
        _terminate_tree(process)


if __name__ == "__main__":
    main()
