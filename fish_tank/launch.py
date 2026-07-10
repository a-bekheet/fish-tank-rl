from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any


def _inject_if_missing(args: list[str], option: str, value: str) -> None:
    option_with_equals = option + "="
    has_option = any(
        arg == option or arg.startswith(option_with_equals)
        for arg in args
    )
    if not has_option:
        args.extend([option, value])


@dataclass
class LaunchedProcesses:
    viewer_server: subprocess.Popen[Any] | None = None
    web: subprocess.Popen[Any] | None = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run both the fish-tank Python viewer server and web viewer together."
    )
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
        "--open",
        action="store_true",
        default=False,
        help="Open the browser automatically once services are running.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch fish_tank.viewer_server.",
    )
    parser.add_argument(
        "--npm-command",
        default="npm",
        help="Executable used to launch the npm dev server.",
    )
    parser.add_argument(
        "--open-delay",
        type=float,
        default=0.8,
        help="Delay (seconds) before opening browser when --open is enabled.",
    )
    args, viewer_args = parser.parse_known_args()

    _inject_if_missing(viewer_args, "--host", args.sim_host)
    _inject_if_missing(viewer_args, "--port", str(args.sim_port))

    print(
        "Python viewer endpoint:"
        f" ws://{args.sim_host}:{args.sim_port}"
    )
    print(f"Opening web viewer on: http://{args.viewer_host}:{args.viewer_port}")

    viewer_env = [args.npm_command, "run", "dev", "--", "--host", args.viewer_host, "--port", str(args.viewer_port)]
    python_cmd = [args.python, "-m", "fish_tank.viewer_server", *viewer_args]

    processes = LaunchedProcesses()

    def cleanup() -> None:
        for proc, label in (
            (processes.viewer_server, "viewer-server"),
            (processes.web, "web"),
        ):
            if proc is None or proc.poll() is not None:
                continue
            print(f"Stopping {label}...")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            except (ProcessLookupError, OSError):
                proc.terminate()
            except Exception:
                proc.terminate()

    try:
        processes.viewer_server = subprocess.Popen(python_cmd, start_new_session=True)
        processes.web = subprocess.Popen(viewer_env, start_new_session=True)
        if args.open:
            query = urllib.parse.urlencode(
                {"ws": f"ws://{args.sim_host}:{args.sim_port}"}
            )
            target = f"http://{args.viewer_host}:{args.viewer_port}/?{query}"
            time.sleep(args.open_delay)
            import webbrowser

            webbrowser.open(target)
            print(f"Browser opened to {target}")
        print("Press Ctrl+C to stop both services.")
        while True:
            if processes.web.poll() is not None:
                print(f"Web process exited with code {processes.web.returncode}.")
                raise KeyboardInterrupt
            if processes.viewer_server.poll() is not None:
                print(
                    f"Python viewer server exited with code {processes.viewer_server.returncode}."
                )
                raise KeyboardInterrupt
            time.sleep(0.4)
    except KeyboardInterrupt:
        cleanup()
    except Exception:
        cleanup()
        raise
    finally:
        cleanup()


if __name__ == "__main__":
    main()
