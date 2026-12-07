"""Run the API, with optional developer switches (see api/debug.py).

uv run python -m api.serve                 # same as uvicorn api.main:app --reload
uv run python -m api.serve --debug         # --trace + --no-catch
uv run python -m api.serve --trace         # step-by-step request logs in this terminal
uv run python -m api.serve --no-catch      # errors raise with full tracebacks
"""

import argparse
import os

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--debug", action="store_true", help="--trace and --no-catch together")
    ap.add_argument("--trace", action="store_true", help="log every step of every request")
    ap.add_argument(
        "--no-catch", action="store_true", help="don't catch and carry on: raise with traceback"
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-reload", action="store_true", help="don't restart on code changes")
    args = ap.parse_args()

    trace = args.trace or args.debug
    no_catch = args.no_catch or args.debug
    # Environment, not globals: the --reload worker is a new process and reads settings anew.
    if trace:
        os.environ["DEBUG_TRACE"] = "1"
    if no_catch:
        os.environ["DEBUG_RAISE"] = "1"

    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=not args.no_reload,
        reload_dirs=["api"],
        log_level="debug" if trace else "info",
    )


if __name__ == "__main__":
    main()
