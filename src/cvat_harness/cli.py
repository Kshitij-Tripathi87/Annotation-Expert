from __future__ import annotations

import argparse
import os


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the synthetic end-to-end demo")
    d.add_argument("--config")
    s = sub.add_parser("serve", help="run the REST service")
    s.add_argument("--config", help="organization YAML (defaults to the bundled example)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        from .demo import run_demo
        run_demo(a.config)
    elif a.cmd == "serve":
        import uvicorn
        if a.config:
            os.environ["HARNESS_CONFIG"] = a.config
        from .api import create_app
        uvicorn.run(create_app(), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
