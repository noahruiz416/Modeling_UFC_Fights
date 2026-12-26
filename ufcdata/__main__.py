import argparse
import json

import uvicorn

from . import export, store


def main():
    p = argparse.ArgumentParser(prog="ufcdata")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="download the latest data and write data/processed/")
    sub.add_parser("app", help="rebuild, then write the web app's data into app/")
    s = sub.add_parser("serve", help="run the API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if args.cmd == "build":
        print(json.dumps(store.build().report, indent=2))
    elif args.cmd == "app":
        export.write(store.build())
    else:
        uvicorn.run("ufcdata.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
