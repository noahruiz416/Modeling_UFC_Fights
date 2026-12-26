import argparse
import json

import uvicorn

from . import experiments, store, update


def main():
    p = argparse.ArgumentParser(prog="ufcdata")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="download the latest data and write data/processed/")
    u = sub.add_parser("update", help="get new fights and odds, score old predictions, predict what's next")
    u.add_argument("--no-download", action="store_true", help="reuse the saved fight files")
    sub.add_parser("experiments", help="score every experiment on the saved data")
    s = sub.add_parser("serve", help="run the API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if args.cmd == "build":
        print(json.dumps(store.build().report, indent=2))
    elif args.cmd == "update":
        update.run(download=not args.no_download)
    elif args.cmd == "experiments":
        cols = ["name", "choose_loss", "choose_acc", "check_loss", "check_acc", "odds_loss", "odds_acc"]
        board = experiments.write(store.load(), store.DATA_DIR / "processed")[0]
        print(board[cols].sort_values("choose_loss").round(4).to_string(index=False))
    else:
        uvicorn.run("ufcdata.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
