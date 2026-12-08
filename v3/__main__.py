"""Командная строка для подготовки и запуска поиска."""
import argparse
import json

from .api import load_emotions, predict
from .search import METHODS, Search, prepare_model, stub


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Скачать закреплённые веса E5 и построить индекс")
    for command in ("query", "stub"):
        cli = commands.add_parser(command)
        cli.add_argument("query")
        cli.add_argument("--top-k", type=int, default=5)
        if command == "query":
            cli.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_model()
            load_emotions()
            print("Веса и индекс доступны локально.")
            return
        if args.command == "stub":
            result = stub(args.query, args.top_k)
        else:
            result = (Search(args.method).predict(args.query, args.top_k) if args.method
                      else predict(args.query, args.top_k))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
