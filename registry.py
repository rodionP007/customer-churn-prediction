import argparse

from src.registry import (
    register_model,
    set_model_alias,
    get_model_version
)


def main():
    parser = argparse.ArgumentParser(
        description="Manage MLflow Model Registry"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    register_parser = subparsers.add_parser("register")
    register_parser.add_argument("model_uri", type=str)

    promote_parser = subparsers.add_parser("promote")
    promote_parser.add_argument("version", type=str)

    subparsers.add_parser("info")

    args = parser.parse_args()


    if args.command == "register":
        version = register_model(args.model_uri)
        print(f"Registered version: {version.version}")
    
    elif args.command == "promote":
        set_model_alias(args.version)
        print(f"Version {args.version} promoted to champion")

    elif args.command == "info":
        version = get_model_version()
        print(f"Model: {version.name}")
        print(f"Version: {version.version}")
        print(f"Status: {version.status}")

if __name__ == "__main__":
    main()
