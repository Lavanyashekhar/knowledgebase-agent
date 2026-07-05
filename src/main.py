"""
main.py
-------
CLI entrypoint for the KnowledgeBase Agent.

Commands:
    python src/main.py ask "What is the leave policy?"
    python src/main.py chat        (interactive Q&A loop)
"""

import argparse
import sys

from agent import KnowledgeBaseAgent


def print_answer(result: dict):
    print("\n" + "=" * 60)
    print(result["answer"])
    if result["sources"]:
        print("\nSources:", ", ".join(result["sources"]))
    print("=" * 60 + "\n")


def run_ask(args):
    agent = KnowledgeBaseAgent(
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
    )
    result = agent.ask(args.question)
    print_answer(result)


def run_chat(args):
    agent = KnowledgeBaseAgent(
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
    )
    print("KnowledgeBase Agent - interactive mode. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if question.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        if not question:
            continue

        result = agent.ask(question)
        print_answer(result)


def main():
    parser = argparse.ArgumentParser(description="KnowledgeBase Agent CLI")
    parser.add_argument("--persist-dir", default="vector_store")
    parser.add_argument("--embedding-model", default="nomic-embed-text")
    parser.add_argument("--llm-model", default="llama3.2")

    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", type=str)
    ask_parser.set_defaults(func=run_ask)

    chat_parser = subparsers.add_parser("chat", help="Interactive chat loop")
    chat_parser.set_defaults(func=run_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
