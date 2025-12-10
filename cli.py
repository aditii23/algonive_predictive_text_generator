import sys
import argparse
from typing import Optional
from ngram_model import NGramModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predictive Text Generator CLI")
    parser.add_argument("--n", type=int, default=3, help="N-gram order (2-4)")
    parser.add_argument("--laplace-k", type=float, default=1.0, help="Laplace smoothing k")
    parser.add_argument("--top-k", type=int, default=5, help="Number of suggestions to show")
    parser.add_argument("--corpus", type=str, default=None, help="Path to plaintext corpus file to ingest")
    parser.add_argument("--load", type=str, default=None, help="Path to load a saved model JSON")
    parser.add_argument("--save", type=str, default=None, help="Path to save the model after session")
    return parser.parse_args()


def print_help():
    print("\nCommands:")
    print("  /help                                   Show this help")
    print("  /boost <word> <value>                   Add global boost for word")
    print("  /cboost \"<context>\" <word> <value>   Add boost for word within a specific context")
    print("  /save <path>                            Save current model to JSON path")
    print("  /load <path>                            Load model from JSON path")
    print("  /quit                                   Exit the program")


def handle_command(model: NGramModel, cmd: str) -> Optional[bool]:
    tokens = cmd.strip().split()
    if not tokens:
        return None
    name = tokens[0].lower()
    if name == "/help":
        print_help()
        return True
    if name == "/quit" or name == "/exit":
        return False
    if name == "/boost" and len(tokens) >= 3:
        word = tokens[1]
        try:
            val = float(tokens[2])
        except ValueError:
            print("Invalid value. Usage: /boost <word> <value>")
            return True
        model.update_user_dict(global_boosts={word: val})
        print(f"Boosted '{word}' globally by {val}")
        return True
    if name == "/cboost":
        # Expected format: /cboost "context with spaces" word value
        rest = cmd[len("/cboost"):].strip()
        if rest.startswith('"'):
            try:
                closing = rest.index('"', 1)
            except ValueError:
                print("Invalid context string. Use quotes around context.")
                return True
            context = rest[1:closing]
            remaining = rest[closing+1:].strip().split()
            if len(remaining) < 2:
                print("Usage: /cboost \"<context>\" <word> <value>")
                return True
            word = remaining[0]
            try:
                val = float(remaining[1])
            except ValueError:
                print("Invalid value. Usage: /cboost \"<context>\" <word> <value>")
                return True
            model.update_user_dict(context_boosts={context: {word: val}})
            print(f"Boosted '{word}' in context '{context}' by {val}")
            return True
        else:
            print("Usage: /cboost \"<context>\" <word> <value>")
            return True
    if name == "/save" and len(tokens) >= 2:
        path = tokens[1]
        try:
            model.save_model(path)
            print(f"Saved model to {path}")
        except Exception as e:
            print(f"Failed to save model: {e}")
        return True
    if name == "/load" and len(tokens) >= 2:
        path = tokens[1]
        try:
            model.load_model(path)
            print(f"Loaded model from {path}")
        except Exception as e:
            print(f"Failed to load model: {e}")
        return True
    print("Unknown command. Type /help for usage.")
    return True


def main():
    args = parse_args()
    print("Simple Predictive Text CLI")
    print("Type some text and press Enter to see suggestions. Type '/help' for commands. Type '/quit' to exit.")

    model = NGramModel(n=args.n, laplace_k=args.laplace_k)

    # Initialize with corpus/model if provided
    if args.load:
        try:
            model.load_model(args.load)
            print(f"Loaded model from {args.load}")
        except Exception as e:
            print(f"Failed to load model: {e}")
    elif args.corpus:
        try:
            with open(args.corpus, 'r', encoding='utf-8') as f:
                text = f.read()
            model.fit([text])
            print(f"Ingested corpus: {args.corpus}")
        except Exception as e:
            print(f"Failed to ingest corpus: {e}")
    else:
        # Minimal built-in sample for quick start
        sample = "I am going to school. I am going to work. I am going home."
        model.fit([sample])

    try:
        while True:
            try:
                text = input("\nYou> ").strip()
            except EOFError:
                break
            if not text:
                continue
            if text.startswith("/"):
                result = handle_command(model, text)
                if result is False:
                    break
                else:
                    continue
            suggestions = model.suggest_from_text_interpolated(text, top_k=args.top_k)
            if suggestions:
                print("Suggestions:")
                for i, (w, s) in enumerate(suggestions, 1):
                    print(f"  {i}. {w} (score={s:.4f})")
            else:
                print("No suggestions. Try adding boosts in user_dict.json or provide more text.")
    finally:
        if args.save:
            try:
                model.save_model(args.save)
                print(f"Saved model to {args.save}")
            except Exception as e:
                print(f"Failed to save model at exit: {e}")


if __name__ == "__main__":
    sys.exit(main())