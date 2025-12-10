import tkinter as tk
from tkinter import filedialog, messagebox
from typing import List, Tuple
from ngram_model import NGramModel, normalize_text, tokenize

class PredictiveTextTk:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Predictive Text Generator (Tkinter)")
        self.model = NGramModel(n=3, laplace_k=1.0)
        self.top_k = tk.IntVar(value=5)
        self.n_val = tk.IntVar(value=3)
        self.laplace_k_val = tk.DoubleVar(value=1.0)

        self._build_ui()

    def _build_ui(self):
        # Controls frame
        controls = tk.Frame(self.root)
        controls.pack(fill=tk.X, padx=8, pady=8)

        tk.Label(controls, text="N-gram:").grid(row=0, column=0, sticky="w")
        tk.Spinbox(controls, from_=2, to=4, width=5, textvariable=self.n_val, command=self._apply_params).grid(row=0, column=1, padx=5)

        tk.Label(controls, text="Laplace k:").grid(row=0, column=2, sticky="w", padx=(10,0))
        tk.Spinbox(controls, from_=0.0, to=5.0, increment=0.1, width=6, textvariable=self.laplace_k_val, command=self._apply_params).grid(row=0, column=3, padx=5)

        tk.Label(controls, text="Top-K:").grid(row=0, column=4, sticky="w", padx=(10,0))
        tk.Spinbox(controls, from_=1, to=10, width=5, textvariable=self.top_k, command=self.update_suggestions).grid(row=0, column=5, padx=5)

        tk.Button(controls, text="Load Corpus", command=self.load_corpus).grid(row=0, column=6, padx=8)
        tk.Button(controls, text="Save Model", command=self.save_model).grid(row=0, column=7, padx=8)
        tk.Button(controls, text="Load Model", command=self.load_model).grid(row=0, column=8, padx=8)

        # Text input
        text_frame = tk.Frame(self.root)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        tk.Label(text_frame, text="Type text:").pack(anchor="w")
        self.text_input = tk.Text(text_frame, height=6)
        self.text_input.pack(fill=tk.BOTH, expand=True)
        self.text_input.bind("<KeyRelease>", lambda e: self.update_suggestions())

        # Suggestions
        sugg_frame = tk.Frame(self.root)
        sugg_frame.pack(fill=tk.X, padx=8, pady=8)
        tk.Label(sugg_frame, text="Suggestions:").pack(anchor="w")
        self.sugg_container = tk.Frame(sugg_frame)
        self.sugg_container.pack(fill=tk.X)

        # Boosts
        boost_frame = tk.Frame(self.root)
        boost_frame.pack(fill=tk.X, padx=8, pady=8)
        tk.Label(boost_frame, text="Global Boost:").grid(row=0, column=0, sticky="w")
        self.boost_word = tk.Entry(boost_frame, width=12)
        self.boost_word.grid(row=0, column=1, padx=4)
        tk.Label(boost_frame, text="value:").grid(row=0, column=2, sticky="e")
        self.boost_val = tk.Entry(boost_frame, width=8)
        self.boost_val.grid(row=0, column=3, padx=4)
        tk.Button(boost_frame, text="Add", command=self.add_global_boost).grid(row=0, column=4, padx=6)

        tk.Label(boost_frame, text="Context Boost:").grid(row=1, column=0, sticky="w", pady=(6,0))
        self.ctx_input = tk.Entry(boost_frame, width=20)
        self.ctx_input.grid(row=1, column=1, padx=4, pady=(6,0))
        tk.Label(boost_frame, text="word:").grid(row=1, column=2, sticky="e", pady=(6,0))
        self.ctx_word = tk.Entry(boost_frame, width=12)
        self.ctx_word.grid(row=1, column=3, padx=4, pady=(6,0))
        tk.Label(boost_frame, text="value:").grid(row=1, column=4, sticky="e", pady=(6,0))
        self.ctx_val = tk.Entry(boost_frame, width=8)
        self.ctx_val.grid(row=1, column=5, padx=4, pady=(6,0))
        tk.Button(boost_frame, text="Add", command=self.add_context_boost).grid(row=1, column=6, padx=6, pady=(6,0))

        self.update_suggestions()

    def _apply_params(self):
        try:
            n = int(self.n_val.get())
            k = float(self.laplace_k_val.get())
        except Exception:
            return
        self.model.n = max(2, min(4, n))
        self.model.laplace_k = max(0.0, k)
        self.update_suggestions()

    def _get_text_tokens(self) -> List[str]:
        text = self.text_input.get("1.0", tk.END).strip()
        return tokenize(normalize_text(text))

    def update_suggestions(self):
        # Clear previous buttons
        for child in self.sugg_container.winfo_children():
            child.destroy()
        tokens = self._get_text_tokens()
        try:
            suggestions: List[Tuple[str, float]] = self.model.predict_next_interpolated(tokens, top_k=int(self.top_k.get()))
        except Exception:
            suggestions = []
        if not suggestions:
            tk.Label(self.sugg_container, text="No suggestions. Load a corpus or add boosts.").pack(anchor="w")
            return
        for w, score in suggestions:
            btn = tk.Button(self.sugg_container, text=f"{w} ({score:.3f})", command=lambda word=w: self.append_word(word))
            btn.pack(side=tk.LEFT, padx=4, pady=4)

    def append_word(self, word: str):
        current = self.text_input.get("1.0", tk.END).strip()
        if current:
            current += " " + word
        else:
            current = word
        self.text_input.delete("1.0", tk.END)
        self.text_input.insert("1.0", current)
        self.update_suggestions()

    def add_global_boost(self):
        word = self.boost_word.get().strip().lower()
        val_str = self.boost_val.get().strip()
        if not word or not val_str:
            messagebox.showwarning("Input required", "Enter word and value")
            return
        try:
            val = float(val_str)
        except ValueError:
            messagebox.showerror("Invalid value", "Value must be a number")
            return
        self.model.update_user_dict(global_boosts={word: val})
        messagebox.showinfo("Boost added", f"Boosted '{word}' by {val}")
        self.update_suggestions()

    def add_context_boost(self):
        ctx = normalize_text(self.ctx_input.get().strip())
        word = self.ctx_word.get().strip().lower()
        val_str = self.ctx_val.get().strip()
        if not ctx or not word or not val_str:
            messagebox.showwarning("Input required", "Enter context, word, and value")
            return
        try:
            val = float(val_str)
        except ValueError:
            messagebox.showerror("Invalid value", "Value must be a number")
            return
        self.model.update_user_dict(context_boosts={ctx: {word: val}})
        messagebox.showinfo("Boost added", f"Boosted '{word}' in context '{ctx}' by {val}")
        self.update_suggestions()

    def load_corpus(self):
        path = filedialog.askopenfilename(title="Select Text Corpus", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            self.model.fit([text])
            messagebox.showinfo("Corpus loaded", f"Ingested: {path}")
            self.update_suggestions()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load corpus: {e}")

    def save_model(self):
        path = filedialog.asksaveasfilename(title="Save Model", defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not path:
            return
        try:
            self.model.save_model(path)
            messagebox.showinfo("Saved", f"Model saved to {path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save: {e}")

    def load_model(self):
        path = filedialog.askopenfilename(title="Load Model", filetypes=[("JSON files", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.model.load_model(path)
            messagebox.showinfo("Loaded", f"Model loaded from {path}")
            self.update_suggestions()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load: {e}")


def main():
    root = tk.Tk()
    app = PredictiveTextTk(root)
    root.mainloop()

if __name__ == "__main__":
    main()