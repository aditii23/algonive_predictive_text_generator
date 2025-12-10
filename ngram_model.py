import re
import json
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Set

# Optional NLTK import; fallback to regex tokenization if unavailable
try:
    import nltk  # type: ignore
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        # Attempt to download quietly; ignore failures
        try:
            nltk.download('punkt', quiet=True)
        except Exception:
            pass
    USE_NLTK = True
except Exception:
    nltk = None
    USE_NLTK = False


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def simple_tokenize(text: str) -> List[str]:
    """A simple regex-based tokenizer splitting on word characters.
    Keeps only alphanumeric word tokens; strips punctuation.
    """
    return re.findall(r"[a-zA-Z0-9]+", text)


def tokenize(text: str) -> List[str]:
    """Tokenize using NLTK if available; otherwise use a simple regex-based tokenizer."""
    if USE_NLTK:
        try:
            return nltk.word_tokenize(text)  # type: ignore
        except Exception:
            return simple_tokenize(text)
    return simple_tokenize(text)


class NGramModel:
    """N-gram language model with Laplace smoothing and simple backoff.

    - Supports n from 2 up to 4.
    - Uses user dictionary boosts (global and context-specific).
    """

    def __init__(self, n: int = 3, laplace_k: float = 1.0, user_dict_path: str = 'user_dict.json'):
        assert n >= 2 and n <= 4, "n must be 2, 3, or 4"
        self.n = n
        self.laplace_k = laplace_k
        self.context_counts: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        self.unigram_counts: Counter = Counter()
        self.vocab: Set[str] = set()
        self.total_unigrams: int = 0
        self.user_dict_path = user_dict_path
        self.user_dict = self._load_user_dict(user_dict_path)
        # Ensure vocab contains boosted words even if unseen in corpus
        for w in self.user_dict.get('global_boosts', {}).keys():
            self.vocab.add(w.lower())
        for ctx, mapping in self.user_dict.get('context_boosts', {}).items():
            for w in mapping.keys():
                self.vocab.add(w.lower())

    def _load_user_dict(self, path: str) -> Dict:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            data.setdefault('global_boosts', {})
            data.setdefault('context_boosts', {})
            return data
        except FileNotFoundError:
            return {'global_boosts': {}, 'context_boosts': {}}

    def update_user_dict(self, global_boosts: Dict[str, float] = None, context_boosts: Dict[str, Dict[str, float]] = None):
        if global_boosts:
            normalized = {k.lower(): float(v) for k, v in global_boosts.items()}
            self.user_dict['global_boosts'].update(normalized)
            for k in normalized.keys():
                self.vocab.add(k)
        if context_boosts:
            for ctx, mapping in context_boosts.items():
                ctx_norm = normalize_text(ctx)
                if ctx_norm not in self.user_dict['context_boosts']:
                    self.user_dict['context_boosts'][ctx_norm] = {}
                for w, v in mapping.items():
                    w_norm = w.lower()
                    self.user_dict['context_boosts'][ctx_norm][w_norm] = float(v)
                    self.vocab.add(w_norm)
        with open(self.user_dict_path, 'w', encoding='utf-8') as f:
            json.dump(self.user_dict, f, ensure_ascii=False, indent=2)

    def fit(self, corpus_texts: List[str]):
        """Build counts from a list of raw text documents."""
        for doc in corpus_texts:
            doc_norm = normalize_text(doc)
            tokens = tokenize(doc_norm)
            if not tokens:
                continue
            # Update unigram counts and vocab
            self.unigram_counts.update(tokens)
            self.vocab.update(t.lower() for t in tokens)

            # Update n-gram context counts for k = 2..n
            for i in range(len(tokens)):
                for k in range(2, self.n + 1):
                    start = i - k + 1
                    if start < 0:
                        continue
                    context = tuple(t.lower() for t in tokens[start:i])
                    next_word = tokens[i].lower()
                    self.context_counts[context][next_word] += 1

        self.total_unigrams = sum(self.unigram_counts.values())

    def _apply_boosts(self, context: Tuple[str, ...], candidate: str, score: float) -> float:
        # Global boosts
        score += float(self.user_dict['global_boosts'].get(candidate, 0.0))
        # Context boosts
        ctx_key = ' '.join(context)
        if ctx_key in self.user_dict['context_boosts']:
            score += float(self.user_dict['context_boosts'][ctx_key].get(candidate, 0.0))
        return score

    def predict_next(self, previous_tokens: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """Predict next word using backoff from n-gram to bigram with Laplace smoothing.
        Returns list of (word, score) sorted by score descending.
        """
        prev = [t.lower() for t in previous_tokens]
        # Backoff: try n, n-1, ..., 2
        for order in range(self.n, 1, -1):
            needed_ctx_len = order - 1
            context = tuple(prev[-needed_ctx_len:]) if len(prev) >= needed_ctx_len else tuple(prev)
            if context in self.context_counts and len(self.context_counts[context]) > 0:
                denom = sum(self.context_counts[context].values()) + self.laplace_k * max(len(self.vocab), 1)
                candidates: List[Tuple[str, float]] = []
                for w in self.vocab:
                    num = self.context_counts[context].get(w, 0) + self.laplace_k
                    score = num / denom
                    score = self._apply_boosts(context, w, score)
                    candidates.append((w, score))
                candidates.sort(key=lambda x: x[1], reverse=True)
                return candidates[:top_k]

        # Fallback to unigram distribution
        denom = self.total_unigrams + self.laplace_k * max(len(self.vocab), 1)
        candidates: List[Tuple[str, float]] = []
        for w in self.vocab:
            num = self.unigram_counts.get(w, 0) + self.laplace_k
            score = num / denom
            score = self._apply_boosts(tuple(), w, score)
            candidates.append((w, score))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def suggest_from_text(self, text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        tokens = tokenize(normalize_text(text))
        return self.predict_next(tokens, top_k=top_k)

    def ingest_plaintext_file(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        self.fit([text])

    def to_dict(self) -> Dict:
        """Serialize model to a JSON-friendly dict."""
        context_counts_serialized: Dict[str, Dict[str, int]] = {}
        for ctx, counter in self.context_counts.items():
            key = ' '.join(ctx)
            context_counts_serialized[key] = dict(counter)
        return {
            'n': self.n,
            'laplace_k': self.laplace_k,
            'context_counts': context_counts_serialized,
            'unigram_counts': dict(self.unigram_counts),
            'vocab': sorted(list(self.vocab)),
            'total_unigrams': self.total_unigrams,
            'user_dict': self.user_dict,
        }

    def save_model(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load_from_dict(self, data: Dict):
        self.n = int(data.get('n', self.n))
        self.laplace_k = float(data.get('laplace_k', self.laplace_k))
        self.context_counts.clear()
        for ctx_str, mapping in data.get('context_counts', {}).items():
            ctx_tuple = tuple(ctx_str.split()) if ctx_str else tuple()
            self.context_counts[ctx_tuple] = Counter({k.lower(): int(v) for k, v in mapping.items()})
        self.unigram_counts = Counter({k.lower(): int(v) for k, v in data.get('unigram_counts', {}).items()})
        self.vocab = set(w.lower() for w in data.get('vocab', []))
        self.total_unigrams = int(data.get('total_unigrams', sum(self.unigram_counts.values())))
        # Merge user dict safely
        ud = data.get('user_dict', {})
        if isinstance(ud, dict):
            self.user_dict.setdefault('global_boosts', {})
            self.user_dict.setdefault('context_boosts', {})
            self.user_dict['global_boosts'].update(ud.get('global_boosts', {}))
            self.user_dict['context_boosts'].update(ud.get('context_boosts', {}))
        # Ensure boosted words live in vocab
        for w in self.user_dict.get('global_boosts', {}).keys():
            self.vocab.add(w.lower())
        for ctx, mapping in self.user_dict.get('context_boosts', {}).items():
            for w in mapping.keys():
                self.vocab.add(w.lower())

    def load_model(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.load_from_dict(data)

    def _prob_for_order(self, previous_tokens: List[str], order: int, w: str) -> float:
        """Return smoothed probability for candidate w given context of length order-1."""
        prev = [t.lower() for t in previous_tokens]
        needed_ctx_len = order - 1
        context = tuple(prev[-needed_ctx_len:]) if len(prev) >= needed_ctx_len else tuple(prev)
        if order >= 2 and context in self.context_counts and len(self.context_counts[context]) > 0:
            denom = sum(self.context_counts[context].values()) + self.laplace_k * max(len(self.vocab), 1)
            num = self.context_counts[context].get(w, 0) + self.laplace_k
            return num / denom
        # Unigram case or missing context
        denom = self.total_unigrams + self.laplace_k * max(len(self.vocab), 1)
        num = self.unigram_counts.get(w, 0) + self.laplace_k
        return num / denom

    def predict_next_interpolated(self, previous_tokens: List[str], top_k: int = 5, lambdas: Tuple[float, float, float] | None = None) -> List[Tuple[str, float]]:
        """Interpolated prediction combining high-order, mid-order, and unigram distributions.
        lambdas = (lambda_high, lambda_mid, lambda_uni) must sum to 1.
        For n=2, high=bigram and mid=bigram (redundant but handled); for n>=3, mid=order-1.
        """
        if lambdas is None:
            lambdas = (0.6, 0.3, 0.1)
        lh, lm, lu = lambdas
        # Normalize to sum 1 in case of rounding
        total = lh + lm + lu
        if total <= 0:
            lh, lm, lu = 0.6, 0.3, 0.1
            total = 1.0
        lh, lm, lu = lh / total, lm / total, lu / total

        prev = [t.lower() for t in previous_tokens]
        order_high = self.n
        order_mid = max(2, self.n - 1)
        candidates: List[Tuple[str, float]] = []
        for w in self.vocab:
            p_high = self._prob_for_order(prev, order_high, w)
            p_mid = self._prob_for_order(prev, order_mid, w)
            p_uni = self._prob_for_order(prev, 1, w)
            score = lh * p_high + lm * p_mid + lu * p_uni
            score = self._apply_boosts(tuple(prev[-(order_high - 1):]) if order_high > 1 else tuple(), w, score)
            candidates.append((w, score))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def suggest_from_text_interpolated(self, text: str, top_k: int = 5, lambdas: Tuple[float, float, float] | None = None) -> List[Tuple[str, float]]:
        tokens = tokenize(normalize_text(text))
        return self.predict_next_interpolated(tokens, top_k=top_k, lambdas=lambdas)

if __name__ == '__main__':
    model = NGramModel(n=3)
    sample = "I am going to school. I am going to work. I am going home."
    model.fit([sample])
    print(model.suggest_from_text("I am going to", top_k=3))