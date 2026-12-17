"""
Forced-choice label scoring for local GGUF judges.

The original detectors (``detectors.py``) let the judge generate free text
and parse a label out of it, and store a hard-coded "confidence". That gives
one operating point per judge and no score to build ROC curves, calibration
or an accept/escalate policy from — and chatty models (Mistral, Gemma) often
do not start their reply with the label at all.

``ChoiceScorer`` instead asks: given this prompt, how likely is the model to
answer each allowed label? It formats the prompt with the model's own chat
template, evaluates it once, and scores every candidate answer string by its
token log-probability (teacher forcing; the KV cache of the prompt is reused
for every candidate). The predicted label is the most likely candidate, so
every reply is a valid label (no parse failures by construction) and the
normalised candidate probabilities are a real score.

``label_mass`` — the total probability the model puts on the allowed answers
before normalising — is kept as a diagnostic: a model that wanted to write
"This message is..." has low mass, and its forced choice is less trustworthy.

No sampling is involved, so results are deterministic for a given model file.
"""
import math

import numpy as np

# Tokens kept free for the chat-template markup when the user text is
# left-truncated to fit the context window.
_TEMPLATE_OVERHEAD_TOKENS = 96


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = float(np.max(logits))
    return logits - (m + math.log(float(np.sum(np.exp(logits - m)))))


class ChoiceScorer:
    """Score candidate answers of a loaded GGUF model (``gguf_backend.LoadedLLM``).

    ``system_in_user`` puts the system instructions at the top of the user
    turn — for chat templates without a system role (Gemma). It defaults to
    the model registry's ``system_in_user`` flag.
    """

    def __init__(self, loaded, system_in_user: bool | None = None):
        from gguf_backend import MODEL_REGISTRY
        self.loaded = loaded
        self.llm = loaded.llm
        entry = MODEL_REGISTRY.get(loaded.model_key, {})
        self.system_in_user = (entry.get("system_in_user", False)
                               if system_in_user is None else system_in_user)
        self._formatter = None
        self.n_vocab = self.llm.n_vocab()
        self.truncation_count = 0

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    def _chat_formatter(self):
        if self._formatter is None:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            template = self.llm.metadata.get("tokenizer.chat_template")
            if not template:
                raise ValueError(f"{self.loaded.model_key} has no chat template in "
                                 f"its GGUF metadata; use a raw prompt instead.")
            tok = lambda i: self.llm.detokenize([i], special=True).decode("utf-8", errors="ignore")
            self._formatter = Jinja2ChatFormatter(
                template=template, eos_token=tok(self.llm.token_eos()),
                bos_token=tok(self.llm.token_bos()), add_generation_prompt=True)
        return self._formatter

    def tokenize(self, text: str, special: bool = True) -> list[int]:
        return self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=special)

    def chat_tokens(self, system: str, user: str, reserve: int = 16) -> list[int]:
        """Token ids of the model's chat prompt (generation prompt included).

        ``user`` is left-truncated (oldest text first) so the prompt plus
        ``reserve`` answer tokens fit in the context window."""
        budget = (self.loaded.context_size - reserve - _TEMPLATE_OVERHEAD_TOKENS
                  - len(self.tokenize(system, special=False)))
        user_ids = self.tokenize(user, special=False)
        if len(user_ids) > budget:
            self.truncation_count += 1
            user = ("[earlier text truncated]\n"
                    + self.llm.detokenize(user_ids[-budget:]).decode("utf-8", errors="ignore"))
        if self.system_in_user:
            messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
        else:
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user}]
        prompt = self._chat_formatter()(messages=messages).prompt
        return self.tokenize(prompt, special=True)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _last_logits(self) -> np.ndarray:
        """Logits of the last evaluated position (logits_all=False keeps only it)."""
        return np.ctypeslib.as_array(self.llm._ctx.get_logits(),
                                     shape=(self.n_vocab,)).astype(np.float64)

    def _eval_prefix(self, tokens: list[int]) -> None:
        """Evaluate ``tokens``, reusing the KV cache of a shared prefix."""
        llm = self.llm
        keep = 0
        limit = min(llm.n_tokens, len(tokens) - 1)
        ids = llm.input_ids
        while keep < limit and ids[keep] == tokens[keep]:
            keep += 1
        llm.n_tokens = keep
        llm.eval(tokens[keep:])

    def score_tokens(self, prompt_tokens: list[int],
                     choices: dict[str, list[int]]) -> dict[str, float]:
        """Log-probability of each candidate continuation (token ids) after
        ``prompt_tokens``."""
        if len(prompt_tokens) + max(len(c) for c in choices.values()) > self.loaded.context_size:
            raise ValueError("prompt does not fit in the context window")
        self._eval_prefix(prompt_tokens)
        base = len(prompt_tokens)
        first = _log_softmax(self._last_logits())
        # When every candidate starts with a different token, the first token
        # already decides the choice and the remaining tokens of a label are
        # near-deterministic, so the first-token probability is used (one
        # forward pass instead of one per answer token).
        if len({ids[0] for ids in choices.values()}) == len(choices):
            return {name: float(first[ids[0]]) for name, ids in choices.items()}
        out = {}
        for name, ids in choices.items():
            lp = float(first[ids[0]])
            for i in range(1, len(ids)):
                self.llm.n_tokens = base + i - 1
                self.llm.eval([ids[i - 1]])
                lp += float(_log_softmax(self._last_logits())[ids[i]])
            out[name] = lp
        self.llm.n_tokens = base
        return out

    def label_choices(self, labels: list[str]) -> dict[str, list[int]]:
        """Candidate token sequences for bare label words, as the model would
        write them at the start of its reply."""
        return {lab: self.tokenize(lab, special=False) for lab in labels}

    def classify(self, system: str, user: str, labels: list[str]) -> dict:
        """Forced choice between ``labels`` -> {label, probs, label_mass}."""
        tokens = self.chat_tokens(system, user)
        logps = self.score_tokens(tokens, self.label_choices(labels))
        return normalise(logps)

    # ------------------------------------------------------------------
    # Free generation with the same prompt formatting (turning point)
    # ------------------------------------------------------------------

    def complete(self, system: str, user: str, max_tokens: int = 10) -> str:
        """Greedy completion of the chat prompt (same formatting as classify)."""
        tokens = self.chat_tokens(system, user, reserve=max_tokens)
        return self.complete_tokens(tokens, max_tokens)

    def complete_tokens(self, tokens: list[int], max_tokens: int = 10,
                        stop: list[str] | None = None) -> str:
        self.llm.reset()
        raw = self.llm.create_completion(prompt=tokens, max_tokens=max_tokens,
                                         temperature=0.0, stop=stop or [])
        self.llm.reset()
        return raw["choices"][0]["text"] or ""


def normalise(logps: dict[str, float]) -> dict:
    """{name: logprob} -> {label: argmax, probs: normalised, label_mass}."""
    m = max(logps.values())
    weights = {k: math.exp(v - m) for k, v in logps.items()}
    z = sum(weights.values())
    probs = {k: round(w / z, 6) for k, w in weights.items()}
    mass = sum(math.exp(v) for v in logps.values())
    label = max(probs, key=probs.get)
    return {"label": label, "probs": probs, "label_mass": round(mass, 6)}
