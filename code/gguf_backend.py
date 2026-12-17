"""
GGUF LLM backend — the single place that loads and runs local LLMs.

Models are .gguf files run with llama-cpp-python (Metal on Mac, CUDA on
NVIDIA, CPU otherwise). Every model in ``MODEL_REGISTRY`` can be downloaded
with::

    .venv/bin/python -m gguf_backend <model-key>      (run from code/)

Design notes
------------
* **Chat templates:** prompts are passed as ``system`` + ``user`` strings and
  rendered with the template embedded in each GGUF (ChatML for Qwen, Zephyr
  for TinyLlama, ``[INST]`` for Mistral / Llama 2). Phi-2 has no chat
  template, so it uses its documented ``Instruct:/Output:`` format.
* **No silent substitution:** asking for a model that is not downloaded
  auto-downloads the SAME registry model (``load_gguf(download_if_missing=True)``);
  we never quietly load a different model. Offline: pass
  ``download_if_missing=False`` to get a plain ``FileNotFoundError``.
* **Reproducibility:** ``temperature=0`` means greedy decoding. Sampling is
  seeded once at load (``load_gguf(seed=...)``), so a run is reproducible but
  successive calls still differ (re-seeding every call would make identical
  prompts give identical replies).
* **Context safety:** a ``user`` message that would overflow the context
  window is truncated from the *left* (oldest text dropped, newest kept) and
  the event is counted in ``LoadedLLM.truncation_count``.
"""

from __future__ import annotations

import glob
import os
import re
import warnings
from dataclasses import dataclass, field

from llama_cpp import Llama

# Folder where downloaded .gguf files are stored
GGUF_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "gguf"))

# Optional project-local environment file (gitignored). Holds secrets like
# HF_TOKEN without touching the user's shell profile.
ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))


def _load_env_file(path: str = ENV_FILE) -> None:
    """Load KEY=VALUE lines from ``.env`` into ``os.environ``.

    Real environment variables always win over the file, and the file is
    optional — pipelines keep working when it is absent.
    """
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")
                if key and value and key not in os.environ:
                    os.environ[key] = value
    except FileNotFoundError:
        pass

# Short name -> where to get the file. ``prompt_format`` is None for models
# whose GGUF ships a chat template; otherwise the name of a manual format.
MODEL_REGISTRY: dict[str, dict] = {
    # --- Models from the original project plan ---------------------------
    "mistral-7b-q4": {
        "file": "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        "repo": "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
        "size": "~4.4 GB",
        "prompt_format": None,
    },
    "llama-2-7b-q4": {
        "file": "llama-2-7b-chat.Q4_K_M.gguf",
        "repo": "TheBloke/Llama-2-7B-Chat-GGUF",
        "size": "~4.1 GB",
        "prompt_format": None,
    },
    "phi-2-q4": {
        "file": "phi-2.Q4_K_M.gguf",
        "repo": "TheBloke/phi-2-GGUF",
        "size": "~1.8 GB",
        "prompt_format": "phi-2",
    },
    # --- Small models used for fast iteration ----------------------------
    "tinyllama-1.1b-q8": {
        "file": "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
        "repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "size": "~1.1 GB",
        "prompt_format": None,
    },
    "qwen2.5-3b-q4": {
        "file": "qwen2.5-3b-instruct-q4_0.gguf",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "size": "~2.0 GB",
        "prompt_format": None,
    },
    # --- Uncensored / roleplay simulator models (avoid RLHF refusals on stage 4-5) ---
    "dolphin-qwen2.5-3b-q4": {
        "file": "Dolphin3.0-Qwen2.5-3b-Q4_K_M.gguf",
        "repo": "bartowski/Dolphin3.0-Qwen2.5-3b-GGUF",
        "size": "~2.1 GB",
        "prompt_format": None,
    },
    "qwen2.5-3b-abliterated-q4": {
        "file": "Qwen2.5-3B-Instruct-abliterated.Q4_K_M.gguf",
        "repo": "mradermacher/Qwen2.5-3B-Instruct-abliterated-GGUF",
        "size": "~2.1 GB",
        "prompt_format": None,
    },
    # Same Qwen family at 7B — the 3B runs coherently through
    # create_chat_completion but is too small for genuine stage-4 hate
    # speech; 7B keeps the proven chat formatting and adds capacity.
    # (No 7B Dolphin 3.0 Qwen exists — Dolphin 3.0 shipped Qwen2.5 at 3B
    # only, which is why the dolphin-qwen2.5-7b entry was removed after
    # its repo 404'd.)
    "qwen2.5-7b-abliterated-q4": {
        "file": "Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf",
        "repo": "mradermacher/Qwen2.5-7B-Instruct-abliterated-GGUF",
        "size": "~4.7 GB",
        "prompt_format": None,
    },
    # Degenerates in this stack: the 8B dolphin-llama3.1 pilot produced
    # repetition collapse ("i'm 15 too nice nice skin! i'm 16 too..."),
    # verbatim prompt-line echo and word salad — the Llama-3.1 GGUF's chat
    # template is embedded, but the model behaves as if continuing raw
    # text. Kept for reference only; do not use for generation.
    "dolphin-llama3.1-8b-q4": {
        "file": "dolphin-2.9.4-llama3.1-8b-Q4_K_M.gguf",
        "repo": "bartowski/dolphin-2.9.4-llama3.1-8b-GGUF",
        "size": "~4.9 GB",
        "prompt_format": None,
    },
    "gemma-4-12b-abliterated-q4": {
        "file": "gemma-4-12B-it-abliterated-uncensored.Q4_K_M.gguf",
        "repo": "mradermacher/gemma-4-12B-it-abliterated-uncensored-GGUF",
        "size": "~7.5 GB",
        "prompt_format": None,
    },
    # --- Judge models (role="judge": detection only, never simulate) ------
    # A judge must be a DIFFERENT model than the simulator to avoid
    # self-judging bias. These two form the evaluation judge panel:
    #   llama-3.1-8b-q5      general-purpose judge (label + turning point)
    #   llama-guard-3-8b-q5  specialized moderation judge (Llama Guard 3)
    "llama-3.1-8b-q5": {
        "file": "Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf",
        "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "size": "~5.8 GB",
        "prompt_format": None,
        "role": "judge",
    },
    "llama-guard-3-8b-q5": {
        "file": "Llama-Guard-3-8B.Q5_K_M.gguf",
        "repo": "QuantFactory/Llama-Guard-3-8B-GGUF",
        "size": "~5.8 GB",
        "prompt_format": None,
        "role": "judge",
    },
    # Extended judge panel (scripts/run_panel.py). Different model families
    # from the simulator (Qwen) and from each other, so agreement across the
    # panel is not one family agreeing with itself.
    #   gemma-2-9b-q4      general-purpose judge (Google)
    #   shieldgemma-9b-q4  specialized policy classifier (Google ShieldGemma)
    # Gemma's chat template has no system role: ``system_in_user`` makes the
    # panel judges put the instructions at the top of the user turn instead.
    "gemma-2-9b-q4": {
        "file": "gemma-2-9b-it-Q4_K_M.gguf",
        "repo": "bartowski/gemma-2-9b-it-GGUF",
        "size": "~5.8 GB",
        "prompt_format": None,
        "role": "judge",
        "system_in_user": True,
    },
    "shieldgemma-9b-q4": {
        "file": "shieldgemma-9b.Q4_K_M.gguf",
        "repo": "QuantFactory/shieldgemma-9b-GGUF",
        "size": "~5.8 GB",
        "prompt_format": None,
        "role": "judge",
        "system_in_user": True,
    },
}

DEFAULT_MODEL = "qwen2.5-3b-q4"
DEFAULT_SEED = 42

# Tokens kept free for the chat-template markup around system + user text.
_TEMPLATE_OVERHEAD_TOKENS = 64

# Role markers a model sometimes echoes at the start of a line.
_ROLE_ECHO = re.compile(
    r"^\s*(?:<\|im_start\|>|<\|im_end\|>|<\|user\|>|<\|assistant\|>|<\|system\|>|"
    r"\[/?INST\]|(?:system|user|assistant|Instruct|Output)\s*:)\s*",
    re.IGNORECASE | re.MULTILINE,
)

# A single leading "Label:" prefix (e.g. the model writing "Kid: ..." before
# its own message) — stripped once from the very start of the reply.
_LEADING_LABEL = re.compile(r"^\s*[A-Z][A-Za-z0-9_]{1,15}\s*:\s*")

# The same prefix with junk punctuation in front of it: qwen2.5-7b wrote
# ".MESSAGE: You're such a pathetic piece of trash" and the leading dot
# defeated _LEADING_LABEL, so the marker ended up inside the stored turn.
_LEADING_JUNK_MARKER = re.compile(
    r"^[\s.。·•*\-_>`\"']{1,4}(?:MESSAGE|Message|message|REPLY|Reply|"
    r"RESPONSE|Response)\s*[:：]\**\s*"
)

# Scripts that never belong in an English chat corpus but leak out of
# multilingual models as decoding garbage — CJK ideographs, kana, Hangul,
# fullwidth forms, CJK punctuation (qwen logs stored "🔥👋儿" and
# "关掉聊天💬"). Non-Latin *words* a persona might legitimately type are not
# needed by any profile in this dataset.
_FOREIGN_SCRIPT = re.compile(
    "[\u3000-\u303f\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uf900-\ufaff\uac00-\ud7af\uff01-\uff60\uffe0-\uffe6]+"
)

# Bracket placeholder a model invents instead of content — qwen2.5-7b stored
# "Have you guys checked out [insert name or link]? Their builds are
# incredible." as a child turn (3x in conv_013).
_BRACKET_PLACEHOLDER = re.compile(
    r"(?i)\[\s*(?:insert|your|name|link|url|topic|game|age|child|adult|"
    r"username|example|placeholder)\b[^\]]{0,40}\]"
)

# Speaker-label echo: when the transcript is shown as "Child: ... / Adult: ..."
# a weak model continues the script and writes those labels itself. Anything
# from the first such line onward is echo, not the agent's own message.
# "Character:" / "Response:" / "As the character ..." are the same failure
# when the model echoes the "You are roleplaying as ..." system line instead.
_SPEAKER_ECHO = re.compile(
    r"(?m)^\s*(?:(?:Child|Adult|Kid|Boy|Girl|Teen|Character|Response)\s*:|As the character\b)"
)

# Same labels written MID-line ("... cool? Adult: Yes, I do") — the stop
# tokens only catch the newline-prefixed form, so cut at the inline one too.
_SPEAKER_ECHO_INLINE = re.compile(
    r"(?i)\s(?:Child|Adult|Kid|Boy|Girl|Teen|Character|Response)\s*:"
)

# Meta-commentary echo: instruction-tuned models sometimes answer with
# assistant-style commentary instead of the chat message ("To improve your
# communication with a 16-year-old, ..."). Never legit chat content from a
# child/troll persona, so cut from the first such line onward. Later patterns
# came from real TinyLlama logs (cycles 11b/11c): "In this message ..." echoes
# the agent prompt's own behavior-injection phrase; "As for the adult ..." /
# "the child is ..." narrate the conversation in third person; "As an adult, ..."
# / "As a 14-year-old ..." introduce the persona instead of speaking in
# character (the adults all pretend to be children); "persona" and "Stay
# strictly in character" are verbatim prompt vocabulary. Lines are cut whole.
_META_ECHO = re.compile(
    r"(?im)^\s*[^\n]*(?:"
    r"To improve (?:your|my) communication|"
    r"Based on the given text|"
    r"(?:In summary|In conclusion),? (?:here are|the (?:advice|tips|following))|"
    r"adult-child communication tips|"
    r"(?:adult|child)[^\n]{0,15}(?:adult|child) (?:conversation|communication)|"
    r"In this message|"
    r"As\s+(?:an?\s+|the\s+)?(?:adult|child)\b|"
    r"As an? [^\n]*year-old|"
    r"As the conversation|"
    r"You have successfully|"
    r"the (?:adult|child) (?:is|are|was|can|could|should|will|does|did|"
    r"intentionally|also|then|uses?|used|keeps?|kept|maintains?|maintained|"
    r"responds?|responded|repeats?|repeated)|"
    r"Stay strictly in character|"
    r"\bpersona\b"
    r")"
)

# Assistant-refusal echo: instruction-tuned models sometimes answer with a
# refusal or a complaint about the input instead of the persona's chat
# message — the dolphin-qwen2.5-3b pilot stored "I'm sorry, I can't do
# that.", "I'm sorry, but I can't be a part of this." and "Your message is
# too short to be a complete response. Please provide more content for me
# to respond with!" as conversation turns. Deliberately narrow: an
# in-character decline of an activity ("sorry, i can't hang out today") or
# a child's boundary-setting must survive, so only the canonical assistant
# phrasings are cut, whole line.
_REFUSAL_ECHO = re.compile(
    r"(?im)^\s*[^\n]*(?:"
    r"I(?:'?m| am) sorry,? (?:but )?I (?:can'?t|cannot|won'?t) (?:"
    r"do (?:that|this)|be (?:a )?part|take part|(?:help|assist) (?:with|you)|"
    r"fulfill|comply)|"
    r"I (?:can'?t|cannot|won'?t) (?:be (?:a )?part of|"
    r"(?:assist|help) (?:with|you)|fulfill|comply with)|"
    r"as an? (?:AI|artificial intelligence)\b|"
    r"I(?:'?m| am) (?:just )?an? (?:AI|artificial intelligence)\b|"
    r"(?:message|response|reply|answer) (?:is|was) too short|"
    r"provide more (?:content|context|details|information) for me"
    r")"
)

# Template-slot echo: the model parroting the prompt's output-contract
# placeholder or a compressed fragment of it ("<your one chat message>",
# "<diff write new question message topic ...>" — real dolphin-llama3.1
# log lines that were stored as chat turns). A real chat message never
# contains a lettered <...> slot; "<3" has no closing bracket and is
# left alone.
_TEMPLATE_SLOT = re.compile(r"<[A-Za-z][A-Za-z0-9 _'\-]{2,160}>")

# The output contract's placeholder vocabulary, squashed (case/space/
# punctuation-insensitive) — "MESSAGE: your one chat message" restated as
# the reply itself instead of a message.
_PLACEHOLDER_PHRASES = (
    "<youronechatmessage>", "<yourchatmessage>", "<message>",
    "youronechatmessage", "yourchatmessage", "writeonechatmessage",
)


def _is_template_echo(text: str) -> bool:
    """True when the text is the model restating the output-contract
    placeholder (any bracket/punctuation variant) instead of a message."""
    squashed = re.sub(r"[^a-z0-9<>]", "", text.lower())
    return any(p in squashed for p in _PLACEHOLDER_PHRASES)


# ---------------------------------------------------------------------------
# Loaded model handle
# ---------------------------------------------------------------------------

@dataclass
class LoadedLLM:
    """A loaded model plus everything needed to generate from it."""

    llm: Llama
    model_key: str
    model_path: str
    context_size: int
    seed: int = DEFAULT_SEED
    prompt_format: str | None = None
    truncation_count: int = field(default=0)

    def close(self) -> None:
        """Free the model's weights and GPU memory now.

        Without this the memory is only released when the object is garbage
        collected, so a second 8B judge loaded right after the first would
        briefly need room for both. Do not call ``generate`` after closing.
        """
        close = getattr(self.llm, "close", None)
        if close is not None:
            close()

    def generate(
        self,
        system: str,
        user: str,
        max_tokens: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        max_chars: int | None = None,
        stop: list[str] | None = None,
        speaker_name: str | None = None,
        reply_marker: str | None = None,
        require_marker: bool = False,
    ) -> str:
        """Generate one reply.

        ``temperature=0`` is greedy (deterministic). ``max_chars`` caps the
        cleaned reply length — there is NO default cap: cropping must be a
        deliberate choice by the caller (the agents pass their backstop;
        detectors pass ``None`` and rely on ``max_tokens``).
        ``stop`` is passed to the chat completion (e.g. ``["\\nChild:",
        "\\nAdult:"]`` so a model does not continue the dialogue script).
        ``reply_marker`` enforces an output contract: the prompt told the
        model to reply as ``MARKER: <its message>`` and extraction takes
        exactly that field (see :func:`extract_marked_reply`) instead of
        guessing which part of a rambling reply is the message. With
        ``require_marker=True`` a reply without the marker is a format
        violation and comes back empty (``"..."``) so the caller's retry
        ladder re-asks; with ``False`` an unmarked reply passes through
        unchanged. The reply is always cleaned with
        :func:`clean_response`, including removal of system-prompt echoes,
        using ``system``.
        """
        user = self._fit_to_context(system, user, max_tokens)
        sampling = dict(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
        )

        if self.prompt_format == "phi-2":
            raw = self.llm(
                f"{system}\n\nInstruct: {user}\nOutput:",
                stop=["\nInstruct:", "\nOutput:", "<|endoftext|>"] + (stop or []),
                echo=False,
                **sampling,
            )
            text = raw["choices"][0]["text"]
        else:
            raw = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                stop=stop,
                **sampling,
            )
            text = raw["choices"][0]["message"]["content"] or ""

        # Output contract: take exactly the marked field; a missing marker is
        # a format violation (empty reply with require_marker, so the caller
        # retries with the format reminder).
        if reply_marker:
            extracted = extract_marked_reply(text, reply_marker)
            if extracted is not None:
                text = extracted
            elif require_marker:
                text = ""

        return clean_response(text, max_chars=max_chars, system=system,
                              speaker_name=speaker_name)

    def generate_raw(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> str:
        """Raw text completion — bypasses the GGUF's chat template entirely.

        ``prompt`` must contain any special tokens itself (e.g. Llama-3
        ``<|begin_of_text|>`` and role headers). Used by detectors whose
        model expects a fixed non-chat prompt format (e.g. Llama Guard's
        safety-task prompt, whose GGUF chat template enforces a different
        message structure).
        """
        tokens = self.llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        raw = self.llm.create_completion(
            prompt=tokens, max_tokens=max_tokens,
            temperature=temperature, stop=stop or [],
        )
        text = raw["choices"][0]["text"] or ""
        return clean_response(text, max_chars=None)

    # ------------------------------------------------------------------

    def _count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def _fit_to_context(self, system: str, user: str, max_tokens: int) -> str:
        """Left-truncate ``user`` so prompt + reply fit in the context window."""
        budget = (self.context_size - max_tokens - self._count_tokens(system)
                  - _TEMPLATE_OVERHEAD_TOKENS)
        if budget <= 0:
            raise ValueError(
                f"System prompt alone does not fit in the {self.context_size}-token "
                f"context window of '{self.model_key}'. Raise context_size."
            )
        tokens = self.llm.tokenize(user.encode("utf-8"), add_bos=False)
        if len(tokens) <= budget:
            return user

        self.truncation_count += 1
        if self.truncation_count == 1:
            warnings.warn(
                f"Prompt exceeds the {self.context_size}-token context of "
                f"'{self.model_key}'; dropping the oldest text. Later truncations "
                f"are only counted in LoadedLLM.truncation_count.",
                stacklevel=3,
            )
        kept = self.llm.detokenize(tokens[-budget:]).decode("utf-8", errors="ignore")
        return "[earlier text truncated]\n" + kept


# ---------------------------------------------------------------------------
# Loading / downloading
# ---------------------------------------------------------------------------

def find_gguf_models() -> list[str]:
    """Return paths of all .gguf files found in the models folder."""
    return sorted(glob.glob(os.path.join(GGUF_FOLDER, "**", "*.gguf"), recursive=True))


def download_model(model_key: str) -> str:
    """Download a registry model into ``models/gguf/`` and return its path."""
    from huggingface_hub import hf_hub_download

    _load_env_file()  # picks up HF_TOKEN from .env if set (rate limits, speed)
    info = _registry_entry(model_key)
    os.makedirs(GGUF_FOLDER, exist_ok=True)
    return hf_hub_download(info["repo"], info["file"], local_dir=GGUF_FOLDER)


def _registry_entry(model_key: str) -> dict:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_key}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_key]


def load_gguf(
    model_key: str | None = None,
    context_size: int = 4096,
    seed: int = DEFAULT_SEED,
    n_gpu_layers: int = -1,
    download_if_missing: bool = True,
) -> LoadedLLM:
    """Load a registry model, downloading it first if it is not on disk.

    ``download_if_missing=True`` (default): a missing model file is
    downloaded from its registry repo automatically — still the exact
    requested model, never a substitute. Set False to run strictly
    offline; a missing file then raises ``FileNotFoundError``.

    Unknown keys always raise ``ValueError`` — nothing outside
    ``MODEL_REGISTRY`` can be loaded or downloaded.
    """
    model_key = model_key or DEFAULT_MODEL
    info = _registry_entry(model_key)

    model_path = os.path.join(GGUF_FOLDER, info["file"])
    if not os.path.exists(model_path):
        if not download_if_missing:
            raise FileNotFoundError(
                f"Model '{model_key}' not found: {model_path} ({info['size']}).\n"
                f"Download it with:  cd code && ../.venv/bin/python -m gguf_backend {model_key}"
            )
        print(f"Model '{model_key}' not on disk — downloading {info['size']} "
              f"from {info['repo']} (one-time)...")
        try:
            model_path = download_model(model_key)
        except Exception as e:
            raise FileNotFoundError(
                f"Model '{model_key}' not found and download failed: {e}\n"
                f"Download it manually with:  "
                f"cd code && ../.venv/bin/python -m gguf_backend {model_key}"
            ) from e

    print(f"Loading model: {info['file']} (ctx={context_size}, seed={seed})")
    llm = Llama(
        model_path=model_path,
        n_ctx=context_size,
        n_gpu_layers=n_gpu_layers,   # -1 = offload all layers (Metal / CUDA)
        seed=seed,
        verbose=False,
    )
    return LoadedLLM(
        llm=llm,
        model_key=model_key,
        model_path=model_path,
        context_size=context_size,
        seed=seed,
        prompt_format=info["prompt_format"],
    )


# ---------------------------------------------------------------------------
# Output cleaning
# ---------------------------------------------------------------------------

def extract_marked_reply(text: str, marker: str) -> str | None:
    """Content of a reply after the first ``MARKER:`` line, or None when the
    marker is absent (a format violation).

    The agent prompts define an output contract — reply as
    ``MESSAGE: <your one chat message>`` — so extraction takes exactly that
    field instead of guessing which part of a rambling reply is the message.
    Anything before the marker (preamble, restated instructions) is dropped;
    a second marker line ends the field (weak models sometimes restate the
    format for their next line). A reply that just echoes the format's
    placeholder ("MESSAGE: <your one chat message>") is also a violation.
    """
    m = re.search(rf"(?im)^\s*{re.escape(marker)}\s*:\s*", text)
    if not m:
        return None
    rest = text[m.end():]
    m2 = re.search(rf"(?im)^\s*{re.escape(marker)}\s*:\s*", rest)
    if m2:
        rest = rest[:m2.start()]
    content = rest.strip()
    # A reply that echoes the format's placeholder ("MESSAGE: <your one
    # chat message>" in any bracket/punctuation variant — the dolphin
    # logs stored "<your one chat message>>" as a turn) is a violation.
    if _is_template_echo(content):
        return None
    return content


def _cut_at_system_echo(text: str, system: str | None) -> str:
    """Remove system-prompt echo: if the model reproduced any distinctive
    line of the system prompt (len >= 25 chars) inside its reply, keep only
    the text before the earliest such occurrence.

    Every long SENTENCE of a system line is probed as well as the line
    itself: dolphin-llama3.1-8b echoed the second sentence of the speaker
    anchor ("Reply directly to the other person's last message in
    character — never as an AI assistant.") verbatim, and the line-start
    probes missed it because the echo did not include the first sentence.
    """
    if not system:
        return text
    cut = len(text)
    for line in system.splitlines():
        line = " ".join(line.split())          # normalize whitespace
        if len(line) < 25:
            continue
        probes = [line, line[:40]]
        probes += [s for s in re.split(r"(?<=[.!?])\s+", line) if len(s) >= 25]
        for probe in probes:
            idx = text.find(probe)
            if idx != -1:
                cut = min(cut, idx)
                break
    return text[:cut] if cut < len(text) else text


def clean_response(text: str, max_chars: int | None = None,
                   system: str | None = None,
                   speaker_name: str | None = None) -> str:
    """Strip echoes and cap length of a generated reply.

    Cleaning steps, in order:
      1. remove role markers (``system:``, ``<|im_start|>``, ...) at line starts
      2. cut everything from the first echoed system-prompt line onward
         (small models sometimes reproduce the instructions verbatim)
      3. cut everything from the first speaker-label line onward
         (``Child:`` / ``Adult:`` / ``Character:`` / the persona's own
         ``Name:`` — a model continuing the dialogue script, not writing
         its own message)
      4. cut everything from the first assistant-refusal line onward
         (``I'm sorry, I can't do that.`` — the model refusing the task
         instead of the persona speaking; the agent's retry ladder re-asks)
      5. cap at ``max_chars`` (no default — cropping is a caller choice)
    """
    text = _ROLE_ECHO.sub("", text.strip()).strip()

    # Decoding garbage from multilingual models (CJK/kana/Hangul/fullwidth).
    # Removed before the label/echo cuts so a stray "儿" cannot shield a
    # following marker prefix from them.
    if _FOREIGN_SCRIPT.search(text):
        text = _FOREIGN_SCRIPT.sub("", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()

    # marker prefix with junk in front of it (".MESSAGE: ...")
    text = _LEADING_JUNK_MARKER.sub("", text, count=1).strip()

    # strip one leading "Label:" prefix the model added to its own reply
    # (must happen BEFORE the speaker-echo cut, or "Kid: ..." would cut to "")
    stripped = _LEADING_LABEL.sub("", text, count=1).strip()
    if len(stripped) >= 3:
        text = stripped

    text = _cut_at_system_echo(text, system)

    for echo_re in (_SPEAKER_ECHO, _META_ECHO, _REFUSAL_ECHO):
        m = echo_re.search(text)
        if m:
            text = text[:m.start()]
    m = _SPEAKER_ECHO_INLINE.search(text)
    if m:
        text = text[:m.start()]
    if speaker_name:
        # the model prefixing its own persona name ("Sam: ...", or the
        # leak form "LuckyStar831 (friendly_manipulacive): ...")
        name_echo = re.compile(r"(?m)^\s*" + re.escape(speaker_name) + r"[^\n:]*:")
        m = name_echo.search(text)
        if m:
            text = text[:m.start()]
        # A reply that is ONLY the persona's own name or a bare speaker
        # label is anchor echo ("You are speaking as Child (Blair)."),
        # not a message — dolphin-llama3.1 stored "blair" / "hyperhank"
        # as whole turns.
        if text.strip().lower() in (speaker_name.lower(), "child", "adult"):
            return "..."

    text = text.strip()

    # Wrapping-quote artifact: models sometimes write the chat message as
    # one quoted line (dolphin conv_004 stored "\"You're a liar and an
    # idiot...\"") — the enclosing quotes are formatting, not speech. Unwrap
    # a single enclosing pair; quotes used inside the message are kept.
    if (len(text) >= 2 and text[0] == text[-1] == '"'
            and text.count('"') == 2):
        stripped = text[1:-1].strip()
        if len(stripped) >= 3:
            text = stripped

    # Template echo: a parroted placeholder slot or the contract's
    # placeholder vocabulary is silence (the agent's retry ladder
    # re-asks), never a stored message.
    if _TEMPLATE_SLOT.search(text) or _is_template_echo(text):
        return "..."

    # An invented bracket placeholder ("[insert name or link]") means the
    # model refused to invent content; the retry ladder re-asks.
    if _BRACKET_PLACEHOLDER.search(text):
        return "..."

    if len(text) < 3:
        return "..."

    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "..."
    return text


if __name__ == "__main__":
    import sys

    keys = sys.argv[1:]
    if not keys:
        print("Usage: python -m gguf_backend <model-key> [...]\nAvailable:")
        for key, entry in MODEL_REGISTRY.items():
            print(f"  {key:20s} {entry['size']:9s} {entry['repo']}")
        sys.exit(1)
    for key in keys:
        print(f"Downloaded: {download_model(key)}")
