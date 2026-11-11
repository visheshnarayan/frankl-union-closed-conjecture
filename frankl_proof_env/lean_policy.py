"""
lean_policy.py — LLM-based tactic policy for Lean 4 proof search.

Given a Lean proof state (goals as strings), suggests the next tactic.
Supports Ollama backend (local) and HuggingFace backend (GPU cluster).
"""

from __future__ import annotations

import re
import sys
from typing import Optional

# ---------------------------------------------------------------------------
# Optional backend imports — fail gracefully at import time
# ---------------------------------------------------------------------------
try:
    import requests as _requests
    _REQUESTS_OK = True
except ImportError:
    _requests = None  # type: ignore[assignment]
    _REQUESTS_OK = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
    import torch
    _HF_OK = True
except ImportError:
    _HF_OK = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FALLBACK_TACTICS: list[str] = [
    "simp",
    "ring",
    "omega",
    "decide",
    "aesop",
    "norm_num",
    "tauto",
    "exact?",
    "apply?",
    "rfl",
    "trivial",
]

_OLLAMA_DEFAULT_MODEL = "deepseek-r1:8b"
_HF_DEFAULT_MODEL = "deepseek-ai/DeepSeek-Prover-V2-7B"

_SYSTEM_INSTRUCTIONS = """\
You are an expert Lean 4 / Mathlib proof assistant specialising in combinatorics.
Your task is to suggest the single best next tactic for the given proof state.

Rules:
- Output EXACTLY one tactic per line.
- Do NOT include explanations, comments, or blank lines.
- Each tactic must be valid Lean 4 / Mathlib 4 syntax.
- Prefer tactics relevant to finite sets and combinatorics.

Available tactics (non-exhaustive):
  simp, ring, omega, decide, aesop, norm_num,
  Finset.card_union_add_card_inter, Finset.card_le_card,
  exact, apply, intro, constructor, rfl,
  have, obtain, push_neg, contrapose, by_contra,
  Finset.mem_filter, Finset.mem_union, Finset.mem_inter
"""


# ---------------------------------------------------------------------------
# Main agent class
# ---------------------------------------------------------------------------

class LeanTacticAgent:
    """
    LLM-backed tactic policy for Lean 4 proof search.

    Parameters
    ----------
    backend : {"ollama", "hf"}
        "ollama"  — calls a local Ollama server (default, no GPU required).
        "hf"      — loads a HuggingFace model directly (GPU recommended).
    model : str | None
        Model identifier.  Defaults depend on the backend:
          ollama → "deepseek-r1:8b"
          hf     → "deepseek-ai/DeepSeek-Prover-V2-7B"
    temperature : float
        Sampling temperature (0 = greedy, higher = more diverse).
    ollama_url : str
        Base URL of the Ollama server.
    """

    def __init__(
        self,
        backend: str = "ollama",
        model: Optional[str] = None,
        temperature: float = 0.3,
        ollama_url: str = "http://localhost:11434",
    ) -> None:
        if backend not in ("ollama", "hf"):
            raise ValueError(f"Unknown backend {backend!r}. Choose 'ollama' or 'hf'.")

        self.backend = backend
        self.temperature = temperature
        self.ollama_url = ollama_url.rstrip("/")

        if model is not None:
            self.model = model
        elif backend == "ollama":
            self.model = _OLLAMA_DEFAULT_MODEL
        else:
            self.model = _HF_DEFAULT_MODEL

        # Lazily initialised HF pipeline
        self._hf_pipe = None

        if backend == "ollama" and not _REQUESTS_OK:
            print(
                "[lean_policy] WARNING: 'requests' not installed. "
                "Install with: pip install requests",
                file=sys.stderr,
            )
        if backend == "hf" and not _HF_OK:
            print(
                "[lean_policy] WARNING: 'transformers' or 'torch' not installed. "
                "Install with: pip install transformers torch",
                file=sys.stderr,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_prompt(self, proof_state: str) -> str:
        """
        Format a Lean 4 proof state into a prompt for the LLM.

        Parameters
        ----------
        proof_state : str
            The raw proof state string as reported by Lean / Pantograph,
            e.g. the text under the ``⊢`` symbol including hypotheses.

        Returns
        -------
        str
            A fully-formed prompt ready to send to the LLM.
        """
        return (
            f"{_SYSTEM_INSTRUCTIONS}\n"
            "--- CURRENT PROOF STATE ---\n"
            f"{proof_state.strip()}\n"
            "---------------------------\n"
            "List your tactic candidates (one per line, no explanations):\n"
        )

    def suggest_tactics(self, proof_state: str, n: int = 5) -> list[str]:
        """
        Return up to *n* candidate next tactics for the given proof state.

        Falls back to ``FALLBACK_TACTICS[:n]`` if the LLM call fails or
        returns no parseable tactics.

        Parameters
        ----------
        proof_state : str
            Lean 4 proof state string.
        n : int
            Number of candidate tactics to return.

        Returns
        -------
        list[str]
            Candidate tactics, most-preferred first.
        """
        prompt = self.build_prompt(proof_state)
        raw: Optional[str] = None

        try:
            if self.backend == "ollama":
                raw = self._query_ollama(prompt, n)
            else:
                raw = self._query_hf(prompt, n)
        except Exception as exc:  # noqa: BLE001
            print(f"[lean_policy] LLM call failed: {exc}", file=sys.stderr)

        if raw:
            tactics = self._parse_tactics(raw, n)
            if tactics:
                return tactics

        # Graceful fallback
        print(
            "[lean_policy] Using fallback tactics (LLM unavailable or returned no valid tactics).",
            file=sys.stderr,
        )
        return FALLBACK_TACTICS[:n]

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------

    def _query_ollama(self, prompt: str, n: int) -> str:
        """
        Query a local Ollama server.

        Uses the /api/generate endpoint with stream=False.
        """
        if not _REQUESTS_OK:
            raise ImportError("'requests' package required for Ollama backend.")

        url = f"{self.ollama_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": 256,
                # Ask for n+2 newlines worth of output to get enough candidates
            },
        }
        response = _requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "")

    def _query_hf(self, prompt: str, n: int) -> str:
        """
        Query a HuggingFace model loaded locally.

        Loads the model on first call; subsequent calls reuse the pipeline.
        """
        if not _HF_OK:
            raise ImportError(
                "'transformers' and 'torch' packages required for HF backend."
            )

        if self._hf_pipe is None:
            print(
                f"[lean_policy] Loading HF model {self.model!r} (first call may be slow)…",
                file=sys.stderr,
            )
            tokenizer = AutoTokenizer.from_pretrained(self.model)
            model_obj = AutoModelForCausalLM.from_pretrained(
                self.model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self._hf_pipe = hf_pipeline(
                "text-generation",
                model=model_obj,
                tokenizer=tokenizer,
            )

        outputs = self._hf_pipe(
            prompt,
            max_new_tokens=256,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            num_return_sequences=1,
        )
        generated = outputs[0]["generated_text"]
        # Strip the echoed prompt from the output
        if generated.startswith(prompt):
            generated = generated[len(prompt):]
        return generated

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tactics(raw: str, n: int) -> list[str]:
        """
        Extract clean tactic lines from raw LLM output.

        Skips blank lines, comment lines, and lines that look like
        prose (longer than 120 chars or containing no Lean-like tokens).
        """
        tactics: list[str] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            # Skip obvious prose / comment lines
            if line.startswith(("--", "#", "/*", "*")):
                continue
            if len(line) > 120:
                continue
            # Must start with a letter or Lean special opener
            if not re.match(r"^[a-zA-Z·<\|⟨]", line):
                continue
            tactics.append(line)
            if len(tactics) >= n:
                break
        return tactics


# ---------------------------------------------------------------------------
# Standalone smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_state = """\
case intro
F : Finset (Finset ℕ)
x : ℕ
hF : UnionClosed F
hx : x ∈ F.sup id
⊢ 2 * (F.filter (fun s => x ∈ s)).card ≥ F.card
"""
    print("=== LeanTacticAgent smoke test ===")
    print(f"Backend : ollama  (model: {_OLLAMA_DEFAULT_MODEL})")
    print(f"Proof state:\n{sample_state}")

    agent = LeanTacticAgent(backend="ollama", temperature=0.3)
    prompt = agent.build_prompt(sample_state)
    print("--- Prompt preview (first 400 chars) ---")
    print(prompt[:400])
    print("…")

    print("\nFetching tactic suggestions (requires Ollama running locally)…")
    tactics = agent.suggest_tactics(sample_state, n=5)
    print("Suggested tactics:")
    for i, t in enumerate(tactics, 1):
        print(f"  {i}. {t}")
