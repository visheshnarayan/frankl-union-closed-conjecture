"""
lean_env.py — Python interface to Lean 4 proof state via PyPantograph.

Exposes a simple REPL environment:
  env = LeanProofEnv(lean_project_path)
  state = env.load_goal(lean_statement_string)
  new_state, done, error = env.step(state, tactic_string)

Dependencies:
  pip install PyPantograph

PyPantograph wraps the Pantograph Lean 4 REPL server, which provides
structured access to proof states, goals, and tactic application results.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional


# ── ProofState dataclass ──────────────────────────────────────────────────────

@dataclass
class ProofState:
    """
    Represents a Lean 4 proof state at a single point in time.

    Attributes
    ----------
    goals : list[str]
        Remaining proof goals as human-readable strings (from Lean's pretty
        printer).  Empty list means the proof is complete.
    tactics_applied : list[str]
        Ordered history of tactics that produced this state.
    is_done : bool
        True when goals is empty (proof complete).
    error : str | None
        If the last tactic produced an error, its message is stored here.
        A non-None error means the last step was invalid; goals reflects
        the state *before* the failed tactic.
    _internal : object | None
        Internal handle used by LeanProofEnv to reference the Pantograph
        proof-state object.  Do not inspect directly.
    """
    goals: list[str] = field(default_factory=list)
    tactics_applied: list[str] = field(default_factory=list)
    is_done: bool = False
    error: Optional[str] = None
    _internal: object = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        n = len(self.goals)
        done_str = "DONE" if self.is_done else f"{n} goal(s)"
        err_str  = f", error={self.error!r}" if self.error else ""
        return (f"ProofState({done_str}, "
                f"steps={len(self.tactics_applied)}{err_str})")

    def goals_str(self) -> str:
        """Return remaining goals as a single formatted string."""
        if not self.goals:
            return "(no goals — proof complete)"
        return "\n---\n".join(self.goals)


# ── Pantograph import with graceful fallback ──────────────────────────────────

try:
    import pantograph                                  # type: ignore
    from pantograph.server import Server as _PantographServer   # type: ignore
    _PANTOGRAPH_AVAILABLE = True
except ImportError:
    _PANTOGRAPH_AVAILABLE = False
    pantograph = None          # type: ignore
    _PantographServer = None   # type: ignore


# ── LeanProofEnv ─────────────────────────────────────────────────────────────

class LeanProofEnv:
    """
    Gymnasium-style interface to a Lean 4 proof REPL via PyPantograph.

    Usage
    -----
    >>> env = LeanProofEnv("/path/to/frankl-project/lean")
    >>> state = env.load_goal(
    ...     "theorem add_comm (a b : Nat) : a + b = b + a := by")
    >>> state, done, err = env.step(state, "ring")
    >>> env.is_proven(state)
    True
    >>> env.close()

    Parameters
    ----------
    project_path : str
        Absolute path to the Lean 4 project directory (the one containing
        ``lakefile.toml`` / ``lakefile.lean``).  Pantograph will build/import
        from this location.
    timeout : int
        Per-tactic timeout in seconds (default 30).

    Raises
    ------
    ImportError
        If PyPantograph is not installed.
    RuntimeError
        If the Pantograph server cannot be started (e.g. Lean not found).
    """

    def __init__(self, project_path: str, timeout: int = 30):
        if not _PANTOGRAPH_AVAILABLE:
            raise ImportError(
                "PyPantograph is required but not installed.\n"
                "Install it with:  pip install PyPantograph\n"
                "PyPantograph also requires Lean 4 / elan to be on PATH.\n"
                "See: https://github.com/lenianiva/PyPantograph"
            )

        self.project_path = os.path.abspath(project_path)
        self.timeout = timeout
        self._server: Optional[_PantographServer] = None
        self._start_server()

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def _start_server(self) -> None:
        """Start (or restart) the Pantograph background server."""
        try:
            self._server = _PantographServer(
                project_path=self.project_path,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to start Pantograph server at {self.project_path!r}.\n"
                f"Make sure Lean 4 (elan) is installed and the project builds.\n"
                f"Original error: {exc}"
            ) from exc

    def close(self) -> None:
        """Shut down the Pantograph server and release resources."""
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ── core API ──────────────────────────────────────────────────────────────

    def load_goal(self, theorem_statement: str) -> ProofState:
        """
        Parse a Lean 4 theorem statement and return the initial proof state.

        The ``theorem_statement`` should be a Lean declaration up to and
        including ``by`` (or end with ``:= by``), for example:

            "theorem my_thm (n : Nat) : n + 0 = n := by"

        Parameters
        ----------
        theorem_statement : str
            A Lean 4 theorem declaration string.

        Returns
        -------
        ProofState
            Initial state with the full goal unpacked.

        Raises
        ------
        RuntimeError
            If Lean cannot parse the statement.
        """
        self._require_server()
        try:
            # Pantograph's `load_sorry` or `goal_start` API (name varies by
            # version); we try both common entry-point names.
            if hasattr(self._server, "load_sorry"):
                raw_state = self._server.load_sorry(theorem_statement)
            elif hasattr(self._server, "goal_start"):
                raw_state = self._server.goal_start(theorem_statement)
            else:
                # Fallback: use expr-based start
                raw_state = self._server.expr_type(theorem_statement)
        except Exception as exc:
            raise RuntimeError(
                f"Pantograph could not parse the statement:\n"
                f"  {theorem_statement!r}\n"
                f"Error: {exc}"
            ) from exc

        goals = self._extract_goals(raw_state)
        return ProofState(
            goals=goals,
            tactics_applied=[],
            is_done=(len(goals) == 0),
            error=None,
            _internal=raw_state,
        )

    def step(
        self,
        state: ProofState,
        tactic: str,
    ) -> tuple[ProofState, bool, Optional[str]]:
        """
        Apply a single tactic to the given proof state.

        Parameters
        ----------
        state : ProofState
            Current proof state (must have been produced by this env).
        tactic : str
            A Lean 4 tactic string, e.g. ``"intro h"``, ``"simp"``, ``"ring"``.

        Returns
        -------
        new_state : ProofState
            Resulting proof state.  On error, goals are unchanged from ``state``.
        is_done : bool
            True if the proof is now complete (no remaining goals).
        error_msg : str | None
            None on success, or the Lean error message on failure.
        """
        self._require_server()

        if state._internal is None:
            return (
                ProofState(
                    goals=state.goals,
                    tactics_applied=state.tactics_applied[:],
                    is_done=state.is_done,
                    error="ProofState has no internal Pantograph handle.",
                ),
                False,
                "ProofState has no internal Pantograph handle.",
            )

        try:
            raw_new = self._server.goal_tactic(state._internal, tactic)
            error_msg = None
        except Exception as exc:
            # Tactic failed — return old state with error attached
            err = str(exc)
            new_state = ProofState(
                goals=state.goals[:],
                tactics_applied=state.tactics_applied[:],
                is_done=False,
                error=err,
                _internal=state._internal,
            )
            return new_state, False, err

        new_goals = self._extract_goals(raw_new)
        done      = (len(new_goals) == 0)
        new_state = ProofState(
            goals=new_goals,
            tactics_applied=state.tactics_applied + [tactic],
            is_done=done,
            error=None,
            _internal=raw_new,
        )
        return new_state, done, None

    def is_proven(self, state: ProofState) -> bool:
        """Return True if the proof state has no remaining goals."""
        return state.is_done or (len(state.goals) == 0)

    # ── internals ─────────────────────────────────────────────────────────────

    def _require_server(self) -> None:
        if self._server is None:
            raise RuntimeError(
                "LeanProofEnv server is not running. "
                "Call LeanProofEnv() again or use it as a context manager."
            )

    @staticmethod
    def _extract_goals(raw_state) -> list[str]:
        """
        Extract human-readable goal strings from a Pantograph state object.

        Pantograph's API may return goals as:
          - a list of ``Goal`` objects with a ``.__str__()`` / ``.pp`` attribute
          - a ``ProofTree`` with a ``.goals`` iterable
          - a plain list of strings

        We handle all common shapes gracefully.
        """
        if raw_state is None:
            return []

        # Direct list of strings
        if isinstance(raw_state, list):
            return [str(g) for g in raw_state]

        # Object with .goals attribute (most Pantograph versions)
        if hasattr(raw_state, "goals"):
            goals = raw_state.goals
            if isinstance(goals, list):
                return [
                    (g.pp if hasattr(g, "pp") else str(g))
                    for g in goals
                ]

        # Object with .goal (singular)
        if hasattr(raw_state, "goal"):
            g = raw_state.goal
            return [g.pp if hasattr(g, "pp") else str(g)] if g else []

        return []


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap

    print("=" * 60)
    print("lean_env.py — LeanProofEnv demo")
    print("=" * 60)

    if not _PANTOGRAPH_AVAILABLE:
        print("\n[DEMO] PyPantograph is NOT installed.")
        print("Install with:  pip install PyPantograph")
        print()
        print("Demonstrating ProofState dataclass only:\n")

        # Show the dataclass without a live Lean server
        state = ProofState(
            goals=["⊢ ∀ (A B : Finset ℕ), A ∪ B = B ∪ A"],
            tactics_applied=[],
            is_done=False,
        )
        print(f"  Initial state: {state}")
        print(f"  Goals:\n{textwrap.indent(state.goals_str(), '    ')}")

        state2 = ProofState(
            goals=[],
            tactics_applied=["intro A B", "simp [Finset.union_comm]"],
            is_done=True,
        )
        print(f"\n  After tactics: {state2}")
        print(f"  Proven: {state2.is_done}")
        print()
        print("To use with a live Lean server, install PyPantograph and run:")
        print("  env = LeanProofEnv('/path/to/lean/project')")
        sys.exit(0)

    # Live demo — requires a Lean project at ./lean relative to this file
    lean_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "lean",
    )
    if not os.path.isdir(lean_path):
        print(f"[DEMO] No Lean project found at {lean_path!r}")
        print("  Create a Lean 4 project there to run the live demo.")
        sys.exit(0)

    print(f"\nConnecting to Lean project at: {lean_path}")
    with LeanProofEnv(lean_path) as env:
        stmt = "theorem demo_add_comm (a b : Nat) : a + b = b + a := by"
        print(f"\nLoading goal:\n  {stmt}")
        state = env.load_goal(stmt)
        print(f"Initial state: {state}")
        print(f"Goals:\n{textwrap.indent(state.goals_str(), '  ')}")

        tactic = "omega"
        print(f"\nApplying tactic: {tactic!r}")
        state, done, err = env.step(state, tactic)
        print(f"Result: {state}")
        if err:
            print(f"Error: {err}")
        else:
            print(f"Proven: {env.is_proven(state)}")
