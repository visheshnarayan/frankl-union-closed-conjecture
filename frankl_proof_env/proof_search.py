"""
proof_search.py — MCTS-based proof search for Lean 4.

Runs Monte Carlo Tree Search over the tactic space, using LeanProofEnv
as the environment and LeanTacticAgent as the policy.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Optional PyPantograph import
# ---------------------------------------------------------------------------
try:
    from pantograph import Server as PantographServer  # type: ignore[import]
    _PANTOGRAPH_OK = True
except ImportError:
    _PANTOGRAPH_OK = False
    print(
        "[proof_search] WARNING: 'pantograph' not installed. "
        "Install with: pip install PyPantograph  "
        "(also requires a local Lean 4 + Mathlib install).",
        file=sys.stderr,
    )

# Local imports — use try/except so the file is importable even when siblings
# are missing.
try:
    from lean_policy import LeanTacticAgent, FALLBACK_TACTICS
except ImportError:
    print(
        "[proof_search] WARNING: could not import lean_policy. "
        "Make sure lean_policy.py is in the same directory.",
        file=sys.stderr,
    )
    FALLBACK_TACTICS = ["simp", "ring", "omega", "decide", "aesop",
                        "norm_num", "tauto", "exact?", "apply?", "rfl", "trivial"]
    LeanTacticAgent = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ProofResult:
    """Result returned by MCTSProver.search()."""

    proved: bool
    """True iff a complete proof was found."""

    proof_tactics: list[str]
    """The winning tactic sequence (empty if proof not found)."""

    nodes_explored: int
    """Total number of MCTS nodes evaluated during search."""

    time_elapsed: float
    """Wall-clock seconds spent in search."""

    counterexample_hint: Optional[str] = None
    """
    If Lean emitted an error message that hints at a counterexample
    (e.g. ``decide`` failing with a concrete value), it is captured here.
    """


class ProofNode:
    """
    A node in the MCTS proof tree.

    Each node represents a Lean proof state reached by applying
    ``tactic_applied`` to its parent's state.
    """

    def __init__(
        self,
        state: Any,
        tactic_applied: Optional[str] = None,
        parent: Optional["ProofNode"] = None,
    ) -> None:
        self.state = state
        """The Lean proof state at this node (opaque object from Pantograph)."""

        self.tactic_applied: Optional[str] = tactic_applied
        """Tactic that led from parent to this node (None for root)."""

        self.parent: Optional[ProofNode] = parent
        """Parent node (None for root)."""

        self.children: list[ProofNode] = []
        """Expanded child nodes."""

        self.visits: int = 0
        """Number of times this node has been visited during MCTS."""

        self.value: float = 0.0
        """Accumulated value from simulations through this node."""

        self._untried_tactics: Optional[list[str]] = None
        """Tactics not yet expanded into child nodes."""

    # ------------------------------------------------------------------
    # UCB score (used by _select)
    # ------------------------------------------------------------------

    def ucb(self, c_puct: float) -> float:
        """Upper Confidence Bound for MCTS node selection."""
        if self.visits == 0:
            return float("inf")
        exploitation = self.value / self.visits
        parent_visits = self.parent.visits if self.parent else self.visits
        exploration = c_puct * math.sqrt(math.log(parent_visits + 1) / self.visits)
        return exploitation + exploration

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def is_fully_expanded(self) -> bool:
        """True when all suggested tactics have been tried as children."""
        return self._untried_tactics is not None and len(self._untried_tactics) == 0

    @property
    def tactic_path(self) -> list[str]:
        """Return the sequence of tactics from root to this node."""
        path: list[str] = []
        node: Optional[ProofNode] = self
        while node is not None and node.tactic_applied is not None:
            path.append(node.tactic_applied)
            node = node.parent
        path.reverse()
        return path

    def __repr__(self) -> str:
        return (
            f"ProofNode(tactic={self.tactic_applied!r}, "
            f"visits={self.visits}, value={self.value:.3f}, "
            f"children={len(self.children)})"
        )


# ---------------------------------------------------------------------------
# MCTS prover
# ---------------------------------------------------------------------------

class MCTSProver:
    """
    Monte Carlo Tree Search over the Lean 4 tactic space.

    Parameters
    ----------
    env : LeanProofEnv
        A wrapper around Pantograph that exposes ``reset()``, ``step(tactic)``,
        and ``is_proved()`` methods.  See the note below.
    policy : LeanTacticAgent
        The LLM-backed tactic policy that generates candidate tactics.
    max_depth : int
        Maximum tactic depth before declaring a branch exhausted.
    n_simulations : int
        MCTS budget (number of select→expand→simulate→backprop iterations).
    c_puct : float
        Exploration constant in the UCB formula.

    Notes
    -----
    ``env`` must implement:
        ``state = env.reset()``          — returns initial proof state
        ``state, done, err = env.step(tactic)``
                                         — applies tactic; ``done`` is True
                                           when all goals are closed;
                                           ``err`` is a string (empty on success)
        ``env.is_proved(state) -> bool`` — True iff state has no open goals
    """

    def __init__(
        self,
        env: Any,
        policy: Any,
        max_depth: int = 50,
        n_simulations: int = 100,
        c_puct: float = 1.4,
    ) -> None:
        self.env = env
        self.policy = policy
        self.max_depth = max_depth
        self.n_simulations = n_simulations
        self.c_puct = c_puct

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def search(self, initial_state: Any) -> ProofResult:
        """
        Run MCTS starting from *initial_state*.

        Returns a :class:`ProofResult` describing whether a proof was found,
        the winning tactic sequence, number of nodes explored, elapsed time,
        and any counterexample hints gleaned from Lean error messages.

        Parameters
        ----------
        initial_state : Any
            The initial Lean proof state as returned by ``env.reset()``.
        """
        t_start = time.perf_counter()
        nodes_explored = 0
        counterexample_hint: Optional[str] = None

        root = ProofNode(state=initial_state)
        # Pre-populate untried tactics for root
        root._untried_tactics = self._get_tactics(initial_state)

        for sim_idx in range(self.n_simulations):
            # --- Select ---
            node = self._select(root)
            nodes_explored += 1

            # --- Expand ---
            if not self._state_is_terminal(node.state) and not node.is_fully_expanded:
                node = self._expand(node)
                nodes_explored += 1

            # --- Simulate ---
            value, done, err, ce_hint = self._simulate(node)
            if ce_hint:
                counterexample_hint = ce_hint

            # --- Check for proof ---
            if done:
                tactic_path = node.tactic_path
                elapsed = time.perf_counter() - t_start
                return ProofResult(
                    proved=True,
                    proof_tactics=tactic_path,
                    nodes_explored=nodes_explored,
                    time_elapsed=elapsed,
                    counterexample_hint=None,
                )

            # --- Backprop ---
            self._backprop(node, value)

        # -----------------------------------------------------------------
        # Budget exhausted → best-first fallback: try FALLBACK_TACTICS
        # linearly from root state.
        # -----------------------------------------------------------------
        fallback_result = self._fallback_linear(initial_state, nodes_explored, t_start)
        if fallback_result.proved:
            return fallback_result

        elapsed = time.perf_counter() - t_start
        return ProofResult(
            proved=False,
            proof_tactics=[],
            nodes_explored=nodes_explored,
            time_elapsed=elapsed,
            counterexample_hint=counterexample_hint,
        )

    # ------------------------------------------------------------------
    # MCTS primitives
    # ------------------------------------------------------------------

    def _select(self, node: ProofNode) -> ProofNode:
        """
        Walk down the tree using UCB until we reach a leaf or an
        incompletely-expanded node.
        """
        depth = 0
        while (
            node.children
            and node.is_fully_expanded
            and not self._state_is_terminal(node.state)
            and depth < self.max_depth
        ):
            node = max(node.children, key=lambda c: c.ucb(self.c_puct))
            depth += 1
        return node

    def _expand(self, node: ProofNode) -> ProofNode:
        """
        Pop one untried tactic, apply it to create a child node.

        If the LLM has not yet been called for this node, we do so now
        (lazy expansion).  Returns the newly created child.
        """
        if node._untried_tactics is None:
            node._untried_tactics = self._get_tactics(node.state)

        if not node._untried_tactics:
            # Nothing left to expand — return node itself
            return node

        tactic = node._untried_tactics.pop(0)
        new_state, done, err = self._apply_tactic(node.state, tactic)

        child = ProofNode(state=new_state, tactic_applied=tactic, parent=node)
        node.children.append(child)

        if new_state is not None:
            child._untried_tactics = self._get_tactics(new_state)

        return child

    def _simulate(
        self, node: ProofNode
    ) -> tuple[float, bool, str, Optional[str]]:
        """
        Lightweight rollout from *node*: apply the tactic and score
        the resulting state.

        Returns
        -------
        (value, done, error_msg, counterexample_hint)
        """
        if node.state is None:
            return 0.0, False, "null state", None

        # If this node was reached by applying a tactic, we already know its
        # state.  Just evaluate it.
        if self._state_is_proved(node.state):
            return 1.0, True, "", None

        # Heuristic value: fraction of goals closed (approximate)
        value = self._heuristic_value(node.state)
        ce_hint = self._extract_counterexample_hint(node.state)

        return value, False, "", ce_hint

    def _backprop(self, node: ProofNode, value: float) -> None:
        """
        Propagate *value* up the tree from *node* to the root.
        """
        current: Optional[ProofNode] = node
        while current is not None:
            current.visits += 1
            current.value += value
            current = current.parent

    # ------------------------------------------------------------------
    # Fallback: linear scan of FALLBACK_TACTICS from root
    # ------------------------------------------------------------------

    def _fallback_linear(
        self,
        initial_state: Any,
        nodes_so_far: int,
        t_start: float,
    ) -> ProofResult:
        """
        Try every tactic in FALLBACK_TACTICS one-by-one from the root state.

        Returns a ProofResult (proved=True) on the first success, or a
        failure result if none work.
        """
        for tactic in FALLBACK_TACTICS:
            new_state, done, err = self._apply_tactic(initial_state, tactic)
            nodes_so_far += 1
            if done:
                elapsed = time.perf_counter() - t_start
                return ProofResult(
                    proved=True,
                    proof_tactics=[tactic],
                    nodes_explored=nodes_so_far,
                    time_elapsed=elapsed,
                )
        return ProofResult(
            proved=False,
            proof_tactics=[],
            nodes_explored=nodes_so_far,
            time_elapsed=time.perf_counter() - t_start,
        )

    # ------------------------------------------------------------------
    # Environment interaction helpers
    # ------------------------------------------------------------------

    def _get_tactics(self, state: Any) -> list[str]:
        """Ask the policy for candidate tactics for *state*."""
        try:
            state_str = str(state) if state is not None else ""
            return self.policy.suggest_tactics(state_str, n=8)
        except Exception as exc:  # noqa: BLE001
            print(f"[proof_search] Policy error: {exc}", file=sys.stderr)
            return list(FALLBACK_TACTICS)

    def _apply_tactic(self, state: Any, tactic: str) -> tuple[Any, bool, str]:
        """
        Apply *tactic* in *state* via the environment.

        Returns (new_state, done, error_message).
        new_state is None on hard errors.
        """
        try:
            new_state, done, err = self.env.step(tactic)
            return new_state, done, err
        except Exception as exc:  # noqa: BLE001
            return None, False, str(exc)

    def _state_is_terminal(self, state: Any) -> bool:
        """True iff state is None (error) or fully proved."""
        if state is None:
            return True
        return self._state_is_proved(state)

    def _state_is_proved(self, state: Any) -> bool:
        """Delegate to env.is_proved() with a safe fallback."""
        try:
            return self.env.is_proved(state)
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _heuristic_value(state: Any) -> float:
        """
        Rough heuristic: count open goals mentioned in state string.

        Returns a value in [0, 1]; lower is better (more goals = worse).
        This is a placeholder until a proper value network is trained.
        """
        state_str = str(state)
        # Count "⊢" occurrences as a proxy for open goal count
        n_goals = state_str.count("⊢")
        if n_goals == 0:
            return 0.9  # Looks close to done
        # Reward fewer goals
        return max(0.0, 0.5 - 0.05 * n_goals)

    @staticmethod
    def _extract_counterexample_hint(state: Any) -> Optional[str]:
        """
        If the state string contains a Lean counterexample message,
        extract and return it.
        """
        state_str = str(state)
        lower = state_str.lower()
        for keyword in ("counterexample", "decide failed", "native_decide failed", "false"):
            if keyword in lower:
                # Return the first relevant line
                for line in state_str.splitlines():
                    if keyword in line.lower():
                        return line.strip()
        return None


# ---------------------------------------------------------------------------
# Standalone smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== proof_search.py smoke test ===")

    # Minimal stub env for testing without a live Lean server
    class _StubEnv:
        """Stub environment that always closes goals on 'simp'."""

        def __init__(self) -> None:
            self._state = "⊢ True"

        def reset(self) -> str:
            self._state = "⊢ True"
            return self._state

        def step(self, tactic: str) -> tuple[str, bool, str]:
            if tactic in ("simp", "trivial", "decide", "rfl"):
                return "no goals", True, ""
            return self._state, False, ""

        def is_proved(self, state: Any) -> bool:
            return "no goals" in str(state)

    class _StubPolicy:
        def suggest_tactics(self, state_str: str, n: int = 5) -> list[str]:
            return FALLBACK_TACTICS[:n]

    env = _StubEnv()
    policy = _StubPolicy()
    initial = env.reset()

    prover = MCTSProver(env=env, policy=policy, max_depth=10, n_simulations=20, c_puct=1.4)
    result = prover.search(initial)

    print(f"Proved          : {result.proved}")
    print(f"Proof tactics   : {result.proof_tactics}")
    print(f"Nodes explored  : {result.nodes_explored}")
    print(f"Time elapsed    : {result.time_elapsed:.4f}s")
    print(f"CE hint         : {result.counterexample_hint}")
