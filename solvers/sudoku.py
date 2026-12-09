"""Sudoku ako úloha binárneho celočíselného programovania (ILP)."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog


PRESET_PUZZLES = {
    "easy": [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9],
    ],
    "medium": [
        [0, 2, 0, 6, 0, 8, 0, 0, 0],
        [5, 8, 0, 0, 0, 9, 7, 0, 0],
        [0, 0, 0, 0, 4, 0, 0, 0, 0],
        [3, 7, 0, 0, 0, 0, 5, 0, 0],
        [6, 0, 0, 0, 0, 0, 0, 0, 4],
        [0, 0, 8, 0, 0, 0, 0, 1, 3],
        [0, 0, 0, 0, 2, 0, 0, 0, 0],
        [0, 0, 9, 8, 0, 0, 0, 3, 6],
        [0, 0, 0, 3, 0, 6, 0, 9, 0],
    ],
    "hard": [
        [0, 0, 0, 6, 0, 0, 4, 0, 0],
        [7, 0, 0, 0, 0, 3, 6, 0, 0],
        [0, 0, 0, 0, 9, 1, 0, 8, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 5, 0, 1, 8, 0, 0, 0, 3],
        [0, 0, 0, 3, 0, 6, 0, 4, 5],
        [0, 4, 0, 2, 0, 0, 0, 6, 0],
        [9, 0, 3, 0, 0, 0, 0, 0, 0],
        [0, 2, 0, 0, 0, 0, 1, 0, 0],
    ],
}

STATUS_LABELS = {
    "branched": "vetvenie",
    "new_incumbent": "nové riešenie",
    "integer": "celočíselné",
    "pruned_by_bound": "orezané hranicou",
    "infeasible": "neprípustné",
    "pending": "čaká",
}


@dataclass
class SudokuNode:
    id: int
    parent: int | None
    depth: int
    branch_label: str = "Koreň"
    status: str = "pending"
    lp_bound: float | None = None
    visit_order: int | None = None
    branch_cell: list[int] | None = None
    branch_digit: int | None = None
    branch_val: float | None = None
    partial_grid: list[list[int]] | None = None
    incumbent_after: float | None = None


class SudokuSolver:
    """
    Exaktné riešenie Sudoku pomocou binárneho celočíselného programovania (ILP).
    Model: 729 binárnych premenných x_{i,j,k} in {0, 1} a 324 rovnostných obmedzení.
    """

    def __init__(
        self,
        grid: list[list[int]],
        objective_type: str = "zero",
        seed: int = 42,
        custom_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ):
        self.initial_grid = [row[:] for row in grid]
        self.objective_type = objective_type
        self.seed = seed
        self.custom_weights = custom_weights
        self.num_vars = 729  # 9 * 9 * 9

        self.A_eq, self.b_eq = self._build_constraints()
        self.c = self._build_objective()

    @staticmethod
    def _var_idx(i: int, j: int, k: int) -> int:
        return i * 81 + j * 9 + k

    @staticmethod
    def _idx_to_coords(idx: int) -> tuple[int, int, int]:
        i = idx // 81
        rem = idx % 81
        j = rem // 9
        k = rem % 9
        return i, j, k

    def validate_initial_grid(self) -> str | None:
        """Overí, či vstupná mriežka 9x9 neporušuje pravidlá Sudoku už na vstupe."""
        if len(self.initial_grid) != 9 or any(len(r) != 9 for r in self.initial_grid):
            return "Mriežka musí mať rozmery 9x9."

        for r in range(9):
            seen = set()
            for c in range(9):
                val = self.initial_grid[r][c]
                if not isinstance(val, int) or val < 0 or val > 9:
                    return f"Neplatná hodnota na pozícii [{r + 1}, {c + 1}]."
                if val != 0:
                    if val in seen:
                        return f"Duplicitná číslica {val} v riadku {r + 1}."
                    seen.add(val)

        for c in range(9):
            seen = set()
            for r in range(9):
                val = self.initial_grid[r][c]
                if val != 0:
                    if val in seen:
                        return f"Duplicitná číslica {val} v stĺpci {c + 1}."
                    seen.add(val)

        for br in range(3):
            for bc in range(3):
                seen = set()
                for dr in range(3):
                    for dc in range(3):
                        val = self.initial_grid[br * 3 + dr][bc * 3 + dc]
                        if val != 0:
                            if val in seen:
                                return f"Duplicitná číslica {val} v 3x3 bloku ({br + 1}, {bc + 1})."
                            seen.add(val)

        return None

    def _build_constraints(self) -> tuple[np.ndarray, np.ndarray]:
        rows = []

        # 1. Každé políčko (i, j) obsahuje práve jednu číslicu k
        for i in range(9):
            for j in range(9):
                row = np.zeros(self.num_vars, dtype=float)
                for k in range(9):
                    row[self._var_idx(i, j, k)] = 1.0
                rows.append(row)

        # 2. Každá číslica k sa vyskytne v riadku i práve raz
        for i in range(9):
            for k in range(9):
                row = np.zeros(self.num_vars, dtype=float)
                for j in range(9):
                    row[self._var_idx(i, j, k)] = 1.0
                rows.append(row)

        # 3. Každá číslica k sa vyskytne v stĺpci j práve raz
        for j in range(9):
            for k in range(9):
                row = np.zeros(self.num_vars, dtype=float)
                for i in range(9):
                    row[self._var_idx(i, j, k)] = 1.0
                rows.append(row)

        # 4. Každá číslica k sa vyskytne v každom 3x3 bloku práve raz
        for block_r in range(3):
            for block_c in range(3):
                for k in range(9):
                    row = np.zeros(self.num_vars, dtype=float)
                    for di in range(3):
                        for dj in range(3):
                            i = block_r * 3 + di
                            j = block_c * 3 + dj
                            row[self._var_idx(i, j, k)] = 1.0
                    rows.append(row)

        return np.array(rows, dtype=float), np.ones(len(rows), dtype=float)

    def _build_objective(self) -> np.ndarray:
        c = np.zeros(self.num_vars, dtype=float)

        if self.objective_type == "zero":
            return c

        if self.objective_type == "min_digit":
            for i in range(9):
                for j in range(9):
                    for k in range(9):
                        c[self._var_idx(i, j, k)] = float(k + 1)
            return c

        if self.objective_type == "max_digit":
            for i in range(9):
                for j in range(9):
                    for k in range(9):
                        c[self._var_idx(i, j, k)] = -float(k + 1)
            return c

        if self.objective_type == "positional":
            for i in range(9):
                for j in range(9):
                    for k in range(9):
                        c[self._var_idx(i, j, k)] = float((i + 1) * (j + 1) * (k + 1))
            return c

        if self.objective_type == "random":
            rng = np.random.default_rng(self.seed)
            return rng.uniform(0.01, 1.0, size=self.num_vars)

        if self.objective_type == "custom":
            wi, wj, wk = self.custom_weights
            for i in range(9):
                for j in range(9):
                    for k in range(9):
                        c[self._var_idx(i, j, k)] = wi * (i + 1) + wj * (j + 1) + wk * (k + 1)
            return c

        return c

    def _initial_bounds(self) -> list[tuple[float, float]]:
        bounds = [(0.0, 1.0)] * self.num_vars
        for i in range(9):
            for j in range(9):
                val = self.initial_grid[i][j]
                if val != 0:
                    for k in range(9):
                        idx = self._var_idx(i, j, k)
                        bounds[idx] = (1.0, 1.0) if k == val - 1 else (0.0, 0.0)
        return bounds

    def _extract_grid(self, x: np.ndarray, threshold: float = 0.5) -> list[list[int]]:
        """Extrahuje mriežku 9x9 pre premenné s hodnotou >= threshold (pri relaxácii ukáže isté políčka)."""
        grid = [[0] * 9 for _ in range(9)]
        for i in range(9):
            for j in range(9):
                for k in range(9):
                    if x[self._var_idx(i, j, k)] >= threshold:
                        grid[i][j] = k + 1
                        break
        return grid

    @staticmethod
    def _select_branching_var(x: np.ndarray, tol: float = 1e-5) -> int | None:
        """Vyberie zlomkovú premennú najbližšie k 0.5."""
        best_idx = None
        best_dist = float("inf")
        for idx, val in enumerate(x):
            if abs(val - round(float(val))) > tol:
                dist = abs(float(val) - 0.5)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        return best_idx

    @staticmethod
    def _tree_layout(nodes: list[SudokuNode]) -> tuple[dict[int, tuple[float, float]], int, int]:
        children: dict[int, list[int]] = defaultdict(list)
        for node in nodes:
            if node.parent is not None:
                children[node.parent].append(node.id)

        positions: dict[int, tuple[float, float]] = {}
        leaf_idx = 0

        def place(node_id: int) -> float:
            nonlocal leaf_idx
            if node_id not in children:
                x = float(leaf_idx)
                leaf_idx += 1
            else:
                xs = [place(cid) for cid in children[node_id]]
                x = (xs[0] + xs[-1]) / 2.0
            positions[node_id] = (x, float(nodes[node_id].depth))
            return x

        place(0)
        max_depth = max((n.depth for n in nodes), default=0)
        return positions, max(1, leaf_idx), max_depth

    def solve(self, method: str = "branch_and_bound", node_limit: int = 2500) -> dict:
        if method == "cutting_plane":
            return {
                "status": "not_implemented",
                "method": method,
                "message": "Metóda rezania rovín (Cutting Plane) zatiaľ nie je pre Sudoku implementovaná — použite Branch & Bound.",
                "elapsed_time": 0.0,
            }

        if method != "branch_and_bound":
            return {
                "status": "error",
                "message": f"Neznáma metóda: {method}",
                "elapsed_time": 0.0,
            }

        validation_err = self.validate_initial_grid()
        if validation_err:
            return {
                "status": "invalid_input",
                "method": method,
                "message": validation_err,
                "elapsed_time": 0.0,
            }

        # Klasické meranie času výpočtu v Pythone
        start_time = time.time()

        root_bounds = self._initial_bounds()
        nodes = [SudokuNode(id=0, parent=None, depth=0, branch_label="Koreň")]
        bounds_map: dict[int, list[tuple[float, float]]] = {0: root_bounds}

        stack = [0]
        visited = 0
        pruned = 0
        best_obj: float | None = None
        best_x: np.ndarray | None = None
        tol = 1e-6

        while stack:
            if visited >= node_limit:
                elapsed_time = time.time() - start_time
                return self._format_response(
                    status="node_limit",
                    message=f"Dosiahnutý limit uzlov ({node_limit}). Skúste inú účelovú funkciu.",
                    elapsed_time=elapsed_time,
                    visited=visited,
                    pruned=pruned,
                    best_obj=best_obj,
                    best_x=best_x,
                    nodes=nodes,
                )

            node_id = stack.pop()
            node = nodes[node_id]
            visited += 1
            node.visit_order = visited

            lp = linprog(
                c=self.c,
                A_eq=self.A_eq,
                b_eq=self.b_eq,
                bounds=bounds_map[node_id],
                method="highs",
            )

            if not lp.success:
                node.status = "infeasible"
                node.incumbent_after = best_obj
                pruned += 1
                continue

            x_lp = np.asarray(lp.x, dtype=float)
            bound = float(lp.fun)
            node.lp_bound = bound
            node.partial_grid = self._extract_grid(x_lp, threshold=0.999)

            # Orezanie hranicou
            if best_obj is not None and bound >= best_obj - tol:
                node.status = "pruned_by_bound"
                node.incumbent_after = best_obj
                pruned += 1
                continue

            branch_idx = self._select_branching_var(x_lp, tol=tol)

            # Celočíselné riešenie
            if branch_idx is None:
                node.partial_grid = self._extract_grid(x_lp, threshold=0.5)
                if best_obj is None or bound < best_obj - tol:
                    best_obj = bound
                    best_x = x_lp.copy()
                    node.status = "new_incumbent"
                else:
                    node.status = "integer"
                node.incumbent_after = best_obj

                # Pri min 0 stačí prvé prípustné celočíselné riešenie
                if self.objective_type == "zero":
                    break
                continue

            # Vetvenie na zlomkovej premennej x_{i,j,k}
            bi, bj, bk = self._idx_to_coords(branch_idx)
            node.status = "branched"
            node.branch_cell = [bi, bj]
            node.branch_digit = bk + 1
            node.branch_val = round(float(x_lp[branch_idx]), 3)
            node.incumbent_after = best_obj

            cur_bounds = bounds_map[node_id]

            # Ľavá vetva: x_{i,j,k} = 0
            left_bounds = list(cur_bounds)
            left_bounds[branch_idx] = (0.0, 0.0)
            left_id = len(nodes)
            left_node = SudokuNode(
                id=left_id,
                parent=node_id,
                depth=node.depth + 1,
                branch_label=f"R{bi + 1}S{bj + 1} ≠ {bk + 1}",
            )
            nodes.append(left_node)
            bounds_map[left_id] = left_bounds

            # Pravá vetva: x_{i,j,k} = 1 (ostatné číslice v políčku (bi, bj) sú 0)
            right_bounds = list(cur_bounds)
            right_feasible = True
            for k_other in range(9):
                idx_other = self._var_idx(bi, bj, k_other)
                lo, hi = cur_bounds[idx_other]
                target = 1.0 if k_other == bk else 0.0
                if target < lo - tol or target > hi + tol:
                    right_feasible = False
                    break
                right_bounds[idx_other] = (target, target)

            right_id = len(nodes)
            right_node = SudokuNode(
                id=right_id,
                parent=node_id,
                depth=node.depth + 1,
                branch_label=f"R{bi + 1}S{bj + 1} = {bk + 1}",
                status="pending" if right_feasible else "infeasible",
            )
            nodes.append(right_node)
            bounds_map[right_id] = right_bounds

            # DFS: najprv pridáme 0, potom 1 (aby sa vetva = 1 spracovala skôr)
            stack.append(left_id)
            if right_feasible:
                stack.append(right_id)
            else:
                pruned += 1

        elapsed_time = time.time() - start_time

        if best_x is None:
            return self._format_response(
                status="infeasible",
                message="Zadané Sudoku nemá žiadne prípustné riešenie.",
                elapsed_time=elapsed_time,
                visited=visited,
                pruned=pruned,
                best_obj=None,
                best_x=None,
                nodes=nodes,
            )

        return self._format_response(
            status="optimal",
            message="Optimálne riešenie nájdené.",
            elapsed_time=elapsed_time,
            visited=visited,
            pruned=pruned,
            best_obj=best_obj,
            best_x=best_x,
            nodes=nodes,
        )

    def _format_response(
        self,
        *,
        status: str,
        message: str,
        elapsed_time: float,
        visited: int,
        pruned: int,
        best_obj: float | None,
        best_x: np.ndarray | None,
        nodes: list[SudokuNode],
    ) -> dict:
        positions, leaf_count, max_depth = self._tree_layout(nodes)

        nodes_out = []
        for n in nodes:
            lx, ly = positions[n.id]
            nodes_out.append({
                "id": n.id,
                "parent": n.parent,
                "depth": n.depth,
                "layout_x": lx,
                "layout_y": ly,
                "branch_label": n.branch_label,
                "status": n.status,
                "status_label": STATUS_LABELS.get(n.status, n.status),
                "lp_bound": round(n.lp_bound, 4) if n.lp_bound is not None else None,
                "visit_order": n.visit_order,
                "branch_cell": n.branch_cell,
                "branch_digit": n.branch_digit,
                "branch_val": n.branch_val,
                "partial_grid": n.partial_grid,
                "incumbent_after": round(n.incumbent_after, 4) if n.incumbent_after is not None else None,
            })

        return {
            "status": status,
            "message": message,
            "method": "branch_and_bound",
            "objective_type": self.objective_type,
            "objective_value": round(best_obj, 4) if best_obj is not None else None,
            "solution": self._extract_grid(best_x, threshold=0.5) if best_x is not None else None,
            "elapsed_time": elapsed_time,
            "visited_nodes": visited,
            "pruned_nodes": pruned,
            "leaf_count": leaf_count,
            "max_depth": max_depth,
            "nodes": nodes_out,
        }


def solve_sudoku_ilp(grid: list[list[int]], **kwargs) -> dict:
    solver = SudokuSolver(grid=grid, **kwargs)
    return solver.solve()
