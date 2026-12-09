"""Metóda vetiev a hraníc (Branch and Bound) pre čisté celočíselné programovanie."""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog


DEFAULT_EXAMPLE = {
    "c": "5, 4",
    "A_ub": "6, 4\n1, 2\n-1, 1",
    "b_ub": "24, 6, 1",
    "maximize": "Maximalizácia",
    "node_limit": "10000",
}

STATUS_LABELS = {
    "branched": "vetvenie",
    "new_incumbent": "nové najlepšie",
    "integer": "celočíselné",
    "pruned_by_bound": "orezané hranicou",
    "infeasible": "neprípustné",
    "pending": "čaká",
    "lp_unbounded": "LP neobmedzená",
    "solver_error": "chyba riešiča",
}


@dataclass
class Node:
    id: int
    parent: int | None
    depth: int
    bounds: list[tuple[float, float | None]]
    branch_label: str = ""
    status: str = "pending"
    lp_bound: float | None = None
    lp_solution: list[float] | None = None
    branch_var: int | None = None
    visit_order: int | None = None
    incumbent_after: float | None = None
    integer_value: float | None = None


@dataclass
class BnBResult:
    status: str
    objective: float | None
    x: list[float] | None
    visited_nodes: int
    nodes: list[Node] = field(default_factory=list)


def branch_and_bound(
    c: list[float],
    A_ub: list[list[float]] | None = None,
    b_ub: list[float] | None = None,
    *,
    maximize: bool = True,
    tol: float = 1e-7,
    node_limit: int = 10000,
) -> BnBResult:
    """Rieši úlohu: max/min c^T x  za podmienok  A_ub * x <= b_ub,  x >= 0,  x in Z^n."""
    c_arr = np.asarray(c, dtype=float)
    n = len(c_arr)

    Au = np.asarray(A_ub, dtype=float) if A_ub is not None else None
    bu = np.asarray(b_ub, dtype=float) if b_ub is not None else None

    root_bounds: list[tuple[float, float | None]] = [(0.0, None) for _ in range(n)]

    nodes = [Node(id=0, parent=None, depth=0, bounds=root_bounds)]
    stack = [0]
    visited = 0
    best_val: float | None = None
    best_x: list[float] | None = None

    while stack:
        if visited >= node_limit:
            return BnBResult("node_limit", best_val, best_x, visited, nodes)

        node = nodes[stack.pop()]
        visited += 1
        node.visit_order = visited

        # 1. Spojitá relaxácia (LP)
        lp = linprog(
            -c_arr if maximize else c_arr,
            A_ub=Au,
            b_ub=bu,
            bounds=node.bounds,
            method="highs",
        )

        if lp.status == 2:
            node.status = "infeasible"
            node.incumbent_after = best_val
            continue
        if lp.status == 3:
            node.status = "lp_unbounded"
            node.incumbent_after = best_val
            return BnBResult("lp_unbounded", best_val, best_x, visited, nodes)
        if not lp.success:
            node.status = "solver_error"
            node.incumbent_after = best_val
            return BnBResult("solver_error", best_val, best_x, visited, nodes)

        x_lp = np.asarray(lp.x, dtype=float)
        bound = float(c_arr @ x_lp)
        node.lp_solution = [float(v) for v in x_lp]
        node.lp_bound = bound

        # 2. Orezanie hranicou
        if best_val is not None:
            worse = (bound <= best_val + tol) if maximize else (bound >= best_val - tol)
            if worse:
                node.status = "pruned_by_bound"
                node.incumbent_after = best_val
                continue

        # 3. Kontrola celočíselnosti
        fractional = [j for j in range(n) if abs(x_lp[j] - round(float(x_lp[j]))) > tol]
        if not fractional:
            x_int = [float(round(float(v))) for v in x_lp]
            val = float(c_arr @ np.asarray(x_int))
            node.integer_value = val

            is_better = best_val is None or (
                val > best_val + tol if maximize else val < best_val - tol
            )
            if is_better:
                best_val = val
                best_x = x_int
                node.status = "new_incumbent"
            else:
                node.status = "integer"

            node.incumbent_after = best_val
            continue

        # 4. Vetvenie
        j = max(fractional, key=lambda k: abs(float(x_lp[k]) - round(float(x_lp[k]))))
        node.branch_var = j
        node.status = "branched"

        floor_val = math.floor(float(x_lp[j]))
        ceil_val = floor_val + 1
        lo, hi = node.bounds[j]

        left_bounds = list(node.bounds)
        left_bounds[j] = (lo, float(floor_val) if hi is None else min(hi, float(floor_val)))

        right_bounds = list(node.bounds)
        right_bounds[j] = (max(lo, float(ceil_val)), hi)

        left_child = Node(
            id=len(nodes),
            parent=node.id,
            depth=node.depth + 1,
            bounds=left_bounds,
            branch_label=f"x{j + 1} <= {floor_val}",
        )
        right_child = Node(
            id=len(nodes) + 1,
            parent=node.id,
            depth=node.depth + 1,
            bounds=right_bounds,
            branch_label=f"x{j + 1} >= {ceil_val}",
        )

        for child in (left_child, right_child):
            c_lo, c_hi = child.bounds[j]
            if c_hi is not None and c_lo > c_hi:
                child.status = "infeasible"
            nodes.append(child)

        if right_child.status == "pending":
            stack.append(right_child.id)
        if left_child.status == "pending":
            stack.append(left_child.id)

        node.incumbent_after = best_val

    final_status = "optimal" if best_x is not None else "infeasible"
    return BnBResult(final_status, best_val, best_x, visited, nodes)


def _split_numbers(text: str) -> list[float]:
    parts = [p.strip() for p in re.split(r"[,\s]+", text.strip()) if p.strip()]
    try:
        return [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError("Vstupy môžu obsahovať iba čísla oddelené čiarkou alebo medzerou.") from exc


def build_problem(form: dict) -> dict:
    c_raw = str(form.get("c", "")).strip()
    if not c_raw:
        raise ValueError("Zadajte koeficienty cieľovej funkcie c.")
    c = _split_numbers(c_raw)
    n = len(c)

    a_raw = str(form.get("A_ub", "")).strip()
    b_raw = str(form.get("b_ub", "")).strip()

    if bool(a_raw) != bool(b_raw):
        raise ValueError("Zadajte maticu A aj pravé strany b spolu.")

    A_ub = None
    b_ub = None
    if a_raw:
        A_ub = [_split_numbers(line) for line in a_raw.splitlines() if line.strip()]
        b_ub = _split_numbers(b_raw)
        if any(len(row) != n for row in A_ub):
            raise ValueError(f"Každý riadok matice A musí mať {n} čísel.")
        if len(b_ub) != len(A_ub):
            raise ValueError(f"Vektor b musí mať {len(A_ub)} prvkov (rovnaký počet ako riadkov v A).")

    try:
        node_limit = int(form.get("node_limit", 10000))
    except ValueError as exc:
        raise ValueError("Limit uzlov musí byť celé číslo.") from exc
    if node_limit < 1:
        raise ValueError("Limit uzlov musí byť aspoň 1.")

    return {
        "c": c,
        "A_ub": A_ub,
        "b_ub": b_ub,
        "maximize": str(form.get("maximize", "Maximalizácia")) == "Maximalizácia",
        "node_limit": node_limit,
    }


def _tree_layout(nodes: list[Node]) -> tuple[dict[int, tuple[float, float]], int, int]:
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


def _polygon_2d(A_ub: list[list[float]] | None, b_ub: list[float] | None, bounds: list[tuple[float, float | None]]) -> list[list[float]]:
    ineqs: list[tuple[np.ndarray, float]] = []
    if A_ub is not None and b_ub is not None:
        for a, b in zip(A_ub, b_ub):
            ineqs.append((np.asarray(a, dtype=float), float(b)))

    for j in range(2):
        lo, hi = bounds[j]
        v_lo = np.zeros(2)
        v_lo[j] = -1.0
        ineqs.append((v_lo, -float(lo)))
        if hi is not None:
            v_hi = np.zeros(2)
            v_hi[j] = 1.0
            ineqs.append((v_hi, float(hi)))

    vertices: list[np.ndarray] = []
    for (a1, b1), (a2, b2) in itertools.combinations(ineqs, 2):
        mat = np.vstack([a1, a2])
        if abs(float(np.linalg.det(mat))) < 1e-8:
            continue
        pt = np.linalg.solve(mat, np.array([b1, b2], dtype=float))
        if all(float(a @ pt) <= b + 1e-7 for a, b in ineqs):
            if not any(np.linalg.norm(pt - q, ord=np.inf) < 1e-6 for q in vertices):
                vertices.append(pt)

    if len(vertices) < 3:
        return []

    pts = np.asarray(vertices)
    center = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
    return [[float(p[0]), float(p[1])] for p in pts[order]]


def serialize_bnb_run(problem: dict, result: BnBResult) -> dict:
    positions, leaf_count, max_depth = _tree_layout(result.nodes)
    is_2d = len(problem["c"]) == 2

    nodes_out = []
    for node in result.nodes:
        lx, ly = positions[node.id]
        poly = _polygon_2d(problem["A_ub"], problem["b_ub"], node.bounds) if is_2d else []
        nodes_out.append({
            "id": node.id,
            "parent": node.parent,
            "layout_x": lx,
            "layout_y": ly,
            "branch_label": node.branch_label,
            "status": node.status,
            "status_label": STATUS_LABELS.get(node.status, node.status),
            "lp_bound": node.lp_bound,
            "lp_solution": node.lp_solution,
            "visit_order": node.visit_order,
            "incumbent_after": node.incumbent_after,
            "integer_value": node.integer_value,
            "polygon_2d": poly,
        })

    geometry_2d = None
    if is_2d:
        root_poly = nodes_out[0]["polygon_2d"]
        coords = list(root_poly)
        for n in nodes_out:
            if n["lp_solution"] is not None:
                coords.append(n["lp_solution"][:2])
        if result.x is not None:
            coords.append(result.x[:2])

        xs = [p[0] for p in coords] or [0.0, 5.0]
        ys = [p[1] for p in coords] or [0.0, 5.0]
        max_x = max(4.0, max(xs))
        max_y = max(4.0, max(ys))
        limits = [-0.6, max_x + 0.8, -0.6, max_y + 0.8]
        geometry_2d = {"limits": limits, "root_polygon": root_poly}

    return {
        "status": result.status,
        "objective": result.objective,
        "x": result.x,
        "visited_nodes": result.visited_nodes,
        "leaf_count": leaf_count,
        "max_depth": max_depth,
        "is_2d": is_2d,
        "geometry_2d": geometry_2d,
        "nodes": nodes_out,
    }
