from flask import Blueprint, jsonify, render_template, request

from solvers.sudoku import PRESET_PUZZLES, SudokuSolver

sudoku_bp = Blueprint("sudoku", __name__)


@sudoku_bp.route("/", methods=["GET"])
def index():
    return render_template("sudoku.html", presets=PRESET_PUZZLES)


@sudoku_bp.route("/api/solve", methods=["POST"])
def api_solve():
    try:
        payload = request.get_json(silent=True) or {}
        raw_grid = payload.get("grid")
        method = str(payload.get("method", "branch_and_bound"))
        objective_type = str(payload.get("objective_type", "zero"))

        try:
            seed = int(payload.get("seed", 42))
        except (ValueError, TypeError):
            seed = 42

        try:
            node_limit = max(1, min(10000, int(payload.get("node_limit", 2500))))
        except (ValueError, TypeError):
            node_limit = 2500

        try:
            wi = float(payload.get("w_row", 1.0))
            wj = float(payload.get("w_col", 1.0))
            wk = float(payload.get("w_digit", 1.0))
        except (ValueError, TypeError):
            wi, wj, wk = 1.0, 1.0, 1.0

        if not isinstance(raw_grid, list) or len(raw_grid) != 9 or any(
            not isinstance(row, list) or len(row) != 9 for row in raw_grid
        ):
            return jsonify({"ok": False, "error": "Neplatný formát mriežky 9x9."}), 400

        try:
            clean_grid = [[int(cell) if cell not in (None, "") else 0 for cell in row] for row in raw_grid]
        except (ValueError, TypeError):
            return jsonify({"ok": False, "error": "Mriežka môže obsahovať iba číslice 0 až 9."}), 400

        solver = SudokuSolver(
            grid=clean_grid,
            objective_type=objective_type,
            seed=seed,
            custom_weights=(wi, wj, wk),
        )
        result = solver.solve(method=method, node_limit=node_limit)
        return jsonify({"ok": True, "data": result})

    except Exception as exc:
        return jsonify({"ok": False, "error": f"Chyba servera: {exc}"}), 500
