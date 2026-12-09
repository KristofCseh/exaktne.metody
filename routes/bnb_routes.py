from flask import Blueprint, jsonify, render_template, request

from solvers.branch_and_bound import (
    DEFAULT_EXAMPLE,
    branch_and_bound,
    build_problem,
    serialize_bnb_run,
)

bnb_bp = Blueprint("bnb", __name__)


@bnb_bp.route("/", methods=["GET"])
def index():
    return render_template("branch_and_bound.html", example=DEFAULT_EXAMPLE)


@bnb_bp.route("/api/solve", methods=["POST"])
def api_solve():
    payload = request.get_json(silent=True) or {}
    try:
        problem = build_problem(payload)
        result = branch_and_bound(**problem)
        return jsonify({"ok": True, "data": serialize_bnb_run(problem, result)})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
