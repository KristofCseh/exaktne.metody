from flask import Blueprint, jsonify, render_template, request
from solvers.knapsack import solve_knapsack

knapsack_bp = Blueprint("knapsack", __name__)


@knapsack_bp.route("/")
def index():
    return render_template("knapsack.html")


@knapsack_bp.route("/api/solve", methods=["POST"])
def api_solve():
    p = request.get_json(silent=True) or {}
    return jsonify({"ok": True, "data": solve_knapsack(p.get("weights", []), p.get("values", []), int(p.get("capacity", 0)))})
