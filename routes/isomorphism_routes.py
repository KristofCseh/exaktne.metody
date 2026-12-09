from flask import Blueprint, jsonify, render_template, request
from solvers.graph_isomorphism import check_graph_isomorphism

isomorphism_bp = Blueprint("isomorphism", __name__)


@isomorphism_bp.route("/")
def index():
    return render_template("isomorphism.html")


@isomorphism_bp.route("/api/solve", methods=["POST"])
def api_solve():
    p = request.get_json(silent=True) or {}
    return jsonify({"ok": True, "data": check_graph_isomorphism(p.get("g1", []), p.get("g2", []))})
