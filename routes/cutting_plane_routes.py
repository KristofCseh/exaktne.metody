from flask import Blueprint, jsonify, render_template, request
from solvers.cutting_plane import solve_cutting_plane

cutting_plane_bp = Blueprint("cutting_plane", __name__)


@cutting_plane_bp.route("/")
def index():
    return render_template("cutting_plane.html")


@cutting_plane_bp.route("/api/solve", methods=["POST"])
def api_solve():
    return jsonify({"ok": True, "data": solve_cutting_plane(request.get_json(silent=True) or {})})
