from flask import Blueprint, render_template

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    modules = [
        {
            "title": "Metóda vetiev a hraníc (Branch & Bound)",
            "endpoint": "bnb.index",
            "desc": "dummy text"},
        {
            "title": "Metóda rezania rovín (Cutting Plane)",
            "endpoint": "cutting_plane.index",
            "desc": "dummy text"
        },
        {
            "title": "Sudoku",
            "endpoint": "sudoku.index",
            "desc": "dummy text"
        },
        {
            "title": "Úloha o batohu (0-1 Knapsack)",
            "endpoint": "knapsack.index",
            "desc": "dummy text"
        },
        {
            "title": "Grafový izomorfizmus",
            "endpoint": "isomorphism.index",
            "desc": "dummy text"
        }
    ]
    return render_template("index.html", modules=modules)
