from flask import Flask

from routes.main_routes import main_bp
from routes.bnb_routes import bnb_bp
from routes.cutting_plane_routes import cutting_plane_bp
from routes.sudoku_routes import sudoku_bp
from routes.knapsack_routes import knapsack_bp
from routes.isomorphism_routes import isomorphism_bp


def create_app() -> Flask:
    app = Flask(__name__)

    app.register_blueprint(main_bp)
    app.register_blueprint(bnb_bp, url_prefix="/branch-and-bound")
    app.register_blueprint(cutting_plane_bp, url_prefix="/cutting-plane")
    app.register_blueprint(sudoku_bp, url_prefix="/sudoku")
    app.register_blueprint(knapsack_bp, url_prefix="/knapsack")
    app.register_blueprint(isomorphism_bp, url_prefix="/grafovy-izomorfizmus")

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
