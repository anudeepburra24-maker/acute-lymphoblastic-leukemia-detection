"""
Stage 8–11: Complete Flask Web Application for
Deep Learning-Based Detection of Acute Lymphoblastic Leukemia Using CNN.
"""

import json
import os
import secrets
import sqlite3
import uuid
from datetime import datetime
from functools import wraps

# Ensure writable cache directories for Keras & Matplotlib
os.environ.setdefault("KERAS_HOME", os.path.join(os.path.abspath(os.path.dirname(__file__)), ".keras"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.abspath(os.path.dirname(__file__)), ".mplconfig"))

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from config import Config
from model.cnn_model import validate_and_load_image
from model.predict import predictor

app = Flask(__name__)
app.config.from_object(Config)

# Ensure required runtime directories exist
os.makedirs(app.config["DATA_DIR"], exist_ok=True)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULTS_DIR"], exist_ok=True)


# ---------------------------------------------------------------------------
# Database (SQLite) Helpers
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(app.config["DATABASE_PATH"])
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Researcher',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                class_short TEXT NOT NULL,
                confidence REAL NOT NULL,
                prob_normal REAL NOT NULL,
                prob_leukemia REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


init_db()


# ---------------------------------------------------------------------------
# Security: CSRF Protection & Auth Decorator
# ---------------------------------------------------------------------------
def generate_csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


app.jinja_env.globals["csrf_token"] = generate_csrf_token


def verify_csrf() -> None:
    if request.method == "POST":
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        expected = session.get("_csrf_token")
        if not expected or not sent or not secrets.compare_digest(str(sent), str(expected)):
            flash("Security verification failed (invalid CSRF token). Please try again.", "danger")
            abort(403)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access this page.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


@app.context_processor
def inject_globals():
    return {
        "current_user": {
            "id": session.get("user_id"),
            "name": session.get("user_name"),
            "email": session.get("user_email"),
        }
        if "user_id" in session
        else None,
        "model_ready": predictor.is_model_available(),
    }


def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]
    )


def load_model_metrics() -> dict:
    path = app.config["METRICS_PATH"]
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_dataset_summary() -> dict:
    path = app.config["DATASET_SUMMARY_PATH"]
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Public Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    metrics = load_model_metrics()
    summary = load_dataset_summary()
    return render_template("index.html", metrics=metrics, summary=summary)


@app.route("/about")
def about():
    metrics = load_model_metrics()
    summary = load_dataset_summary()
    return render_template("about.html", metrics=metrics, summary=summary)


# ---------------------------------------------------------------------------
# Authentication Routes
# ---------------------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        verify_csrf()
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not full_name or len(full_name) < 2:
            flash("Please enter your full name (at least 2 characters).", "danger")
            return render_template("register.html")
        if not email or "@" not in email or "." not in email:
            flash("Please enter a valid email address.", "danger")
            return render_template("register.html")
        if len(password) < 8:
            flash("Password must be at least 8 characters long.", "danger")
            return render_template("register.html")
        if password != confirm:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")

        pw_hash = generate_password_hash(password)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with get_db() as conn:
                conn.execute(
                    "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (full_name, email, pw_hash, created_at),
                )
                conn.commit()
        except sqlite3.IntegrityError:
            flash("An account with this email already exists. Please sign in.", "warning")
            return render_template("register.html")

        flash("Account created successfully! Please sign in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        verify_csrf()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "danger")
            return render_template("login.html")

        session.clear()
        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]
        session["user_email"] = user["email"]
        session["_csrf_token"] = secrets.token_urlsafe(32)

        flash(f"Welcome back, {user['full_name']}!", "success")
        next_page = request.args.get("next")
        if next_page and next_page.startswith("/") and not next_page.startswith("//"):
            return redirect(next_page)
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    verify_csrf()
    session.clear()
    flash("You have been signed out securely.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Authenticated Application Routes
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    uid = session["user_id"]
    with get_db() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ?", (uid,)
        ).fetchone()[0]
        normal_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ? AND class_short = 'Normal'",
            (uid,),
        ).fetchone()[0]
        leukemia_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ? AND class_short = 'Leukemia'",
            (uid,),
        ).fetchone()[0]
        recent = conn.execute(
            "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 6",
            (uid,),
        ).fetchall()

    metrics = load_model_metrics()
    summary = load_dataset_summary()
    return render_template(
        "dashboard.html",
        total=total,
        normal_count=normal_count,
        leukemia_count=leukemia_count,
        recent=recent,
        metrics=metrics,
        summary=summary,
    )


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        verify_csrf()
        if "image" not in request.files:
            flash("No image file selected.", "danger")
            return redirect(request.url)

        file = request.files["image"]
        if not file or file.filename == "":
            flash("Please choose a blood cell image to upload.", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Unsupported file format. Only JPG, JPEG, and PNG images are allowed.", "danger")
            return redirect(request.url)

        if not predictor.is_model_available():
            flash("The CNN model is not trained yet. Please run `python -m model.train` first.", "danger")
            return redirect(request.url)

        raw_bytes = file.read()
        if not raw_bytes:
            flash("Uploaded file is empty.", "danger")
            return redirect(request.url)

        # Validate actual image content (prevents disguised malicious files)
        try:
            pil_img = validate_and_load_image(raw_bytes)
        except ValueError as exc:
            flash(f"Invalid image file: {exc}", "danger")
            return redirect(request.url)

        # Run genuine CNN prediction
        try:
            result = predictor.predict(raw_bytes)
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "danger")
            return redirect(request.url)

        # Save validated image securely inside private data/uploads/
        orig_name = secure_filename(file.filename) or "cell_image.png"
        ext = orig_name.rsplit(".", 1)[1].lower() if "." in orig_name else "png"
        if ext not in app.config["ALLOWED_EXTENSIONS"]:
            ext = "png"
        stored_name = f"{uuid.uuid4().hex}.{ext}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)
        if ext in ("jpg", "jpeg"):
            pil_img.save(save_path, format="JPEG", quality=92)
        else:
            pil_img.save(save_path, format="PNG")

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with get_db() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    user_id, original_filename, stored_filename,
                    predicted_class, class_short, confidence,
                    prob_normal, prob_leukemia, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session["user_id"],
                    orig_name,
                    stored_name,
                    result["predicted_class"],
                    result["class_short"],
                    result["confidence"],
                    result["prob_normal"],
                    result["prob_leukemia"],
                    created_at,
                ),
            )
            conn.commit()
            pred_id = cur.lastrowid

        return redirect(url_for("result", prediction_id=pred_id))

    return render_template("upload.html")


@app.route("/result/<int:prediction_id>")
@login_required
def result(prediction_id: int):
    with get_db() as conn:
        pred = conn.execute(
            "SELECT * FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, session["user_id"]),
        ).fetchone()
    if pred is None:
        abort(404)
    return render_template("result.html", pred=pred)


@app.route("/history")
@login_required
def history():
    filter_class = request.args.get("class", "").strip()
    query = "SELECT * FROM predictions WHERE user_id = ?"
    params = [session["user_id"]]
    if filter_class in ("Normal", "Leukemia"):
        query += " AND class_short = ?"
        params.append(filter_class)
    query += " ORDER BY id DESC"

    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()

    return render_template("history.html", rows=rows, filter_class=filter_class)


@app.route("/history/delete/<int:prediction_id>", methods=["POST"])
@login_required
def delete_prediction(prediction_id: int):
    verify_csrf()
    with get_db() as conn:
        pred = conn.execute(
            "SELECT stored_filename FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, session["user_id"]),
        ).fetchone()
        if pred is None:
            flash("Prediction record not found.", "warning")
            return redirect(url_for("history"))
        conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, session["user_id"]),
        )
        conn.commit()

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], os.path.basename(pred["stored_filename"]))
    if os.path.isfile(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass

    flash("Prediction deleted from history.", "success")
    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
@login_required
def clear_history():
    verify_csrf()
    with get_db() as conn:
        rows = conn.execute(
            "SELECT stored_filename FROM predictions WHERE user_id = ?",
            (session["user_id"],),
        ).fetchall()
        conn.execute("DELETE FROM predictions WHERE user_id = ?", (session["user_id"],))
        conn.commit()

    for row in rows:
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], os.path.basename(row["stored_filename"]))
        if os.path.isfile(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

    flash("All prediction history cleared.", "info")
    return redirect(url_for("history"))


@app.route("/uploads/<int:prediction_id>")
@login_required
def serve_upload(prediction_id: int):
    """Authorized-only image serving: users can only view their own uploads."""
    with get_db() as conn:
        pred = conn.execute(
            "SELECT stored_filename FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, session["user_id"]),
        ).fetchone()
    if pred is None:
        abort(404)
    safe_name = os.path.basename(pred["stored_filename"])
    full_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    if not os.path.isfile(full_path):
        abort(404)
    return send_file(full_path)


@app.route("/model-results/<filename>")
def serve_model_result(filename: str):
    """Serve generated evaluation plots (accuracy, loss, confusion matrix)."""
    allowed = {"accuracy_curve.png", "loss_curve.png", "confusion_matrix.png"}
    safe = os.path.basename(filename)
    if safe not in allowed:
        abort(404)
    path = os.path.join(app.config["RESULTS_DIR"], safe)
    if not os.path.isfile(path):
        abort(404)
    return send_from_directory(app.config["RESULTS_DIR"], safe)


@app.route("/api/analytics")
@login_required
def api_analytics():
    """Return real prediction distribution and model evaluation metrics for Chart.js."""
    uid = session["user_id"]
    with get_db() as conn:
        normal = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ? AND class_short = 'Normal'",
            (uid,),
        ).fetchone()[0]
        leukemia = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ? AND class_short = 'Leukemia'",
            (uid,),
        ).fetchone()[0]
        recent_rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day,
                   SUM(CASE WHEN class_short = 'Normal' THEN 1 ELSE 0 END) AS normal_cnt,
                   SUM(CASE WHEN class_short = 'Leukemia' THEN 1 ELSE 0 END) AS leukemia_cnt
            FROM predictions
            WHERE user_id = ?
            GROUP BY day
            ORDER BY day ASC
            LIMIT 14
            """,
            (uid,),
        ).fetchall()

    metrics = load_model_metrics()
    return jsonify(
        {
            "distribution": {"normal": normal, "leukemia": leukemia},
            "timeline": {
                "labels": [r["day"] for r in recent_rows],
                "normal": [r["normal_cnt"] for r in recent_rows],
                "leukemia": [r["leukemia_cnt"] for r in recent_rows],
            },
            "model_metrics": metrics,
        }
    )


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(403)
def forbidden(_error):
    return render_template("base.html", error_code=403, error_message="Forbidden — Invalid security token or unauthorized access."), 403


@app.errorhandler(404)
def not_found(_error):
    return render_template("base.html", error_code=404, error_message="The requested page or resource was not found."), 404


@app.errorhandler(413)
def too_large(_error):
    flash("Uploaded file is too large. Maximum allowed size is 10 MB.", "danger")
    return redirect(url_for("upload"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug)
