import os
import sqlite3
from functools import wraps
from pathlib import Path

import numpy as np
from PIL import Image
from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
MODEL_PATH = BASE_DIR / "models" / "traffic_sign.keras"
DB_PATH = BASE_DIR / "traffic_sign.db"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-development-secret")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# GTSRB class names (class IDs 0-42)
CLASSES = [
    "Speed limit (20 km/h)", "Speed limit (30 km/h)", "Speed limit (50 km/h)",
    "Speed limit (60 km/h)", "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)", "Speed limit (120 km/h)",
    "No passing", "No passing for vehicles over 3.5 tons", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all speed and passing limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing by vehicles over 3.5 tons"
]

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )""")

init_db()

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_sign(image_path):
    if not MODEL_PATH.exists():
        raise RuntimeError("The CNN model has not been trained yet. Follow the README training steps.")
    # Lazy import keeps the login pages usable even before TensorFlow is installed.
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    image = Image.open(image_path).convert("RGB").resize((30, 30))
    array = np.asarray(image, dtype=np.float32)
    probabilities = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
    class_id = int(np.argmax(probabilities))
    return CLASSES[class_id], float(probabilities[class_id]) * 100

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not username or not email or len(password) < 6:
            flash("Enter all details. Password must contain at least 6 characters.", "danger")
            return render_template("register.html")
        try:
            with get_db() as db:
                db.execute("INSERT INTO users(username,email,password_hash) VALUES(?,?,?)",
                           (username, email, generate_password_hash(password)))
            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("That email is already registered.", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with get_db() as db:
            user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("home"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")

@app.route("/home")
@login_required
def home():
    return render_template("home.html", username=session.get("username"))

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        flash("Choose an image first.", "warning")
        return redirect(url_for("home"))
    if not allowed_file(uploaded.filename):
        flash("Please upload a PNG, JPG, JPEG, or BMP image.", "danger")
        return redirect(url_for("home"))

    filename = secure_filename(uploaded.filename)
    # Avoid overwriting another upload with the same filename.
    from uuid import uuid4
    saved_name = f"{uuid4().hex}_{filename}"
    path = UPLOAD_DIR / saved_name
    uploaded.save(path)
    try:
        label, confidence = predict_sign(path)
        return render_template("result.html", label=label, confidence=confidence,
                               image_url=url_for("static", filename=f"uploads/{saved_name}"))
    except Exception as exc:
        path.unlink(missing_ok=True)
        flash(str(exc), "danger")
        return redirect(url_for("home"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.errorhandler(413)
def too_large(_error):
    flash("Image is too large. Maximum upload size is 8 MB.", "danger")
    return redirect(url_for("home"))

if __name__ == "__main__":
    app.run(debug=True)
