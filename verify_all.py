"""
Stage 12: Automated end-to-end verification suite for ALL-CNN Detect.
Run with: .venv\\Scripts\\python.exe verify_all.py
"""

import io
import json
import os
import re
import tempfile

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE_DIR, ".mplconfig"))

import numpy as np
from PIL import Image

from config import Config


def extract_csrf(html: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert m, "CSRF token not found in form HTML"
    return m.group(1)


def run_all_tests():
    passed = []

    def check(name, fn):
        fn()
        passed.append(name)
        print(f"[PASS] {name}")

    # 1. Environment & package imports
    def test_imports():
        import tensorflow, keras, cv2, flask, sklearn, matplotlib, pyarrow  # noqa: F401
    check("1. Python environment & package imports", test_imports)

    # 2. Dataset summary & zero patient leakage
    def test_dataset():
        assert os.path.isfile(Config.DATASET_SUMMARY_PATH), "dataset_summary.json missing"
        with open(Config.DATASET_SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
        p = summary["patients_by_split"]
        tr, va, te = set(p["train"]), set(p["validation"]), set(p["test"])
        assert tr.isdisjoint(va), "Patient leakage between train and validation!"
        assert tr.isdisjoint(te), "Patient leakage between train and test!"
        assert va.isdisjoint(te), "Patient leakage between validation and test!"
        for sp in ("train", "validation", "test"):
            for cls in ("Normal", "Leukemia"):
                d = os.path.join(Config.DATASET_DIR, sp, cls)
                files = [x for x in os.listdir(d) if x.lower().endswith((".jpg", ".jpeg", ".png"))]
                assert len(files) > 0, f"Empty folder: {d}"
    check("2. Dataset extraction, classes & zero patient leakage", test_dataset)

    # 3. Preprocessing & invalid image handling
    def test_preprocessing():
        from model.cnn_model import preprocess_image_for_prediction
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (100, 120, 200)).save(buf, format="PNG")
        arr = preprocess_image_for_prediction(buf.getvalue())
        assert arr.shape == (1, Config.IMG_HEIGHT, Config.IMG_WIDTH, 3)
        assert arr.dtype == np.float32
        assert 0.0 <= arr.min() and arr.max() <= 1.0

        try:
            preprocess_image_for_prediction(b"not an image at all")
            raise AssertionError("Should have rejected invalid bytes")
        except ValueError:
            pass
    check("3. Image preprocessing & invalid image rejection", test_preprocessing)

    # 4. Trained model existence, loading & real test-image prediction
    def test_model_and_predict():
        assert os.path.isfile(Config.MODEL_PATH), "Trained model missing"
        assert os.path.isfile(Config.METRICS_PATH), "evaluation_metrics.json missing"
        for plot in ("accuracy_curve.png", "loss_curve.png", "confusion_matrix.png", "classification_report.txt"):
            assert os.path.isfile(os.path.join(Config.RESULTS_DIR, plot)), f"Missing {plot}"

        from model.predict import predictor
        test_dir = os.path.join(Config.TEST_DIR, "Normal")
        sample_img = os.path.join(test_dir, os.listdir(test_dir)[0])
        res = predictor.predict(sample_img)
        assert res["class_short"] in ("Normal", "Leukemia")
        assert 0.0 <= res["confidence"] <= 100.0
        assert abs((res["prob_normal"] + res["prob_leukemia"]) - 100.0) < 0.2
    check("4. Trained CNN model load, metrics & real prediction", test_model_and_predict)

    # 5. Flask backend E2E (auth, CSRF, dashboard, upload, invalid upload, history, delete, analytics, logout)
    def test_flask_e2e():
        import app as flask_module
        app = flask_module.app

        # Use an isolated temporary database & upload directory so we don't pollute user data
        with tempfile.TemporaryDirectory() as tmpdir:
            app.config["TESTING"] = True
            app.config["DATABASE_PATH"] = os.path.join(tmpdir, "test.db")
            app.config["UPLOAD_FOLDER"] = os.path.join(tmpdir, "uploads")
            os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
            flask_module.init_db()

            client = app.test_client()

            # Public pages
            assert client.get("/").status_code == 200
            assert client.get("/about").status_code == 200
            assert client.get("/model-results/confusion_matrix.png").status_code == 200

            # Auth guard
            assert client.get("/dashboard").status_code == 302
            assert client.get("/upload").status_code == 302
            assert client.get("/history").status_code == 302

            # Register
            reg_page = client.get("/register")
            assert reg_page.status_code == 200
            csrf = extract_csrf(reg_page.get_data(as_text=True))
            resp = client.post("/register", data={
                "csrf_token": csrf,
                "full_name": "Test Researcher",
                "email": "test@example.com",
                "password": "StrongPassword123!",
                "confirm_password": "StrongPassword123!",
            }, follow_redirects=True)
            assert resp.status_code == 200
            assert "Account created" in resp.get_data(as_text=True)

            # Login
            login_page = client.get("/login")
            csrf = extract_csrf(login_page.get_data(as_text=True))
            resp = client.post("/login", data={
                "csrf_token": csrf,
                "email": "test@example.com",
                "password": "StrongPassword123!",
            }, follow_redirects=True)
            assert resp.status_code == 200
            assert "Medical AI Dashboard" in resp.get_data(as_text=True)

            # Analytics API
            api_resp = client.get("/api/analytics")
            assert api_resp.status_code == 200
            api_json = api_resp.get_json()
            assert "distribution" in api_json and "model_metrics" in api_json

            # Invalid image upload rejected
            up_page = client.get("/upload")
            csrf = extract_csrf(up_page.get_data(as_text=True))
            bad_resp = client.post("/upload", data={
                "csrf_token": csrf,
                "image": (io.BytesIO(b"fake image bytes"), "bad.png"),
            }, content_type="multipart/form-data", follow_redirects=True)
            assert "Invalid image file" in bad_resp.get_data(as_text=True)

            # Valid genuine test image upload & prediction
            sample_dir = os.path.join(Config.TEST_DIR, "Leukemia")
            sample_path = os.path.join(sample_dir, os.listdir(sample_dir)[0])
            with open(sample_path, "rb") as f:
                img_bytes = f.read()
            up_resp = client.post("/upload", data={
                "csrf_token": csrf,
                "image": (io.BytesIO(img_bytes), "sample_cell.jpg"),
            }, content_type="multipart/form-data", follow_redirects=True)
            assert up_resp.status_code == 200
            html = up_resp.get_data(as_text=True)
            assert "CNN Analysis Result" in html
            assert "Class Probability Breakdown" in html

            # History lists the uploaded prediction
            hist_resp = client.get("/history")
            hist_html = hist_resp.get_data(as_text=True)
            assert hist_resp.status_code == 200
            assert "sample_cell.jpg" in hist_html

            # Authorized thumbnail serving works
            m = re.search(r'/uploads/(\d+)', hist_html)
            assert m, "Thumbnail URL missing in history"
            pred_id = m.group(1)
            assert client.get(f"/uploads/{pred_id}").status_code == 200

            # Delete prediction
            csrf = extract_csrf(hist_html)
            del_resp = client.post(f"/history/delete/{pred_id}", data={"csrf_token": csrf}, follow_redirects=True)
            assert del_resp.status_code == 200
            assert "Prediction deleted" in del_resp.get_data(as_text=True)
            assert client.get(f"/uploads/{pred_id}").status_code == 404

            # Logout
            dash_html = client.get("/dashboard").get_data(as_text=True)
            csrf = extract_csrf(dash_html)
            out_resp = client.post("/logout", data={"csrf_token": csrf}, follow_redirects=True)
            assert out_resp.status_code == 200
            assert client.get("/dashboard").status_code == 302
    check("5. Flask E2E auth, CSRF, upload, prediction, history, delete & logout", test_flask_e2e)

    print(f"\nALL {len(passed)} END-TO-END CHECKS PASSED.")


if __name__ == "__main__":
    run_all_tests()
