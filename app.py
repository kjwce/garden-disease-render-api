import pickle
from pathlib import Path
import numpy as np
from flask import Flask, jsonify, request
from features import extract_features, FEATURE_NAMES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Chỉ nạp model tin cậy do train.py tạo; không train trong API.
with Path(__file__).with_name("model.pkl").open("rb") as f:
    model = pickle.load(f)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    try:
        body = request.get_json()
        x = extract_features(body["logs"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return jsonify(error=str(error)), 400

    probability = float(model.predict_proba(x)) * 100
    contributions = model.contributions(x)
    level = np.array(["Thấp", "Trung bình", "Cao"])[
        np.digitize(probability, [35, 65])]

    return jsonify(
        risk=round(probability, 2),
        probability_percent=round(probability, 2),
        level=str(level),
        features=dict(zip(FEATURE_NAMES, x.tolist())),
        contributions=dict(zip(FEATURE_NAMES, contributions.tolist())),
        intercept=float(model.b),
        logit=float(model.b + contributions.sum()),
        contribution_unit="logit, không phải điểm /35 /15 /20 /30",
        note="Model huấn luyện từ nhãn mô phỏng; chưa xác thực bệnh thực tế."
    )
