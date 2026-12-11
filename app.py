import pickle
from pathlib import Path
from datetime import datetime
import numpy as np
from flask import Flask, jsonify, request
from features import extract_features, FEATURE_NAMES, WINDOW_SIZE

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8*1024*1024
with Path(__file__).with_name('model.pkl').open('rb') as f:
    model = pickle.load(f)


@app.get('/health')
def health():
    return jsonify(status='ok', window_size=WINDOW_SIZE)


@app.post('/predict')
def predict():
    try:
        logs = request.get_json()['logs']
        x = extract_features(logs)
        ordered = sorted(logs, key=lambda r: datetime.fromisoformat(
            r['ts'].replace('Z','+00:00')).timestamp())[-WINDOW_SIZE:]
        first,last = [datetime.fromisoformat(r['ts'].replace('Z','+00:00'))
                      for r in (ordered[0],ordered[-1])]
    except (TypeError,KeyError,ValueError,OverflowError) as exc:
        return jsonify(error=str(exc)),400
    risk = float(model.predict_proba(x))*100
    level = np.array(['Thấp','Trung bình','Cao'])[np.digitize(risk,[35,65])]
    contributions = model.contributions(x)
    return jsonify(risk=round(risk,2), probability_percent=round(risk,2),
                   level=str(level), features=dict(zip(FEATURE_NAMES,x.tolist())),
                   contributions=dict(zip(FEATURE_NAMES,contributions.tolist())),
                   intercept=float(model.b),logit=float(model.b+contributions.sum()),
                   metadata={'samples':WINDOW_SIZE,'span_minutes':(last-first).total_seconds()/60,
                             'first_at':first.isoformat(),'last_at':last.isoformat()},
                   note='48 mẫu gần nhất; nhãn mô phỏng, chưa xác thực bệnh thực tế.')
