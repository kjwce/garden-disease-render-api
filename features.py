from datetime import datetime
import numpy as np

WINDOW_SIZE = 48
MAX_GAP_SECONDS = 30  # Sensor dự kiến gửi mỗi 5 giây.
FEATURE_NAMES = ["high_humidity_hours", "low_light_hours",
                 "temperature_deviation_c", "closed_roof_humidity"]


def extract_features(logs):
    """Đặc trưng của đúng 48 mẫu mới nhất, không giả thành 24h."""
    if not isinstance(logs, list) or len(logs) < WINDOW_SIZE:
        raise ValueError(f"Cần ít nhất {WINDOW_SIZE} mẫu")

    t, values = [], []
    for row in logs:
        dt = datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("Timestamp phải có timezone")
        t.append(dt.timestamp())
        values.append([row["temp"], row["humid"], row["light"], row["roof_closed"]])

    order = np.argsort(t)[-WINDOW_SIZE:]
    t = np.asarray(t, float)[order]
    values = np.asarray(values, float)[order]
    if not np.isfinite(values).all():
        raise ValueError("Sensor thiếu dữ liệu hoặc không hữu hạn")
    gaps = np.diff(t)
    if np.any(gaps <= 0) or np.any(gaps > MAX_GAP_SECONDS):
        raise ValueError("Timestamp trùng hoặc gap quá 30 giây")

    temp, humid, light, roof = values.T
    if np.any((humid < 0) | (humid > 100)) or np.any(light < 0):
        raise ValueError("humid phải 0..100, light không âm")
    if not np.isin(roof, [0, 1]).all():
        raise ValueError("roof_closed phải bằng 0 hoặc 1")

    def continuous_hours(mask):
        if not mask[-1]:
            return 0.0
        i = len(t) - 1
        while i > 0 and mask[i-1]:
            i -= 1
        return float((t[-1]-t[i])/3600)

    temp_avg = np.average(temp[:-1], weights=gaps)
    closed_weights = gaps * roof[:-1]
    closed_humid = 0.0
    if closed_weights.sum() > 0:
        closed_humid = np.average(humid[:-1], weights=closed_weights)

    return np.array([continuous_hours(humid > 80),
                     continuous_hours(light < 1000),
                     abs(temp_avg-24), closed_humid])
