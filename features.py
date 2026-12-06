from datetime import datetime
import numpy as np

FEATURE_NAMES = [
    "high_humidity_hours",
    "low_light_hours",
    "temperature_deviation_c",
    "closed_roof_humidity"
]


def extract_features(logs):
    """Nhận log thô 24h, trả bốn đặc trưng; dùng chung cho train và API.

    Mỗi mẫu giữ giá trị đến mẫu sau. Timestamp ISO có timezone.
    Cho phép tối đa 30 phút giữa hai mẫu. Không bịa thời gian sau mẫu cuối.
    """
    if not isinstance(logs, list) or len(logs) < 2:
        raise ValueError("Cần mảng logs có ít nhất hai dòng")

    times, values = [], []
    for row in logs:
        dt = datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("ts phải có múi giờ, ví dụ +00:00")
        times.append(dt.timestamp())
        values.append([row["temp"], row["humid"], row["light"], row["roof_closed"]])

    t = np.asarray(times, dtype=float)
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("Sensor thiếu giá trị hoặc không hữu hạn")

    order = np.argsort(t)
    t, v = t[order], v[order]
    gap = np.diff(t)
    if np.any(gap <= 0) or np.any(gap > 1800):
        raise ValueError("Timestamp trùng hoặc mất dữ liệu quá 30 phút")

    start = t[-1] - 24 * 3600
    if t[0] > start:
        raise ValueError("Chưa đủ 24 giờ dữ liệu")

    temp, humid, light, roof = v.T
    if np.any((humid < 0) | (humid > 100)) or np.any(light < 0):
        raise ValueError("humid phải trong 0..100, light không âm")
    if not np.isin(roof, [0, 1]).all():
        raise ValueError("roof_closed phải là 0 hoặc 1")

    # Chỉ tính đúng 24h cuối, dù có thêm mẫu đệm ở đầu.
    durations = np.maximum(0, t[1:] - np.maximum(t[:-1], start))

    def continuous_hours(mask):
        # Đi ngược từ mẫu cuối, dừng ở lần đầu điều kiện không đúng.
        if not mask[-1]:
            return 0.0
        i = len(t) - 1
        while i >= 0 and mask[i] and t[i] > start:
            i -= 1
        if i < 0 or (mask[i] and t[i] <= start):
            return 24.0
        first = max(i + 1, 0)
        return max(0., t[-1] - max(t[first], start)) / 3600

    humidity_hours = continuous_hours(humid > 80)
    dark_hours = continuous_hours(light < 1000)
    temp_average = np.average(temp[:-1], weights=durations)
    temp_deviation = abs(temp_average - 24)

    closed_durations = durations * roof[:-1]
    # Không có khoảng mái đóng: dùng 0 làm quy ước, giống cả train và API.
    roof_humidity = 0.0
    if closed_durations.sum() > 0:
        roof_humidity = np.average(humid[:-1], weights=closed_durations)

    return np.array([humidity_hours, dark_hours, temp_deviation, roof_humidity])
