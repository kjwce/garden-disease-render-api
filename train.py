import pickle
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from features import extract_features
from model import LogisticRegression

ROOT = Path(__file__).resolve().parent

# Nhiệt độ nền, biên độ ngày đêm, hệ số nắng, ẩm nền, xác suất có đợt mưa.
REGIMES = {
    "nang_kho": (31, 4.0, .95, 62, .05),
    "nhieu_may": (28, 2.5, .50, 72, .20),
    "mua": (26, 2.0, .25, 82, .90),
    "nom_am": (27, 1.5, .60, 80, .10)
}
NAMES = list(REGIMES)
TRANS = np.array([
    [.55, .25, .05, .15],
    [.20, .35, .30, .15],
    [.05, .30, .45, .20],
    [.15, .25, .20, .40]
])


def ar1(rng, n, phi, sigma):
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = phi * noise[i-1] + rng.normal(0, sigma)
    return noise


def simulate_episode(rng, episode_id):
    """Một episode độc lập, liên tục 4 ngày, 15 phút/mẫu."""
    days, per_day = 4, 96
    n = days * per_day + 1  # Bao gồm mốc cuối, không thiếu 15 phút.
    hours = np.arange(n) / 4
    states = np.empty(days, dtype=int)
    states[0] = rng.integers(4)
    for d in range(1, days):
        states[d] = rng.choice(4, p=TRANS[states[d-1]])

    day_index = np.minimum(np.arange(n) // per_day, days-1)
    settings = np.array(list(REGIMES.values()))[states[day_index]]
    base_temp, amplitude, sun_factor, base_humid, rain_probability = settings.T

    rain = np.zeros(n, dtype=bool)
    for d in range(days):
        regime = REGIMES[NAMES[states[d]]]
        if rng.random() < regime[4]:
            start = d*24 + rng.uniform(0, 20)
            duration = rng.uniform(1, 5)
            rain |= (hours >= start) & (hours < start + duration)

    # Nhiễu kéo dài xuyên ngày, không reset mỗi nửa đêm.
    temp = (base_temp + amplitude*np.sin((hours-9)/24*2*np.pi)
            + ar1(rng, n, .95, .15) - 3*rain)
    humid = np.clip(base_humid - 2.2*(temp-base_temp)
                    + 12*rain + ar1(rng, n, .9, .6), 30, 100)
    daylight = np.clip(np.sin(((hours % 24)-6)/12*np.pi), 0, None)
    cloud = np.clip(sun_factor + ar1(rng, n, .9, .04), .1, 1)
    light = 11000 * daylight * cloud * np.where(rain, .2, 1)

    # Giờ địa phương UTC+7 để ngày/đêm khớp timestamp.
    base = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() - 7*3600
    base += episode_id * days * 86400
    logs = []
    for i in range(n):
        logs.append({
            "ts": datetime.fromtimestamp(base+i*900, timezone.utc).isoformat(),
            "temp": float(temp[i]), "humid": float(humid[i]),
            "light": float(light[i]), "roof_closed": int(rain[i])
        })

    # Một cửa sổ 24h/episode, giờ kết thúc thay đổi, không chỉ lúc nửa đêm.
    end = int(rng.integers(per_day, n))
    window = logs[end-per_day:end+1]
    return window, NAMES[states[min(end//per_day, days-1)]]


def risk_score(X):
    """Chỉ dùng sinh nhãn mô phỏng; không dùng quyết định lúc predict."""
    h, light, deviation, closed_humid = X.T
    return (35*np.clip(h/12, 0, 1)
            + 15*np.clip(light/12, 0, 1)
            + 20*np.exp(-(deviation/5)**2)
            + 30*np.clip((closed_humid-60)/30, 0, 1))


def make_dataset(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    features, regimes = [], []
    for episode in range(n):
        logs, regime = simulate_episode(rng, episode)
        features.append(extract_features(logs))
        regimes.append(regime)
    X = np.array(features)
    # Bernoulli: cùng điều kiện không phải lúc nào cũng có cùng nhãn.
    p = LogisticRegression.sigmoid((risk_score(X)-45)/8)
    y = (rng.random(n) < p).astype(float)
    return X, y, np.array(regimes)


def main():
    X, y, _ = make_dataset()

    # Mỗi mẫu thuộc một episode độc lập: chia 80% train, 20% test.
    order = np.random.default_rng(0).permutation(len(y))
    cut = int(0.8 * len(y))
    train, test = order[:cut], order[cut:]

    model = LogisticRegression().fit(X[train], y[train])
    probability = model.predict_proba(X[test])
    accuracy = np.mean((probability >= 0.5) == y[test])

    print("Train:", len(train), "Test:", len(test))
    print("Tỉ lệ nhãn 1:", round(float(y.mean()), 3))
    print("Accuracy test (dữ liệu mô phỏng):", round(float(accuracy), 3))
    print("Trọng số:", model.w.round(3))

    # Chỉ lưu model để Flask nạp khi khởi động.
    with (ROOT / "model.pkl").open("wb") as f:
        pickle.dump(model, f)


if __name__ == "__main__":
    main()
