import pickle
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from features import extract_features, WINDOW_SIZE
from model import LogisticRegression

ROOT = Path(__file__).resolve().parent
SAMPLE_SECONDS = 5  # Phải khớp chu kỳ publish sensor thực tế.

# Nền nhiệt độ, biên độ, hệ số nắng, nền độ ẩm, xác suất có mưa trong ngày.
REGIMES = np.array([[31,4,.95,62,.05], [28,2.5,.5,72,.2],
                    [26,2,.25,82,.9], [27,1.5,.6,80,.1]])
TRANS = np.array([[.55,.25,.05,.15], [.2,.35,.3,.15],
                  [.05,.3,.45,.2], [.15,.25,.2,.4]])


def ar1(rng, n, phi, sigma):
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = phi*noise[i-1] + rng.normal(0, sigma)
    return noise


def simulate_window(rng, episode):
    # Mỗi episode có chuỗi 4 ngày thời tiết độc lập với episode khác.
    states = [int(rng.integers(4))]
    for _ in range(3):
        states.append(int(rng.choice(4, p=TRANS[states[-1]])))
    day = int(rng.integers(4))
    baseline, amp, sun, rh, rain_probability = REGIMES[states[day]]
    start_hour = rng.uniform(0, 24-(WINDOW_SIZE-1)*SAMPLE_SECONDS/3600)
    h = start_hour + np.arange(WINDOW_SIZE)*SAMPLE_SECONDS/3600
    rain_start, rain_duration = rng.uniform(0,20), rng.uniform(1,5)
    rain = ((h >= rain_start) & (h < rain_start+rain_duration)
            & (rng.random() < rain_probability))
    wave = np.sin((h-9)/24*2*np.pi)
    temp = baseline + amp*wave + ar1(rng,WINDOW_SIZE,.95,.05) - 3*rain
    humid = np.clip(rh-2.2*(temp-baseline)+12*rain
                    + ar1(rng,WINDOW_SIZE,.9,.3),30,100)
    daylight = np.clip(np.sin((h-6)/12*np.pi),0,None)
    cloud = np.clip(sun+ar1(rng,WINDOW_SIZE,.9,.02),.1,1)
    light = 11000*daylight*cloud*np.where(rain,.2,1)
    base = datetime(2026,1,1,tzinfo=timezone.utc).timestamp()-7*3600
    base += (episode*4+day)*86400
    return [dict(ts=datetime.fromtimestamp(base+float(hour)*3600,timezone.utc).isoformat(),
                 temp=float(te),humid=float(hu),light=float(li),roof_closed=int(ro))
            for hour,te,hu,li,ro in zip(h,temp,humid,light,rain)]


def make_dataset(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    X = np.array([extract_features(simulate_window(rng,i)) for i in range(n)])
    humid_hours, dark_hours, deviation, closed_humid = X.T
    span_hours = (WINDOW_SIZE-1)*SAMPLE_SECONDS/3600
    # Luật tạo nhãn minh họa cho cửa sổ ngắn, không giả giờ quan sát.
    z = (1.8*humid_hours/span_hours + .6*dark_hours/span_hours
         - .3*deviation + .06*np.maximum(closed_humid-60,0) - 1.5)
    p = LogisticRegression.sigmoid(z + rng.normal(0,.3,n))
    y = (rng.random(n) < p).astype(float)
    return X,y


def main():
    X,y = make_dataset()
    order = np.random.default_rng(0).permutation(len(y))
    cut = int(.8*len(y))
    train,test = order[:cut],order[cut:]
    model = LogisticRegression().fit(X[train],y[train])
    accuracy = np.mean((model.predict_proba(X[test]) >= .5) == y[test])
    print("Train:",len(train),"Test:",len(test))
    print("Tỉ lệ nhãn 1:",round(float(y.mean()),3))
    print("Accuracy mô phỏng:",round(float(accuracy),3))
    with (ROOT/"model.pkl").open("wb") as f:
        pickle.dump(model,f)


if __name__ == "__main__":
    main()
