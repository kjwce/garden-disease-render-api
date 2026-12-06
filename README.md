# Logistic Regression NumPy

Dự đoán nguy cơ nấm bệnh từ dữ liệu cảm biến 24 giờ. Thuật toán được tự viết bằng NumPy, không dùng thư viện ML.

## Cấu trúc

| File | Chức năng |
|---|---|
| `features.py` | Tính bốn đặc trưng từ log cảm biến |
| `model.py` | Class `LogisticRegression`, huấn luyện và dự đoán |
| `train.py` | Sinh dữ liệu, chia 80% train/20% test, lưu `model.pkl` |
| `app.py` | Nạp model và cung cấp API dự đoán |
| `requirements.txt` | Danh sách thư viện cần cài |

Bốn đặc trưng:
- Số giờ liên tục độ ẩm không khí > 80%.
- Số giờ liên tục ánh sáng < 1000 lux.
- Độ lệch nhiệt độ trung bình 24 giờ so với 24°C.
- Độ ẩm không khí trung bình khi mái che đóng.

Dữ liệu mô phỏng có thời tiết theo ngày, chu kỳ ngày đêm và nhiễu AR(1). Các tập train/test không dùng chung episode.

## Chạy local

Mở terminal trong thư mục dự án:

```powershell
python -m pip install -r requirements.txt
python train.py
```

Deploy bằng flask api trên local: 

```powershell
python -m flask --app app run --port 5000
```

`train.py` chỉ in kết quả và lưu `model.pkl`

Nếu đã có `model.pkl` tương thích thì không cần train lại. Khi thay model hoặc cách tính đặc trưng, cần train lại và khởi động lại API.

> Gunicorn dùng trên Linux/Render. Nếu cài requirements trên Windows gặp lỗi do Gunicorn, cài NumPy và Flask để chạy local; giữ Gunicorn cho Render.

## API

- `GET /health`: kiểm tra API.
- `POST /predict`: nhận log thô và trả dự đoán.

Đầu vào:

```json
{
  "logs": [
    {
      "ts": "2026-12-06T00:00:00+00:00",
      "temp": 27,
      "humid": 85,
      "light": 500,
      "roof_closed": 1
    }
  ]
}
```

Đây chỉ minh họa một dòng. Request thực tế cần đủ lịch sử 24 giờ, không trùng timestamp hoặc gián đoạn quá 30 phút. Mái che: `0` mở, `1` đóng.

Kết quả:
- `risk`: xác suất 0–100%.
- `level`: Thấp, Trung bình hoặc Cao.
- `features`: bốn đặc trưng.
- `contributions`: đóng góp vào logit, có thể âm/dương; không phải phần trăm.

## Node-RED

```text
Inject mỗi 5 phút
→ PostgreSQL
→ Function đóng gói
→ HTTP request gọi Flask
→ Dashboard / Email
```

SQL trong node PostgreSQL:

```sql
SELECT
    ts,
    temp,
    hum AS humid,
    lux AS light,
    roof AS roof_closed
FROM public.sensor_log
WHERE ts >= now() - interval '24 hours 30 minutes'
  AND ts <= now()
ORDER BY ts;
```

30 phút bổ sung là mẫu đệm; Python vẫn chỉ tính 24 giờ cuối.

Function đóng gói:

```javascript
const rows = Array.isArray(msg.payload)
    ? msg.payload
    : msg.payload?.rows;

if (!Array.isArray(rows) || rows.length < 2) return null;

const latest = Math.max(
    ...rows.map(row => new Date(row.ts).getTime())
);

if (
    !Number.isFinite(latest) ||
    Date.now() - latest > 15 * 60 * 1000
) {
    return null;
}

msg.headers = {"Content-Type": "application/json"};
msg.payload = {logs: rows};

return msg;
```

HTTP request:
- Method: `POST`.
- URL local: `http://127.0.0.1:5000/predict`.
- Return: `a parsed JSON object`.

URL local chỉ dùng khi Flask và Node-RED chạy cùng máy, ngoài container riêng.

## Deploy Render

Commit code, `requirements.txt` và `model.pkl`.

```text
Build Command:
pip install -r requirements.txt

Start Command:
gunicorn app:app --bind 0.0.0.0:$PORT
```

Đổi URL Node-RED sang:

```text
https://TEN-SERVICE.onrender.com/predict
```

Không train trong API hoặc lúc build.

## Lưu ý

Nhãn được sinh từ luật có nhiễu để minh họa thuật toán. Kết quả chưa được xác thực là xác suất mắc bệnh thực tế.