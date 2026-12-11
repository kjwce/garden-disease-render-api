import numpy as np


class LogisticRegression:
    """Logistic Regression cơ bản, tối ưu binary cross entropy."""

    @staticmethod
    def sigmoid(z):
        # Giới hạn để exp không tràn số; không phải luật phân loại.
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y, lr=0.1, epochs=3000):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Chỉ tính mean/std từ tập train, rồi lưu để dùng lúc predict.
        self.mean = X.mean(axis=0)
        self.std = np.maximum(X.std(axis=0), 1e-8)
        Xs = (X - self.mean) / self.std

        self.w = np.zeros(X.shape[1])
        self.b = 0.0

        for _ in range(epochs):
            p = self.sigmoid(Xs @ self.w + self.b)
            error = p - y
            grad_w = Xs.T @ error / len(y)
            grad_b = error.mean()
            self.w -= lr * grad_w
            self.b -= lr * grad_b

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        Xs = (X - self.mean) / self.std
        return self.sigmoid(Xs @ self.w + self.b)

    def contributions(self, X):
        # Đây là đóng góp vào logit, có thể âm; KHÔNG phải điểm /35 /15...
        X = np.asarray(X, dtype=float)
        return ((X - self.mean) / self.std) * self.w
