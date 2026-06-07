# ============================================================
# DỰ BÁO NHIỆT ĐỘ MOTOR TRÁNH QUÁ NHIỆT BẰNG MACHINE LEARNING
# Tác giả: Phạm Đức Phong
# Chạy trên: Spyder / Anaconda
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("="*60)
print("=== BƯỚC 1: TẠO DỮ LIỆU MÔ PHỎNG ===")
print("="*60)

np.random.seed(42)

n_samples = 500

current = np.random.uniform(1.0, 5.0, n_samples)
rpm = np.random.uniform(800, 2500, n_samples)
past_temp = np.random.uniform(25, 75, n_samples)

future_temp = (
    0.8 * current +
    0.01 * rpm +
    0.7 * past_temp +
    np.random.normal(0, 2, n_samples)
)

data = pd.DataFrame({
    'Current_A': current,
    'RPM': rpm,
    'Past_Temp': past_temp,
    'Future_Temp': future_temp
})

print("\n5 dòng dữ liệu đầu tiên:")
print(data.head())

print("\n")
print("="*60)
print("=== BƯỚC 2: PHÂN TÍCH DỮ LIỆU ===")
print("="*60)

print("\nThông tin dữ liệu:")
print(data.describe())

X = data[['Current_A', 'RPM', 'Past_Temp']]
y = data['Future_Temp']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_r2 = -999

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_name = name

y_pred_best = best_model.predict(X_test)

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_best, alpha=0.7)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linewidth=2
)

plt.xlabel("Nhiệt độ thực tế (°C)")
plt.ylabel("Nhiệt độ dự báo (°C)")
plt.title("Motor Temperature Prediction")
plt.grid(True)
plt.show()

new_data = pd.DataFrame({
    'Current_A':[3.5, 4.2, 2.8, 4.8],
    'RPM':[1800, 2200, 1500, 2400],
    'Past_Temp':[65, 72, 55, 78]
},
index=[
    'Trường hợp 1',
    'Trường hợp 2',
    'Trường hợp 3',
    'Trường hợp 4'
])

predictions = best_model.predict(new_data)

result_table = new_data.copy()
result_table["Predicted_Temp"] = np.round(predictions, 2)

print("\\nBẢNG KẾT QUẢ DỰ BÁO")
print(result_table)

LIMIT = 80

for i, temp in enumerate(predictions):

    print(f"\\nTrường hợp {i+1}")
    print("Nhiệt độ dự báo:", round(temp, 2), "°C")

    if temp >= LIMIT:
        print("⚠ CẢNH BÁO QUÁ NHIỆT")
    else:
        print("✓ Hoạt động an toàn")

joblib.dump(best_model, "motor_temperature_model.pkl")

print("\\nĐã lưu mô hình:")
print("motor_temperature_model.pkl")
