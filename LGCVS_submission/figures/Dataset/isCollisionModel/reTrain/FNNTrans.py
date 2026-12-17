import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score

# 1. 配置标准化范围
config_ranges = {
    'max_rpm': (4200, 7000),
    'dampRateFullT': (0.1, 0.2),
    'dampRateZero_CE': (1.0, 3.0),
    'dampRateZero_CD': (0.2, 0.4),
    'gearSwitchTime': (0.3, 0.6),
    'clutchStrength': (8.0, 12.0),
    'mass': (2040, 2700),
    'dragCoeff': (0.2, 0.5),
    'tireFric': (1.0, 3.9),
    'dampRate': (0.20, 0.30),
    'radius': (31.7, 37.0),
    'maxBrakeTorque': (1200, 1650)
}

# 2. 归一化函数
def normalize_features(X, columns):
    X_norm = X.copy()
    for i, feature_name in enumerate(columns):
        min_val, max_val = config_ranges[feature_name]
        X_norm[:, i] = (X[:, i] - min_val) / (max_val - min_val)
    return X_norm

# 3. 加载新数据集
new_data = pd.read_csv('./turnRain/modelWithReal_realNoModel1.csv')
new_data['isCrash'] = np.where(new_data['SaftyDegree'] <= 0, 1, 0)
X_new = new_data.iloc[:, :-9].values
y_new = new_data['isCrash'].values
print(X_new.shape)
# 归一化
X_new = normalize_features(X_new, new_data.columns[:-9])
X_new = X_new.astype(np.float32)

# 4. 划分训练和测试集（手动分）
X_train, y_train = X_new[:2000], y_new[:2000]
X_test, y_test = X_new[2000:], y_new[2000:]

# 5. SMOTE 重采样
#smote= SMOTE(sampling_strategy='minority', random_state=42,k_neighbors=3)
smote = SMOTE(sampling_strategy={0: 2500, 1: 2500}, random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# 6. 构建 PyTorch Dataset
class CrashDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = CrashDataset(X_train_resampled, y_train_resampled)
test_dataset = CrashDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# 7. 模型结构保持一致（需和之前保存的模型结构相同）
class CrashPredictor(nn.Module):
    def __init__(self):
        super(CrashPredictor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(12, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.model(x)

# 8. 加载模型并设置微调参数
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CrashPredictor().to(device)
model.load_state_dict(torch.load('fine_tuned_collision_predict_model-7.pt', map_location=device))

# 先全部冻结
for param in model.parameters():
    param.requires_grad = False

# 仅解冻 Sequential 中索引 2 和 4 的线性层
for idx in [0,6,8]:
    for param in model.model[idx].parameters():   # 注意 model.model
        param.requires_grad = True

# 9. 微调设置
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)  # 较小学习率

# 10. 微调训练过程
model.train()
for epoch in range(400):  # 可调整为更高的 epoch，如 100 ~ 500
    running_loss = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    print(f'Epoch {epoch+1} - Loss: {running_loss / len(train_dataset):.4f}')

# 11. 模型评估
model.eval()
all_preds = []
with torch.no_grad():
    for inputs, _ in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        all_preds.extend((outputs.cpu().numpy() > 0.5).astype(int))

y_test = y_test[:len(all_preds)]
y_pred = np.array(all_preds).flatten()

# 准确率计算
correct_0 = np.sum((y_test == 0) & (y_pred == 0))
correct_1 = np.sum((y_test == 1) & (y_pred == 1))
total_0 = np.sum(y_test == 0)
total_1 = np.sum(y_test == 1)

accuracy_0 = correct_0 / total_0 if total_0 else 0
accuracy_1 = correct_1 / total_1 if total_1 else 0
total_accuracy = (correct_0 + correct_1) / len(y_test)

print(f'0类的准确率: {accuracy_0 * 100:.2f}%')
print(f'1类的准确率: {accuracy_1 * 100:.2f}%')
print(f'总的准确率: {total_accuracy * 100:.2f}%')

# 12. 保存微调后的模型
torch.save(model.state_dict(), 'fine_tuned_collision_predict_model-8.pt')
print("模型已保存为 'fine_tuned_collision_predict_model.pt'")
