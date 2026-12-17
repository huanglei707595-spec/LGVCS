import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ======================== 1. 加载数据 ========================
data = pd.read_csv('merged_data.csv')
# === 拆分：碰撞类 vs 非碰撞类 ===
tet_tit_zero = data[data['isCrash'] == 1]      # 碰撞样本
tet_tit_nonzero = data[data['isCrash'] == 0]   # 非碰撞样本

# === 分箱（TET、TIT 维度）===
tet_bins = np.linspace(tet_tit_nonzero['TET'].min(), tet_tit_nonzero['TET'].max(), 10)
tit_bins = np.linspace(tet_tit_nonzero['TIT'].min(), tet_tit_nonzero['TIT'].max(), 10)

# 分箱标签列（防止 SettingWithCopy 警告）
tet_tit_nonzero = tet_tit_nonzero.copy()
tet_tit_nonzero['tet_bins'] = pd.cut(tet_tit_nonzero['TET'], bins=tet_bins, labels=False)
tet_tit_nonzero['tit_bins'] = pd.cut(tet_tit_nonzero['TIT'], bins=tit_bins, labels=False)

# === 分组采样：非碰撞样本中每组采样 2% ===
sampled_data = tet_tit_nonzero.groupby(['tet_bins', 'tit_bins'], group_keys=False).apply(
    lambda x: x.sample(frac=0.011, random_state=42)
).reset_index(drop=True)

# === 碰撞样本中采样 1500 条（或取全体）===
tet_tit_zero_sample = tet_tit_zero.sample(n=1500, random_state=42)

# === 合并为新数据集 ===
combined_data = pd.concat([tet_tit_zero_sample, sampled_data]).reset_index(drop=True)

# === 打乱合并后的数据 ===
data = combined_data.sample(frac=1, random_state=42).reset_index(drop=True)
print(len(data))

X = data.iloc[:, :-6].values
print(X.shape)
y = data['isCrash'].values


# ======================== 2. 归一化处理 ========================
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


def normalize_features(X, config_ranges):
    X_norm = X.copy()
    for i, feature_name in enumerate(data.columns[:-6]):
        min_val, max_val = config_ranges[feature_name]
        X_norm[:, i] = (X[:, i] - min_val) / (max_val - min_val)
    return X_norm


X_normalized = normalize_features(X, config_ranges)


# ======================== 3. 数据集构建 ========================
class CrashDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


X_train, X_test, y_train, y_test = train_test_split(X_normalized, y, test_size=0.3, random_state=42)
train_dataset = CrashDataset(X_train, y_train)
test_dataset = CrashDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# ======================== 4. 模型定义 ========================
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


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CrashPredictor().to(device)

# ======================== 5. 损失函数 & 优化器 ========================
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ======================== 6. 训练过程 ========================
epochs = 50
train_loss_list, val_loss_list = [], []
train_acc_list, val_acc_list = [], []

for epoch in range(epochs):
    model.train()
    running_loss = 0
    correct, total = 0, 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        predicted = (outputs > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = correct / total
    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)

    # 验证
    model.eval()
    val_loss = 0
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            predicted = (outputs > 0.5).float()
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)
    val_loss_list.append(val_loss / val_total)
    val_acc_list.append(val_correct / val_total)

    print(f"Epoch {epoch + 1}/{epochs} - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
          f"Val Loss: {val_loss_list[-1]:.4f}, Val Acc: {val_acc_list[-1]:.4f}")

# ======================== 7. 模型评估 ========================
y_true = []
y_pred = []

model.eval()
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        y_true.extend(labels.numpy())
        y_pred.extend((outputs.cpu().numpy() > 0.5).astype(int))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

acc_0 = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0])
acc_1 = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1])
print(f"类别 0 的准确率: {acc_0:.4f}")
print(f"类别 1 的准确率: {acc_1:.4f}")

# ======================== 8. 保存模型 ========================
torch.save(model.state_dict(), 'collision_predict_model-2.pt')
print("模型已保存为 'collision_predict_model.pt'")

# ======================== 9. 可视化 ========================
plt.plot(train_loss_list, label='Train Loss')
plt.plot(val_loss_list, label='Validation Loss')
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.plot(train_acc_list, label='Train Accuracy')
plt.plot(val_acc_list, label='Validation Accuracy')
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
