from imblearn.over_sampling import ADASYN
import pandas as pd
import os

# 文件夹路径
folder_path = '../TestData'

# 要删除的列
cols_to_drop = ['numbers', 'MaxPercentage', 'Dece']

# 文件的列名
columns = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD', 'gearSwitchTime',
           'clutchStrength', 'mass', 'dragCoeff', 'tireFric', 'dampRate', 'radius', 'maxBrakeTorque',
           'MaxPercentage', 'SaftyDegree', 'numbers', 'TIT', 'TET', 'Dece']

# 初始化空的DataFrame来存储所有文件的数据
all_data = pd.DataFrame()

# 循环读取文件并合并到all_data中
for i in range(1, 6):
    file_name = f'file_storage_{i}.txt'
    file_path = os.path.join(folder_path, file_name)

    # 读取文件并指定列名，使用 \s+ 作为分隔符
    df = pd.read_csv(file_path, sep='\s+', header=None, names=columns)  # header=None用于指定没有列名
    df = df.drop(cols_to_drop, axis=1)  # 删除指定列

    all_data = pd.concat([all_data, df], ignore_index=True)

# 新增 isCrash 列：SafetyDegree > 0 为 0，SafetyDegree <= 0 为 1
all_data['isCrash'] = all_data['SaftyDegree'].apply(lambda x: 0 if x > 0 else 1)

# 分离特征和标签
X = all_data.drop(['isCrash'], axis=1)  # 保留 SafetyDegree 作为特征
y = all_data['isCrash']

# 使用 ADASYN 进行数据平衡 那么
adasyn = ADASYN()
X_resampled, y_resampled = adasyn.fit_resample(X, y)

# 将平衡后的数据转换为DataFrame
balanced_data = pd.concat(
    [pd.DataFrame(X_resampled, columns=X.columns), pd.DataFrame(y_resampled, columns=['isCrash'])], axis=1)

# 保存结果到新的文件
balanced_data.to_csv('balanced_data_test.csv', index=False)
