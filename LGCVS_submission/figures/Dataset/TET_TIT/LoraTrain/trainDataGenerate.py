import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import BorderlineSMOTE, ADASYN
from sklearn.preprocessing import MinMaxScaler
# 设置后端
matplotlib.use('TkAgg')  # 或者 matplotlib.use('Agg')


# Normalization function
def normalize(value, min_value, max_value):
    return (value - min_value) / (max_value - min_value)

# Maximum and minimum values set by the search algorithm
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

# Read the processed CSV file
csv_file = './merged_data.csv'
data = pd.read_csv(csv_file)
# Remove rows where SafetyDegree == 11.549
data = data[data['SaftyDegree'] != 11.549]

# 创建 isCrash1 列
data['isCrash1'] = 0

# 处理 SafetyDegree >= 0 的部分
scaler_non_crash = MinMaxScaler(feature_range=(0, 0.5))
data.loc[data['SaftyDegree'] >= 0, 'isCrash1'] = scaler_non_crash.fit_transform(data.loc[data['SaftyDegree'] >= 0, ['SaftyDegree']])

# 处理 SafetyDegree < 0 的部分（先取绝对值再归一化）
scaler_crash = MinMaxScaler(feature_range=(0.5, 1))
data.loc[data['SaftyDegree'] < 0, 'isCrash1'] = scaler_crash.fit_transform(abs(data.loc[data['SaftyDegree'] < 0, ['SaftyDegree']]))
# 删除 SaftyDegree 列
data = data.drop(columns=['SaftyDegree'])
'''
# 保存到 CSV 文件
output_filename = 'processed_data.csv'  # 你可以修改为想要的文件名
data.to_csv(output_filename, index=False)
print(f"数据已处理并保存到 {output_filename}")
'''
print(len(data))
# 如果 isCrash 为 1，则将 TET 和 TIT 设置为 0
data.loc[data['isCrash'] == 1, ['TET', 'TIT']] = 0

# 筛选 TET 和 TIT 等于 0 和不等于 0 的数据
tet_tit_zero = data[data['isCrash'] == 1]
tet_tit_nonzero = data[data['isCrash'] == 0]
print(len(tet_tit_zero))
print(len(tet_tit_nonzero))
# 定义 TET 和 TIT 的分段区间
tet_bins = np.linspace(tet_tit_nonzero['TET'].min(), tet_tit_nonzero['TET'].max(), 10)
tit_bins = np.linspace(tet_tit_nonzero['TIT'].min(), tet_tit_nonzero['TIT'].max(), 10)

# 使用 .loc 确保是在原 DataFrame 上修改
tet_tit_nonzero.loc[:, 'tet_bins'] = pd.cut(tet_tit_nonzero['TET'], bins=tet_bins, labels=False)
tet_tit_nonzero.loc[:, 'tit_bins'] = pd.cut(tet_tit_nonzero['TIT'], bins=tit_bins, labels=False)


# 进行联合分段采样，每个分组中采样 20%
# 使用 include_groups=False 以避免警告
sampled_data = tet_tit_nonzero.groupby(['tet_bins', 'tit_bins'], group_keys=False).apply(
    lambda x: x.sample(frac=0.020, random_state=42)
).reset_index(drop=True)

# 计算 TET 和 TIT 等于 0 的数据的数量
zero_data_count = len(sampled_data)
print(zero_data_count)
# 将 tet_tit_zero 中的所有数据取出
tet_tit_zero_sample = tet_tit_zero.copy()

# 合并采样数据
combined_data = pd.concat([tet_tit_zero_sample, sampled_data]).reset_index(drop=True)
print(len(combined_data))
# Columns related to vehicle configurations
config_columns = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD', 'gearSwitchTime',
                  'clutchStrength', 'mass', 'dragCoeff', 'tireFric', 'dampRate', 'radius', 'maxBrakeTorque']
# 打乱数据顺序
combined_data = combined_data.sample(frac=1, random_state=42).reset_index(drop=True)

# Initialize JSON data
json_data = []
id_counter = 1

# Loop through each row and generate JSON data
for idx, row in combined_data.iterrows():
    # Construct normalized vehicle configuration string, rounded to 3 decimal places
    config_data_str = ', '.join([
        f"{col}:{round(normalize(row[col], *config_ranges[col]), 3)}" for col in config_columns
    ])

    # Get the value of isCrash
    isCrash = int(row['isCrash'])

    # Build JSON entry, rounded to 3 decimal places
    entry = {
        "id": f"identity_{id_counter}",
        "conversations": [
            {
                "from": "user",
                "value": (
                    "You are a professional autonomous driving simulation prediction assistant, "
                    "skilled in predicting safety performance metrics of the World on Rails autonomous driving system "
                    "in the Carla simulator based on detailed vehicle configuration data. "
                    "Your task is to receive a set of vehicle configuration data and predict the following two key metrics: "
                    "TET and TIT.\n\n"
                    "TET: Represents the duration within a specified time window H during which the autonomous vehicle’s Time-to-Collision (TTC) value is below a preset safety threshold. "
                    "The higher the TET value, the longer the vehicle is at risk of potential collision.When a crash occurs, the value of TET is 0.0.\n"
                    "TIT: The integral of TTC is used to calculate the safety level, considering the changes in safety level due to different TTC values below a certain threshold during time period H. "
                    "This metric can be used to determine the collision risk level during time H.When a crash occurs, the value of TIT is 0.0.\n\n"
                    "Here is the configuration data for the vehicle:\n\n"
                    "max_rpm: The maximum engine RPM of the vehicle\n"
                    "dampRateFullT: The damping ratio when the throttle is fully open\n"
                    "dampRateZeroT_CE: The damping ratio when the throttle is closed and the clutch is engaged\n"
                    "dampRateZeroT_CD: The damping ratio when the throttle is closed and the clutch is disengaged\n"
                    "gearSwitchTime: The gear shift time\n"
                    "clutchStrength: The clutch strength of the vehicle\n"
                    "mass: The vehicle's mass\n"
                    "dragCoeff: The aerodynamic drag coefficient of the vehicle body\n"
                    "tireFric: The friction coefficient of the tires\n"
                    "dampRate: The damping rate of the wheels\n"
                    "radius: The radius of the wheels\n"
                    "maxBrakeTorque: The maximum braking torque\n\n"
                    f"Please predict and return the two safety performance metrics based on the following configuration data:\n\n"
                    f"Configuration data: {{{config_data_str}}}\n\n"
                    "The output format should be: TIT:value TET:value\n\n"
                    "Please start your prediction based on the provided configuration data."
                )
            },
            {
                "from": "assistant",
                "value": f"TIT:{round(row['TIT'], 3)} TET:{round(row['TET'], 3)}"
            }
        ]
    }

    json_data.append(entry)
    id_counter += 1

# Save the generated JSON data to a file
json_output_file = './trainData18.json'
with open(json_output_file, 'w', encoding='utf-8') as f:
    json.dump(json_data, f, ensure_ascii=False, indent=4)

print(f"Normalized JSON file has been saved as {json_output_file}")
# Plotting TET and TIT distribution
plt.figure(figsize=(14, 6))

# Plot original TET distribution
plt.subplot(1, 2, 1)
plt.hist(data['TET'], bins=30, color='blue', alpha=0.5, label='Original TET')
plt.hist(combined_data['TET'], bins=30, color='red', alpha=0.7, label='Processed TET')
plt.title('TET Distribution')
plt.xlabel('TET')
plt.ylabel('Frequency')
plt.legend()

# Plot original TIT distribution
plt.subplot(1, 2, 2)
plt.hist(data['TIT'], bins=30, color='green', alpha=0.5, label='Original TIT')
plt.hist(combined_data['TIT'], bins=30, color='orange', alpha=0.7, label='Processed TIT')
plt.title('TIT Distribution')
plt.xlabel('TIT')
plt.ylabel('Frequency')
plt.legend()

plt.tight_layout()
plt.show()