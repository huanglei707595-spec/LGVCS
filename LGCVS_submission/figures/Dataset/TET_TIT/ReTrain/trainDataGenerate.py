import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib
from imblearn.over_sampling import SMOTE
import numpy as np
from imblearn.under_sampling import RandomUnderSampler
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

# Columns related to vehicle configurations
config_columns = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD', 'gearSwitchTime',
                  'clutchStrength', 'mass', 'dragCoeff', 'tireFric', 'dampRate', 'radius', 'maxBrakeTorque']

# 要保留的列
columns_to_keep = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD',
                   'gearSwitchTime', 'clutchStrength', 'mass', 'dragCoeff', 'tireFric',
                   'dampRate', 'radius', 'maxBrakeTorque', 'SaftyDegree', 'TIT', 'TET']

# 文件夹路径
folder_path = '../Data1/turnRain'
i=1
# 处理所有文件
for file_name in os.listdir(folder_path):
    if file_name.endswith('.csv'):
        # 读取 CSV 文件
        file_path = os.path.join(folder_path, file_name)
        df = pd.read_csv(file_path)
        print(file_path)
        # 判断是否有至少5000条数据
        if len(df) < 5000:
            continue
        # 只保留指定的列
        df = df[columns_to_keep]
        # 计算 isCrash 列
        df['isCrash'] = df['SaftyDegree'].apply(lambda x: 1 if x < 0 else 0)
        # 删除 SafetyDegree == 11.549 的行
        # df = df[df['SaftyDegree'] != 11.549]
        # df = df[df['SaftyDegree'] <= 7]

        # 初始化变量
        sampled_data = pd.DataFrame(columns=df.columns)
        sampled_data_isCrash_1 = pd.DataFrame(columns=df.columns)  # 存放 isCrash=1 的数据
        sampled_data_isCrash_0 = pd.DataFrame(columns=df.columns)  # 存放 isCrash=0 的数据
        isCrash_1_count = 0
        isCrash_0_count = 0
        id_counter = 1
        remaining_data = pd.DataFrame(columns=df.columns)  # 用来存储剩余未读到的数据

        # 按行处理数据
        for idx, row in df.iterrows():
            # 根据 isCrash 的值分别存放
            if row['isCrash'] == 1:
                sampled_data_isCrash_1 = pd.concat([sampled_data_isCrash_1, pd.DataFrame([row])], ignore_index=True)
                isCrash_1_count += 1
            else:
                sampled_data_isCrash_0 = pd.concat([sampled_data_isCrash_0, pd.DataFrame([row])], ignore_index=True)
                isCrash_0_count += 1

            # 检查是否满足条件：数据量 >= 500，且 isCrash=1 的数量 >= 9
            if len(sampled_data_isCrash_1) + len(sampled_data_isCrash_0) >= 2000 and isCrash_1_count >= 9:
                # 将后续未读到的数据筛选出 isCrash == 0 的部分
                remaining_data = df.iloc[idx + 1:]  # 获取剩余的数据
                break
        print(len(sampled_data_isCrash_1))  # isCrash=1 的数据量
        print(len(sampled_data_isCrash_0))  # isCrash=0 的数据量
        print(len(remaining_data))  # 剩余数据量
        print(len(remaining_data[remaining_data['SaftyDegree'] < 0]))
        print(len(remaining_data[remaining_data['SaftyDegree'] >= 0]))
        # 进行数据清理：只保留 SafetyDegree <= 7
        #sampled_data_isCrash_1 = sampled_data_isCrash_1[sampled_data_isCrash_1['SaftyDegree'] <= 7]
        #sampled_data_isCrash_0 = sampled_data_isCrash_0[sampled_data_isCrash_0['SaftyDegree'] <= 7]
        #remaining_data = remaining_data[remaining_data['SaftyDegree'] <= 7]
        print(len(sampled_data_isCrash_1))  # 清理后的 isCrash=1 数据量
        print(len(sampled_data_isCrash_0))  # 清理后的 isCrash=0 数据量
        print(len(remaining_data))  # 清理后的剩余数据量
        # 合并 isCrash=1 和 isCrash=0 的数据
        sampled_data = pd.concat([sampled_data_isCrash_1, sampled_data_isCrash_0], ignore_index=True)
        sampled_data = sampled_data.drop(columns=['SaftyDegree'])
        # 特征列（前十二列）和标签列（isCrash）
        feature_columns = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD', 'gearSwitchTime',
                           'clutchStrength', 'mass', 'dragCoeff', 'tireFric', 'dampRate', 'radius', 'maxBrakeTorque','TET','TIT']
        target_column = 'isCrash'
        # 提取特征和标签
        X = sampled_data[feature_columns]
        y = sampled_data[target_column]
        num=len(sampled_data_isCrash_0)
        num2=len(sampled_data_isCrash_1)
        # 使用 SMOTE 进行超采样
        smote = SMOTE(sampling_strategy={0: int(num), 1: int(num2)}, random_state=42)
        #smote = SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        # undersampler = RandomUnderSampler(sampling_strategy={0: len(sampled_data_isCrash_1), 1: len(sampled_data_isCrash_1)}, random_state=42)
        # X_resampled, y_resampled = undersampler.fit_resample(X, y)
        # 创建超采样后的 DataFrame
        resampled_data = pd.DataFrame(X_resampled, columns=feature_columns)
        resampled_data[target_column] = y_resampled
        print("resampled_data:" + str(len(resampled_data)))

        # 对 SMOTE 超采样后的数据，将 isCrash=1 的 TET 和 TIT 设置为 0
        resampled_data.loc[resampled_data['isCrash'] == 1, ['TET', 'TIT']] = 0
        sampled_data=resampled_data
        '''
        # 提取 isCrash=1 的数据
        isCrash_one_resampled = resampled_data[resampled_data['isCrash'] == 1]
        isCrash_zero_resampled = resampled_data[resampled_data['isCrash'] == 0]
        row_matches = np.all(
            sampled_data_isCrash_0[feature_columns].values == isCrash_zero_resampled[feature_columns].values,
            axis=1)
        # 判断是否所有行都匹配
        if np.all(row_matches):
            print("sampled_data 中的前十二列数据与 resampled_data 中 isCrash=0 的前十二列数据逐行完全相同。")
        else:
            print("sampled_data 中的前十二列数据与 resampled_data 中 isCrash=0 的前十二列数据逐行不完全相同。")

        # 合并 sampled_data 和 isCrash=1 的超采样数据
        sampled_data = pd.concat([sampled_data_isCrash_0, isCrash_one_resampled]).reset_index(drop=True)
        print(len(sampled_data))
        '''
        remaining_data.loc[remaining_data['isCrash'] == 1, ['TET', 'TIT']] = 0

        # 设置绘图风格
        sns.set(style="whitegrid")

        # 创建一个新的图形窗口
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 绘制 remaining_data 的 TET 分布
        sns.histplot(remaining_data['TET'], bins=30, color="blue", alpha=0.7, kde=False, ax=axes[0, 0])
        axes[0, 0].set_xlabel("TET")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].set_title("Remaining Data - TET Distribution")

        # 绘制 sampled_data 的 TET 分布
        sns.histplot(sampled_data['TET'], bins=30, color="red", alpha=0.7, kde=False, ax=axes[0, 1])
        axes[0, 1].set_xlabel("TET")
        axes[0, 1].set_ylabel("Count")
        axes[0, 1].set_title("Sampled Data - TET Distribution")

        # 绘制 remaining_data 的 TIT 分布
        sns.histplot(remaining_data['TIT'], bins=30, color="blue", alpha=0.7, kde=False, ax=axes[1, 0])
        axes[1, 0].set_xlabel("TIT")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].set_title("Remaining Data - TIT Distribution")

        # 绘制 sampled_data 的 TIT 分布
        sns.histplot(sampled_data['TIT'], bins=30, color="red", alpha=0.7, kde=False, ax=axes[1, 1])
        axes[1, 1].set_xlabel("TIT")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].set_title("Sampled Data - TIT Distribution")

        # 调整子图布局
        plt.tight_layout()
        plt.show()

        # 随机打乱数据顺序
        sampled_data = sampled_data.sample(frac=1, random_state=42).reset_index(drop=True)

        # 初始化 JSON 数据
        json_data = []

        # 生成 JSON 数据
        for idx, row in sampled_data.iterrows():
            # 生成归一化后的车辆配置字符串
            config_data_str = ', '.join(
                [f"{col}:{round(normalize(row[col], *config_ranges[col]), 3)}" for col in config_columns])

            # 获取 isCrash 的值
            isCrash = int(row['isCrash'])

            # 构建 JSON 入口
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

        # 保存生成的 JSON 数据到文件
        json_output_file = f'./trainData/trainData21_{i}.json'
        os.makedirs(os.path.dirname(json_output_file), exist_ok=True)
        with open(json_output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)

        print(f"Normalized JSON file has been saved as {json_output_file}")

        json_data=[]
        id_counter=1
        # 生成 JSON 数据
        for idx, row in remaining_data.iterrows():
            # 生成归一化后的车辆配置字符串
            config_data_str = ', '.join(
                [f"{col}:{round(normalize(row[col], *config_ranges[col]), 3)}" for col in config_columns])

            # 获取 isCrash 的值
            isCrash = int(row['isCrash'])

            # 构建 JSON 入口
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
                        "value": f"isCrash:{isCrash} TIT:{round(row['TIT'], 3)} TET:{round(row['TET'], 3)}"
                    }
                ]
            }

            json_data.append(entry)
            id_counter += 1
        # 保存生成的 JSON 数据到文件
        json_output_file = f'./testData/testData21_{i}.json'
        os.makedirs(os.path.dirname(json_output_file), exist_ok=True)
        with open(json_output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)

        print(f"Normalized JSON file has been saved as {json_output_file}")
        i=i+1
