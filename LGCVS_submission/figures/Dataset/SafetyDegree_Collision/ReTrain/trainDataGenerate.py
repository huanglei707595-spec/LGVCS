import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib
from imblearn.over_sampling import SMOTE
import numpy as np
from sklearn.neighbors import NearestNeighbors
# 设置后端
matplotlib.use('TkAgg')  # 或者 matplotlib.use('Agg')


# Normalization function
def normalize(value, min_value, max_value):
    return (value - min_value) / (max_value - min_value)
# 定义一个生成合成样本的辅助函数（仿 SMOTE 进行插值）
# 定义生成合成样本的辅助函数（仿 SMOTE 进行插值）
def generate_synthetic_samples(
        group,
        target_count,
        bin_label,
        random_state=42,
        k_neighbors=3,
        noise_scale=0.1,
        alpha=0.5,
        beta=0.5
):
    """
    修复后的合成样本生成函数：
    1. 排除目标变量 'SaftyDegree' 的数值范围约束
    2. 保持其他优化特性
    """
    np.random.seed(random_state)

    if len(group) == 0:
        return pd.DataFrame()

    # 排除目标变量后的数值列
    numeric_cols = [col for col in group.select_dtypes(include=[np.number]).columns
                    if col != 'SaftyDegree']
    group_numeric = group[numeric_cols].to_numpy().astype(float)
    current_count = len(group_numeric)

    # 非数值列处理
    non_numeric_cols = [col for col in group.columns if col not in numeric_cols]
    non_numeric_data = {col: group[col].iloc[0] for col in non_numeric_cols}

    # 特征标准差计算（避免除零）
    feature_stds = np.std(group_numeric, axis=0)
    feature_stds = np.where(feature_stds < 1e-6, 1e-6, feature_stds)

    # K近邻模型
    if current_count > 1:
        n_neighbors = min(k_neighbors, current_count - 1)
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(group_numeric)

    synthetic_samples = []
    needed = target_count - current_count

    for _ in range(needed):
        if current_count == 1:
            # 单样本情况：添加噪声
            base_sample = group_numeric[0]
            noise = np.random.normal(0, noise_scale * feature_stds)
            synthetic = base_sample + noise
        else:
            # 多样本情况：K近邻插值
            idx1 = np.random.randint(current_count)
            neighbors = nbrs.kneighbors([group_numeric[idx1]], return_distance=False)[0]
            idx2 = np.random.choice(neighbors[1:])

            # Beta分布插值
            r = np.random.beta(alpha, beta)
            synthetic = group_numeric[idx1] * (1 - r) + group_numeric[idx2] * r

            # 添加噪声
            noise = np.random.normal(0, noise_scale * feature_stds)
            synthetic += noise

        # 仅对配置参数进行范围约束（跳过SaftyDegree）
        for i, col in enumerate(numeric_cols):
            if col in config_ranges:  # 确保是配置参数
                min_val, max_val = config_ranges[col]
                synthetic[i] = np.clip(synthetic[i], min_val, max_val)

        synthetic_samples.append(synthetic)

    # 构建DataFrame
    synthetic_df = pd.DataFrame(synthetic_samples, columns=numeric_cols)

    # 处理目标变量：使用原始组的中位数或保持bin标签
    if 'SaftyDegree' in group.columns:
        median_val = group['SaftyDegree'].median()
        synthetic_df['SaftyDegree'] = median_val

    # 添加其他非数值列
    for col in non_numeric_cols:
        synthetic_df[col] = non_numeric_data[col]
    synthetic_df['SaftyDegree_Bin'] = bin_label

    return synthetic_df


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
        #df = df[df['SaftyDegree'] != 11.549]
        #df = df[df['SaftyDegree'] <= 7]
        # 初始化变量
        sampled_data = pd.DataFrame(columns=df.columns)
        isCrash_1_count = 0
        isCrash_0_count = 0
        id_counter = 1
        remaining_data = pd.DataFrame(columns=df.columns)  # 用来存储剩余未读到的数据
        # 指定特征列
        feature_cols = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD',
                        'gearSwitchTime', 'clutchStrength', 'mass', 'dragCoeff', 'tireFric',
                        'dampRate', 'radius', 'maxBrakeTorque', 'SaftyDegree']
        # 按行处理数据
        for idx, row in df.iterrows():
            # 如果 isCrash == 0，加入到 sampled_data 中
            if row['isCrash'] == 1:
                sampled_data = pd.concat([sampled_data, pd.DataFrame([row])], ignore_index=True)
                isCrash_1_count+=1

            # 更新计数器
            if row['isCrash'] == 0:
                sampled_data = pd.concat([sampled_data, pd.DataFrame([row])], ignore_index=True)
                isCrash_0_count += 1

            # 检查是否满足条件：数据量 >= 500，且 isCrash=1 的数量 >= 9
            if isCrash_1_count + isCrash_0_count >= 2000 and isCrash_1_count >= 9:
                # 将后续未读到的数据筛选出 isCrash == 0 的部分
                remaining_data = df.iloc[idx + 1:]  # 获取剩余的数据
                remaining_data = remaining_data[remaining_data['isCrash'] == 1]  # 仅保留 isCrash == 0 的数据
                break
        print(len(sampled_data))
        print(isCrash_0_count)
        print(len(remaining_data))
        sampled_data = sampled_data[sampled_data['SaftyDegree'] <= 7]
        remaining_data = remaining_data[remaining_data['SaftyDegree'] <= 7]
        # 删除 SafetyDegree 为 0 的样本
        # 过滤掉 SafetyDegree 在 -1 到 0 之间的数据
        #sampled_data = sampled_data[(sampled_data['SaftyDegree'] <= -1) | (sampled_data['SaftyDegree'] >= 0)]
        #remaining_data = remaining_data[(remaining_data['SaftyDegree'] <= -1) | (remaining_data['SaftyDegree'] >= 0)]


        # 分离特征和标签
        X = sampled_data[feature_cols]
        y = sampled_data['isCrash']

        # 使用 SMOTE 进行过采样，将 isCrash=1 的样本数量扩展到 850
        smote = SMOTE(sampling_strategy={1: 2000}, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)

        # 合并成一个新的 DataFrame
        resampled_data = pd.concat([pd.DataFrame(X_resampled, columns=feature_cols),
                                    pd.DataFrame(y_resampled, columns=['isCrash'])], axis=1)

        #resampled_data=sampled_data
        resampled_data = resampled_data[resampled_data['isCrash'] == 1]
        print(len(resampled_data))
        print(isCrash_0_count)
        print(len(remaining_data))

        # 定义区间范围
        bins = [-float('inf'), -7, -6, -5, -4, -3, -2, -1, 0, float('inf')]
        labels = ['<=-7', '(-7,-6]', '(-6,-5]', '(-5,-4]', '(-4,-3]', '(-3,-2]', '(-2,-1]', '(-1,0]', '>0']

        # 对 resampled_data 中的 SaftyDegree 进行分组计数
        resampled_data['SaftyDegree_Bin'] = pd.cut(resampled_data['SaftyDegree'], bins=bins, labels=labels, right=True)
        resampled_counts = resampled_data['SaftyDegree_Bin'].value_counts().sort_index()
        print(f"\n【Resampled Data - SafetyDegree 区间分布】\n{resampled_counts}")
        '''
        balanced_list = []
        target_count = 400
        for bin_label in resampled_data['SaftyDegree_Bin'].cat.categories:
            group = resampled_data[resampled_data['SaftyDegree_Bin'] == bin_label]
            current_count = len(group)
            if current_count == 0:
                print(f"警告：区间 {bin_label} 无数据，将跳过该区间。")
                continue
            if current_count < target_count:
                synthetic_df = generate_synthetic_samples(group, target_count, bin_label, random_state=42)
                group_balanced = pd.concat([group, synthetic_df], ignore_index=True)
            elif current_count > target_count:
                group_balanced = group.sample(n=target_count, replace=False, random_state=42)
            else:
                group_balanced = group
            balanced_list.append(group_balanced)
        balanced_data = pd.concat(balanced_list)
'''


        # 设置绘图风格
        sns.set(style="whitegrid")

        # 创建一个新的画布和两个子图
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        # 1. Resampled data - SafetyDegree 直方图
        sns.histplot(resampled_data['SaftyDegree'], bins=20, kde=False, ax=axes[0], color='skyblue')
        axes[0].set_title(f'{file_name} - Resampled Data (isCrash=1)', fontsize=12)
        axes[0].set_xlabel('SaftyDegree')
        axes[0].set_ylabel('Count')

        # 2. Remaining data - SafetyDegree 直方图（isCrash=0）
        sns.histplot(remaining_data['SaftyDegree'], bins=20, kde=False, ax=axes[1], color='lightgreen')
        axes[1].set_title(f'{file_name} - Remaining Data (isCrash=0)', fontsize=12)
        axes[1].set_xlabel('SaftyDegree')

        # 总标题
        plt.suptitle(f'Distribution of SafetyDegree - {file_name}', fontsize=14)
        plt.tight_layout()
        plt.show()

        # 初始化 JSON 数据
        json_data = []

        # 生成 JSON 数据
        for idx, row in resampled_data.iterrows():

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
                            "Your task is to receive a set of vehicle configuration data and predict specific values for the following key metric: SafetyDegree.\n\n"
                            "SafetyDegree:Indicates the safety level when a crash occurs. SafetyDegree is represented by the negative value of the vehicle's instantaneous speed at the time of the crash; "
                            "the higher the speed, the more negative the value, indicating a more dangerous crash. Therefore, SafetyDegree comprehensively considers the collision and obstacle avoidance ability of the autonomous vehicle in the current scenario to quantify its safety. "
                            "The calculation formula is as follows:\n\n"
                            "If a crash occurs: SafetyDegree = -collSpeed(res), where collSpeed(res) is the speed at the moment of the crash.\n\n"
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
                            f"It is known that the vehicle has experienced a collision.Please predict and return a specific value for the SafetyDegree safety performance metric based on the following configuration data:\n\n"
                            f"Configuration data: {{{config_data_str}}}\n\n"
                            "The output format should be:SafetyDegree:value\n\n"
                            "Please start your prediction based on the provided configuration data."
                        )
                    },
                    {
                        "from": "assistant",
                        "value": f"SafetyDegree:{round(row['SaftyDegree'], 3)}"
                    }
                ]
            }

            json_data.append(entry)
            id_counter += 1

        # 保存生成的 JSON 数据到文件
        json_output_file = f'./trainData/trainData22_{i}.json'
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
                            "Your task is to receive a set of vehicle configuration data and predict specific values for the following key metric: SafetyDegree.\n\n"
                            "SafetyDegree:Indicates the safety level when a crash occurs. SafetyDegree is represented by the negative value of the vehicle's instantaneous speed at the time of the crash; "
                            "the higher the speed, the more negative the value, indicating a more dangerous crash. Therefore, SafetyDegree comprehensively considers the collision and obstacle avoidance ability of the autonomous vehicle in the current scenario to quantify its safety. "
                            "The calculation formula is as follows:\n\n"
                            "If a crash occurs: SafetyDegree = -collSpeed(res), where collSpeed(res) is the speed at the moment of the crash.\n\n"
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
                            f"It is known that the vehicle has experienced a collision.Please predict and return a specific value for the SafetyDegree safety performance metric based on the following configuration data:\n\n"
                            f"Configuration data: {{{config_data_str}}}\n\n"
                            "The output format should be:SafetyDegree:value\n\n"
                            "Please start your prediction based on the provided configuration data."
                        )
                    },
                    {
                        "from": "assistant",
                        "value": f"SafetyDegree:{round(row['SaftyDegree'], 3)}"
                    }
                ]
            }

            json_data.append(entry)
            id_counter += 1
        # 保存生成的 JSON 数据到文件
        json_output_file = f'./testData/testData22_{i}.json'
        os.makedirs(os.path.dirname(json_output_file), exist_ok=True)
        with open(json_output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)

        print(f"Normalized JSON file has been saved as {json_output_file}")
        i=i+1
