import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib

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
        df = df[df['SaftyDegree'] != 11.549]
        df = df[df['SaftyDegree'] <= 7]
        # 初始化变量
        sampled_data = pd.DataFrame(columns=df.columns)
        isCrash_1_count = 0
        isCrash_0_count = 0
        id_counter = 1
        remaining_data = pd.DataFrame(columns=df.columns)  # 用来存储剩余未读到的数据

        # 按行处理数据
        for idx, row in df.iterrows():
            # 如果 isCrash == 0，加入到 sampled_data 中
            if row['isCrash'] == 0:
                sampled_data = pd.concat([sampled_data, pd.DataFrame([row])], ignore_index=True)

            # 更新计数器
            if row['isCrash'] == 1:
                isCrash_1_count += 1

            # 检查是否满足条件：数据量 >= 500，且 isCrash=1 的数量 >= 9
            if len(sampled_data) + isCrash_1_count >= 1500 and isCrash_1_count >= 9:
                # 将后续未读到的数据筛选出 isCrash == 0 的部分
                remaining_data = df.iloc[idx + 1:]  # 获取剩余的数据
                remaining_data = remaining_data[remaining_data['isCrash'] == 0]  # 仅保留 isCrash == 0 的数据
                break
        print(len(sampled_data))
        print(isCrash_1_count)
        print(len(remaining_data))
        #sampled_data = sampled_data[sampled_data['SaftyDegree'] <= 7]
        #remaining_data = remaining_data[remaining_data['SaftyDegree'] <= 7]
        print(len(sampled_data))
        print(isCrash_1_count)
        print(len(remaining_data))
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
                            "Your task is to receive a set of vehicle configuration data and predict specific values for the following key metric: SafetyDegree.\n\n"
                            "SafetyDegree:Indicates the safety level when no crash occurs. SafetyDegree is based on the minimum distance between the autonomous vehicle and obstacles; "
                            "the larger the distance, the safer the situation. Therefore, SafetyDegree comprehensively considers the collision and obstacle avoidance ability of the autonomous vehicle in the current scenario to quantify its safety. "
                            "The calculation formula is as follows:\n\n"
                            "If no crash occurs: SafetyDegree = minDis(res), where minDis(res) is the minimum distance between the vehicle and obstacles.\n\n"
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
                            f"It is known that the vehicle has not experienced a collision. Please predict and return a specific value for the SafetyDegree safety performance metric based on the following configuration data:\n\n"
                            f"Configuration data: {{{config_data_str}}}\n\n"
                            "The output format should be: SafetyDegree:value\n\n"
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
        json_output_file = f'./trainData/trainData19_{i}.json'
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
                            "SafetyDegree:Indicates the safety level when no crash occurs. SafetyDegree is based on the minimum distance between the autonomous vehicle and obstacles; "
                            "the larger the distance, the safer the situation. Therefore, SafetyDegree comprehensively considers the collision and obstacle avoidance ability of the autonomous vehicle in the current scenario to quantify its safety. "
                            "The calculation formula is as follows:\n\n"
                            "If no crash occurs: SafetyDegree = minDis(res), where minDis(res) is the minimum distance between the vehicle and obstacles.\n\n"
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
                            f"It is known that the vehicle has not experienced a collision. Please predict and return a specific value for the SafetyDegree safety performance metric based on the following configuration data:\n\n"
                            f"Configuration data: {{{config_data_str}}}\n\n"
                            "The output format should be: SafetyDegree:value\n\n"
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
        json_output_file = f'./testData/testData19_{i}.json'
        os.makedirs(os.path.dirname(json_output_file), exist_ok=True)
        with open(json_output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)

        print(f"Normalized JSON file has been saved as {json_output_file}")
        i=i+1
