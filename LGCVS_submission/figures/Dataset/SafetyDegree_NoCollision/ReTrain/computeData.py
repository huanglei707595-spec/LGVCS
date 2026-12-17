import pandas as pd
import os
# 合并所有的收集到的车辆配置数据
# 定义文件夹路径和需要保留的列
folder_path = "../reTrainData"  # 修改为你的文件夹路径
columns_to_keep = ['max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD',
                   'gearSwitchTime', 'clutchStrength', 'mass', 'dragCoeff', 'tireFric',
                   'dampRate', 'radius', 'maxBrakeTorque', 'SaftyDegree', 'TIT', 'TET']

# 用于存储所有处理过的CSV数据
all_data = []

# 处理每个CSV文件
for i in range(1, 37):  # 假设文件名是file_storage_1.csv到file_storage_36.csv
    file_path = os.path.join(folder_path, f'modelWithReal_realNoModel{i}.csv')
    # 读取CSV文件
    df = pd.read_csv(file_path)

    # 提取所需列
    df = df[columns_to_keep]

    # 计算isCrash列
    df['isCrash'] = df['SaftyDegree'].apply(lambda x: 1 if x < 0 else 0)

    # 添加到总数据列表中
    all_data.append(df)

# 合并所有数据
merged_data = pd.concat(all_data, ignore_index=True)

# 将合并后的数据保存为新的CSV文件
merged_data.to_csv('merged_data.csv', index=False)

print("文件处理完成，已保存为 'merged_data.csv'.")
