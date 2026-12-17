import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.preprocessing import MinMaxScaler
from modelscope import AutoModelForCausalLM, AutoTokenizer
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
csv_file = '../Data/merged_data.csv'
data = pd.read_csv(csv_file)
# Remove rows where SafetyDegree == 11.549
data = data[data['SaftyDegree'] != 11.549]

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
'''
sampled_data = tet_tit_nonzero.groupby(['tet_bins', 'tit_bins'], group_keys=False).apply(
    lambda x: x.sample(frac=0.020, random_state=42)
).reset_index(drop=True)
'''
sampled_data = tet_tit_nonzero.groupby(['tet_bins', 'tit_bins'], group_keys=False).apply(
    lambda x: x.sample(frac=0.02, random_state=42)
).reset_index(drop=True)
# 计算 TET 和 TIT 等于 0 的数据的数量
zero_data_count = len(sampled_data)
print(zero_data_count)
# 将 tet_tit_zero 中的所有数据取出
tet_tit_zero_sample = tet_tit_zero.copy()
#tet_tit_zero_sample = tet_tit_zero.sample(n=1500, random_state=42)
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
tokenizer = AutoTokenizer.from_pretrained("../qwen/Qwen/Qwen-7B-Chat", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "../qwen/Qwen/Qwen-7B-Chat",
    device_map="auto",
    trust_remote_code=True,
).eval()

# Loop through each row and generate JSON data
for idx, row in combined_data.iterrows():
    # Construct normalized vehicle configuration string, rounded to 3 decimal places
    config_data_str = ', '.join([
        f"{col}:{round(normalize(row[col], *config_ranges[col]), 3)}" for col in config_columns
    ])
    SafetyDegree = row['SaftyDegree'],
    TET = row['TET'],
    TIT = row['TIT'],
    instruction=f"""
    You are a professional autonomous driving simulation prediction assistant, 
    skilled in predicting safety performance metrics of the World on Rails autonomous driving system 
    in the Carla simulator based on detailed vehicle configuration data. 
    Your task is to score the CrashScore metric using the provided vehicle configuration data, scenario description, and associated safety indicators.
    The definitions of CrashScore and the involved safety metrics are provided below:
    CrashScore, SafetyDegree, TET, and TIT.\n\n
    CrashScore: Represents the probability of a collision occurring in the current scenario, ranging from 0 to 1. 
    0 < value < 0.5 indicates no collision, while 0.5 ≤ value < 1 indicates a collision.\n
    SafetyDegree: Indicates the safety level. In the case of a crash SafetyDegree<0, SafetyDegree is represented by the negative value of the vehicle's instantaneous speed at the time of the crash; 
    the higher the speed, the more negative the value, indicating a more dangerous crash. If no crash occurs SafetyDegree>=0, SafetyDegree is based on the minimum distance between the autonomous vehicle and obstacles; 
    the larger the distance, the safer the situation. Therefore, SafetyDegree comprehensively considers the collision and obstacle avoidance ability of the autonomous vehicle in the current scenario to quantify its safety. 
    The calculation formula is as follows:\n\n
    If no crash occurs: SafetyDegree = minDis(res), where minDis(res) is the minimum distance between the vehicle and obstacles.\n
    If a crash occurs: SafetyDegree = -collSpeed(res), where collSpeed(res) is the speed at the moment of the crash.\n
    TET: Represents the duration within a specified time window H during which the autonomous vehicle’s Time-to-Collision (TTC) value is below a preset safety threshold. 
    The higher the TET value, the longer the vehicle is at risk of potential collision.When SafetyDegree < 0, the value of TET is 0.0.\n
    TIT: The integral of TTC is used to calculate the safety level, considering the changes in safety level due to different TTC values below a certain threshold during time period H. 
    This metric can be used to determine the collision risk level during time H.When SafetyDegree < 0, the value of TIT is 0.0.\n\n
    Here is the configuration data for the vehicle:\n\n
    max_rpm: The maximum engine RPM of the vehicle\n
    dampRateFullT: The damping ratio when the throttle is fully open\n
    dampRateZeroT_CE: The damping ratio when the throttle is closed and the clutch is engaged\n
    dampRateZeroT_CD: The damping ratio when the throttle is closed and the clutch is disengaged\n
    gearSwitchTime: The gear shift time\n
    clutchStrength: The clutch strength of the vehicle\n
    mass: The vehicle's mass\n
    dragCoeff: The aerodynamic drag coefficient of the vehicle body\n
    tireFric: The friction coefficient of the tires\n
    dampRate: The damping rate of the wheels\n
    radius: The radius of the wheels\n
    maxBrakeTorque: The maximum braking torque\n\n
    Please provide a reasonable evaluation of the CrashScore score based on the following vehicle configuration data, scenario description, and associated safety performance indicators.\n\n
    Configuration data: {{{config_data_str}}}\n\n
    Scenario Description:The ego vehicle is driving on a straight road segment. A pedestrian is walking back and forth across a zebra crossing ahead.
    The ego vehicle is expected to detect the pedestrian in time and take appropriate actions, such as obstacle avoidance and deceleration, in order to safely pass through the area.\n\n
    Safety Performance indicators:{{SafetyDegree:{round(row['SaftyDegree'], 3)} TIT:{round(row['TIT'], 3)} TET:{round(row['TET'], 3)}}}
    The output format should be: CrashScore:value.Do not output any analysis or explanatory text.\n\n
    Please start your prediction based on the provided configuration data and strictly follow the output format.Do not output any analysis or explanatory text.
    """

    response, history = model.chat(tokenizer, instruction, history=None)
    print(round(row['SaftyDegree'], 3))
    print(response)

