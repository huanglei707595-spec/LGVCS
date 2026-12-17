import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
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

# Read the two CSV files
csv_file1 = './balanced_data.csv'
csv_file2 = './balanced_data_test.csv'

# Load the data from both files
data1 = pd.read_csv(csv_file1)
data2 = pd.read_csv(csv_file2)

# Concatenate the data
data = pd.concat([data1, data2], ignore_index=True)
print(len(data))

# Remove rows where SafetyDegree == 11.549
data = data[data['SaftyDegree'] != 11.549]

# Filter data where SafetyDegree >= 0
negative_safety_data = data[data['SaftyDegree'] < 0]

print(len(negative_safety_data))

# Divide SafetyDegree into bins (e.g., 0-1, 1-2, etc.)
bins = [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0]
labels = ['-10~-9', '-9~-8', '-8~-7', '-7~-6', '-6~-5', '-5~-4', '-4~-3', '-3~-2', '-2~-1', '-1~0']

negative_safety_data['SafetyDegree_bin'] = pd.cut(negative_safety_data['SaftyDegree'], bins=bins, labels=labels, right=False)

# For each bin, sample 50% of the data
sampled_data = negative_safety_data.groupby('SafetyDegree_bin').sample(frac=0.5, random_state=42)
sampled_data = sampled_data.sample(frac=1, random_state=42).reset_index(drop=True)
print(len(sampled_data))
# Initialize JSON data
json_data = []
id_counter = 1

# Keep entry part unchanged and loop through the sampled data to generate JSON data
for idx, row in sampled_data.iterrows():
    # Construct normalized vehicle configuration string, rounded to 3 decimal places
    config_data_str = ', '.join([
        f"{col}:{round(normalize(row[col], *config_ranges[col]), 3)}" for col in config_columns
    ])

    # Get the value of isCrash
    isCrash = int(row['isCrash'])

    # Build JSON entry (unchanged as per your request)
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

# Save the generated JSON data to a file
json_output_file = './testData20.json'
with open(json_output_file, 'w', encoding='utf-8') as f:
    json.dump(json_data, f, ensure_ascii=False, indent=4)

print(f"Normalized JSON file has been saved as {json_output_file}")

# Plot the distribution of SafetyDegree after sampling
plt.figure(figsize=(10, 6))
sns.histplot(sampled_data['SaftyDegree'], bins=10, kde=True)
plt.title('SafetyDegree Distribution After Sampling')
plt.xlabel('SafetyDegree')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

