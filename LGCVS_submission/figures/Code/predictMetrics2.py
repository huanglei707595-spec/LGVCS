from modelscope import AutoModelForCausalLM, AutoTokenizer
from modelscope import GenerationConfig
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
# 将预测的字符串解析为字典
def parse_prediction(prediction_str):
    prediction_dict = {}
    try:
        for entry in prediction_str.split():
            key, value = entry.split(':')
            if key == 'isCrash':
                prediction_dict[key] = float(value)
            else:
                prediction_dict[key] = float(value)  # 其他值为浮点型
    except Exception as e:
        return None
    return prediction_dict
# 读取JSON文件，指定UTF-8编码
def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)
# 计算RMSE
def calculate_rmse(predictions, actuals):
    mse = np.mean((np.array(predictions) - np.array(actuals)) ** 2)
    return np.sqrt(mse)
# 主逻辑
def main():
    # 可选的模型包括: "qwen/Qwen-7B-Chat", "qwen/Qwen-14B-Chat"
    tokenizer = AutoTokenizer.from_pretrained("../Model/isCrashModel", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "../Model/isCrashModel",
        device_map="auto",
        trust_remote_code=True
    ).eval()
    model.generation_config.top_p = 0.5
    # 读取测试集
    test_data = read_json('../TestData/reTest/testData21_1.json')  # 请替换为你的文件路径


    TIT_actual = []
    TET_actual = []


    TIT_predicted = []
    TET_predicted = []


    index=0
    # 遍历测试集并进行预测
    for item in test_data:
        vehicle_config = item['conversations'][0]['value']  # 提取车辆配置
        actual_values = item['conversations'][1]['value']  # 提取实际结果

        # 解析实际结果，确保isCrash为整数，其余保持浮点数
        actual_result = {}
        for entry in actual_values.split():
            key, value = entry.split(':')
            if key == 'isCrash':
                actual_result[key] = int(value)  # 将isCrash转换为整数
            else:
                actual_result[key] = float(value)  # 其他值转换为浮点型

        # 获取预测值并解析为字典
        response, history = model.chat(tokenizer, vehicle_config, history=None)
        prediction = parse_prediction(response)
        if prediction is None:
            continue
        try:
            TET=prediction['TET']
            TIT=prediction['TIT']
        except Exception:
            continue
        index+=1
        print("-----"+str(index)+"-----")
        print(actual_result)
        print(prediction)
        # 收集实际值和预测值
        TIT_actual.append(actual_result['TIT'])
        TET_actual.append(actual_result['TET'])

        TIT_predicted.append(prediction['TIT'])
        TET_predicted.append(prediction['TET'])



    # 计算其他指标的RMSE
    TIT_rmse = calculate_rmse(TIT_predicted, TIT_actual)
    TET_rmse = calculate_rmse(TET_predicted, TET_actual)

    # 输出结果

    print(f'TIT RMSE: {TIT_rmse}')
    print(f'TET RMSE: {TET_rmse}')


if __name__ == "__main__":
    main()
'''
# 可选的模型包括: "qwen/Qwen-7B-Chat", "qwen/Qwen-14B-Chat"
tokenizer = AutoTokenizer.from_pretrained("./CarlaModel", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "./CarlaModel",
    device_map="auto",
    trust_remote_code=True
).eval()
model.generation_config.top_p=0.5
while True:
    question=input("user:")
    response, history = model.chat(tokenizer, question, history=None)
    print(response)
'''