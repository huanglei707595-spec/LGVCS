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
    tokenizer = AutoTokenizer.from_pretrained("../Model/Model22", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "../Model/Model22",
        device_map="auto",
        trust_remote_code=True
    ).eval()
    model.generation_config.top_p = 0.1
    # 读取测试集
    test_data = read_json('../TestData/reTest/testData21_1.json')  # 请替换为你的文件路径

    isCrash_actual = []
    TIT_actual = []
    TET_actual = []

    isCrash_predicted = []
    TIT_predicted = []
    TET_predicted = []

    isCrash_actual_1=[]
    isCrash_predicted_1=[]

    isCrash_actual_0 = []
    isCrash_predicted_0 = []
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
            isCrash=prediction['isCrash']
            TET=prediction['TET']
            TIT=prediction['TIT']
        except Exception:
            continue
        index+=1
        print("-----"+str(index)+"-----")
        print(actual_result)
        print(prediction)
        # 收集实际值和预测值
        isCrash_actual.append(actual_result['isCrash'])
        TIT_actual.append(actual_result['TIT'])
        TET_actual.append(actual_result['TET'])
        if prediction['isCrash'] <=0.0 :
            prediction['isCrash']=1
        else:
            prediction['isCrash']=0
        isCrash_predicted.append(prediction['isCrash'])
        TIT_predicted.append(prediction['TIT'])
        TET_predicted.append(prediction['TET'])

        if actual_result['isCrash'] == 1:

            isCrash_actual_1.append(actual_result['isCrash'])
            isCrash_predicted_1.append(prediction['isCrash'])
        else :

            isCrash_actual_0.append(actual_result['isCrash'])
            isCrash_predicted_0.append(prediction['isCrash'])


    # 计算isCrash的准确率和F1分数
    accuracy = accuracy_score(isCrash_actual, isCrash_predicted)
    accuracy_isCrash_1=accuracy_score(isCrash_actual_1,isCrash_predicted_1)
    accuracy_isCrash_0 = accuracy_score(isCrash_actual_0, isCrash_predicted_0)
    # 计算其他指标的RMSE
    TIT_rmse = calculate_rmse(TIT_predicted, TIT_actual)
    TET_rmse = calculate_rmse(TET_predicted, TET_actual)

    # 输出结果
    print(f'isCrash Accuracy: {accuracy}')
    print(f'isCrash=1 Accuracy: {accuracy_isCrash_1}')
    print(f'isCrash=0 Accuracy: {accuracy_isCrash_0}')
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