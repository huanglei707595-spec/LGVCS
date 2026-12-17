from fontTools.misc.plistlib import end_true
from openai import OpenAI
import json
import numpy as np
import re
from pymoo.core.problem import ElementwiseProblem
from VCS_FuzzDuplicateElimination import FuzzDuplicateElimination
from modelscope import AutoModelForCausalLM, AutoTokenizer
from pymoo.operators.crossover.sbx import SBX
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.mutation.pm import PolynomialMutation
import csv
import os
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
# 标准化每个目标列
from sklearn.preprocessing import StandardScaler
import random
import time
from scipy.spatial.distance import cdist
import torch
from crash_predictor import CrashPredictor
from copy import deepcopy
# 参数范围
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
# 归一化函数
def normalize(value, min_value, max_value):
    return (value - min_value) / (max_value - min_value)
def normalizeXF(XF_array):
    X_part=XF_array[:,:12]
    F_part=XF_array[:,12:]
    normalized_X=[]
    for row in X_part:
        normalized_row=[]
        for idx,(key,(min_val,max_val)) in enumerate(config_ranges.items()):
            normalized_val=normalize(row[idx],min_val,max_val)
            normalized_row.append(normalized_val)
        normalized_X.append(normalized_row)
    normalized_X=np.array(normalized_X)

    F_min=F_part.min(axis=0)
    F_max=F_part.max(axis=0)
    normalized_F=(F_part-F_min)/(F_max-F_min)

    normalized_XF=np.hstack((normalized_X,normalized_F))
    return normalized_XF
'''
def calc_similarity(g1,g2):
    x1=np.array([np.concatenate((ind.X,ind.F)) for ind in g1])
    x2 = np.array([np.concatenate((ind.X, ind.F)) for ind in g2])
    x1_norm=normalizeXF(x1)
    x2_norm=normalizeXF(x2)
    dists=cdist(x1_norm,x2_norm,metric='euclidean')
    min_dists=np.min(dists,axis=1)
    avg_dist=np.mean(min_dists)
    similarity=np.exp(-avg_dist)
    return similarity
'''
def calc_similarity(g1,g2):
    x1=np.array([np.concatenate((ind.X,ind.F)) for ind in g1])
    x2 = np.array([np.concatenate((ind.X, ind.F)) for ind in g2])
    x1_norm=normalizeXF(x1)
    x2_norm=normalizeXF(x2)
    config_dists=cdist(x1_norm[:,:12],x2_norm[:,:12],metric='euclidean')
    min_config_dists=np.min(config_dists,axis=1)
    avg_config_dist=np.mean(min_config_dists)
    config_similarity=np.exp(-avg_config_dist)

    F_dists = cdist(x1_norm[:,12:], x2_norm[:,12:], metric='euclidean')
    min_F_dists = np.min(F_dists, axis=1)
    avg_F_dist = np.mean(min_F_dists)
    F_similarity = np.exp(-avg_F_dist)

    return (config_similarity+F_similarity)/2



def find_available_filename(folder_path):
    # 初始化模型计数器为1
    model_counter = 1
    writtenPath = f"{folder_path}{model_counter}.csv"
    # 检查文件夹中是否存在以'model'开头的文件名，如果有，递增计数器
    while os.path.exists(writtenPath):
        model_counter += 1
        writtenPath = f"{folder_path}{model_counter}.csv"
    print(writtenPath)
    return writtenPath
#读取数据文件safetyDegree0Model
def getCluster_center(num_clusters, csvpath="../Data/turnRain/Original/file_storage_1.csv"):
    data = pd.read_csv(csvpath)
    X = data.iloc[:, :12].values  # 假设前12列是特征数据
    column_names = data.columns[:12]
    #return X[:num_clusters]
    return X[-num_clusters:]
def getCluster_center1(num_clusters, csvpath="../Data/xingrenRain/Original/file_storage_1.csv"):
    data = pd.read_csv(csvpath)
    X = data.iloc[:, :12].values  # 假设前12列是特征数据
    column_names = data.columns[:12]
    #return X[:num_clusters]
    return X[-num_clusters:]
# 解析每个 [] 里的数值
def parse_values(s):
    items = s.split(',')
    values = []
    for item in items:
        key, value = item.split(':')
        values.append(float(value))
    return np.array(values)
def main():
    global f_r_model
    global writtenPath_model
    client = OpenAI(
        # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
        api_key="sk-a95cc7bd2d464df1a68ee8d2bdc44775",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    writtenPath_model = find_available_filename(
        "../Data/turnRain/Real/modelWithReal_model")  # TODO need to connect to the real dataset
    f_r_model = open(writtenPath_model, "a+")
    global writer_model
    writer_model = csv.writer(f_r_model)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    isCrashModel = CrashPredictor().to(device)
    isCrashModel.load_state_dict(torch.load('fine_tuned_collision_predict_model-8.pt', map_location=device))
    isCrashModel.eval()

    tokenizer1 = AutoTokenizer.from_pretrained("../Model/isCrashModel_final", trust_remote_code=True)
    model1 = AutoModelForCausalLM.from_pretrained(
        "../Model/isCrashModel",
        device_map="auto",
        trust_remote_code=True
    ).eval()
    model1.generation_config.top_p = 0.5

    tokenizer2 = AutoTokenizer.from_pretrained("../Model/safetyDegree0Model_final", trust_remote_code=True)
    model2 = AutoModelForCausalLM.from_pretrained(
        "../Model/safetyDegree0Model",
        device_map="auto",
        trust_remote_code=True
    ).eval()
    model2.generation_config.top_p = 0.5

    tokenizer3 = AutoTokenizer.from_pretrained("../Model/safetyDegree1Model_final", trust_remote_code=True)
    model3 = AutoModelForCausalLM.from_pretrained(
        "../Model/safetyDegree1Model",
        device_map="auto",
        trust_remote_code=True
    ).eval()
    model3.generation_config.top_p = 0.5

    problem = carlaProblem(isCrashModel,model1,model2,model3,tokenizer1,tokenizer2,tokenizer3)

    crossover = SBX(prob=0.9, eta=15)
    mutation = PolynomialMutation(eta=20)
    cluster_centers = getCluster_center(50)
    # 创建 NSGA-II 算法实例并传递初始种群
    algorithm = NSGA2(
        pop_size=50,
        eliminate_duplicates=FuzzDuplicateElimination(),
        sampling=cluster_centers,
        crossover=crossover,
        mutation=mutation,
    )
    algorithm.setup(problem, termination=('n_gen', 60),verbose=False,save_history=False)
    top_n = 25  # 你也可以设成 pop_size // 2

    local_optima_count=0
    history_top_n=[]
    while algorithm.has_next():
        pop = algorithm.ask()
        algorithm.evaluator.eval(problem, pop)
        # 非支配排序
        F = NonDominatedSorting().do(pop.get("F"), only_non_dominated_front=False)
        flat_F=np.concatenate(F)
        sorted_indices=flat_F[:top_n]
        current_top_n = pop[sorted_indices]
        history_top_n.append([ind for ind in current_top_n])
        if len(history_top_n)>3:
            history_top_n.pop(0)
        tirgger=False
        if len(history_top_n) ==3:
            sim1=calc_similarity(history_top_n[0],history_top_n[1])
            sim2=calc_similarity(history_top_n[1],history_top_n[2])
            sim3=calc_similarity(history_top_n[0],history_top_n[2])
            print("======================================")
            print(f"{sim1}:{sim2}:{sim3}")
            if sim1>0.76 and sim2>0.76 and sim3>0.76:
                tirgger=True
        if tirgger:
            local_optima_count += 1

            # 1️⃣ 找出当前种群中最优和最差的个体
            F_values = pop.get("F")
            scaler = StandardScaler()
            F_values_normalized = scaler.fit_transform(F_values)

            # 然后再按标准化后的目标值找到最优和最差的个体
            best_idx = np.argmin(np.sum(F_values_normalized, axis=1))  # 最小的最好
            worst_idx = np.argmax(np.sum(F_values_normalized, axis=1))  # 最大的最差
            best_ind = pop[best_idx]
            worst_ind = pop[worst_idx]
            best_X = best_ind.X
            best_F = best_ind.F
            worst_X = worst_ind.X
            worst_F = worst_ind.F

            feature_names = [
                'max_rpm', 'dampRateFullT', 'dampRateZero_CE', 'dampRateZero_CD',
                'gearSwitchTime', 'clutchStrength', 'mass', 'dragCoeff',
                'tireFric', 'dampRate', 'radius', 'maxBrakeTorque'
            ]
            # 4️⃣ 生成SE（最佳个体）
            SE_features = ", ".join([f"{k}:{v:.3f}" for k, v in zip(feature_names, best_X)])
            SE_metrics = f"SafetyDegree:{best_F[0]:.3f}, TET:{best_F[1]:.3f}, TIT:{best_F[2]:.3f}"
            SE_string = "{" + SE_features + ", " + SE_metrics + "}"

            # 5️⃣ 生成SF（最差个体）
            SF_features = ", ".join([f"{k}:{v:.3f}" for k, v in zip(feature_names, worst_X)])
            SF_metrics = f"SafetyDegree:{worst_F[0]:.3f}, TET:{worst_F[1]:.3f}, TIT:{worst_F[2]:.3f}"
            SF_string = "{" + SF_features + ", " + SF_metrics + "}"
            instruction = f"""You are a professional autonomous driving test vehicle configuration data generation assistant, skilled in generating new unsafe vehicle configuration data based on existing unsafe data. Currently, we aim to search for vehicle configuration data in the Carla simulator that causes the World on Rails autonomous driving system to encounter unsafe situations using the NSGA-II multi-objective search algorithm.
            The search objectives include:
            min(SafetyDegree): SafetyDegree represents safety. If a collision occurs, it uses the negative value of the vehicle's instantaneous speed at the time of the collision. If no collision occurs, it uses the minimum distance between the autonomous vehicle and the obstacle.
            max(TET): TET represents the duration for which the test vehicle is near potential collision danger and its TTC value is below a threshold value (TTC) within a time period H. If SafetyDegree < 0, the value is 0.
            max(TIT): TIT uses the integral of TTC to calculate the safety level, considering the change in safety levels for different TTC values below a certain threshold. This indicator is used to determine the risk level of a collision during a time period H. If SafetyDegree < 0, the value is 0.
            min(diff): diff represents the largest percentage change in any modified parameter compared to its initial value.
            min(numdiff): numdiff represents the number of parameters modified compared to the initial values.
            The vehicle configuration data and its initial values are as follows:
            max_rpm: Maximum engine RPM. Initial value: 5800, change range: [4200,7000]
            dampRateFullT: Damping ratio when the throttle is fully open. Initial value: 0.15, change range: [0.1, 0.2]
            dampRateZero_CE: Damping ratio when the throttle is closed and the clutch is engaged. Initial value: 2, change range: [1.0, 3.0]
            dampRateZero_CD: Damping ratio when the throttle is closed and the clutch is disengaged. Initial value: 0.35, change range: [0.2, 0.4]
            gearSwitchTime: Gear shift time. Initial value: 0.5, change range: [0.3, 0.6]
            clutchStrength: Clutch strength. Initial value: 10, change range: [8.0, 12.0]
            mass: Vehicle mass. Initial value: 2404, change range: [2040, 2700]
            dragCoeff: Drag coefficient of the vehicle body. Initial value: 0.3, change range: [0.2, 0.5]
            tireFric: Coefficient of tire friction. Initial value: 3.5, change range: [1.0, 3.9]
            dampRate: Damping rate of the wheels. Initial value: 0.25, change range: [0.2, 0.3]
            radius: Wheel radius. Initial value: 35.5, change range: [31.7, 37.0]
            maxBrakeTorque: Maximum braking torque. Initial value: 1500, change range: [1200, 1650]
            For each modified parameter, if the absolute difference between the new value and the initial value is less than the given threshold, the modification is discarded, and the initial value is retained. The threshold values are as follows:
            [max_rpm:28.0, dampRateFullT:0.008, dampRateZero_CE:0.08, dampRateZero_CD:0.016, gearSwitchTime:0.024, clutchStrength:0.16, mass:13.2, dragCoeff:0.024, tireFric:0.116, dampRate:0.008, radius:0.212, maxBrakeTorque:9.0]
            Your task is to generate more diverse and challenging scenarios by varying poorer vehicle configuration parameters that would otherwise not meet the search goal, based on the reference examples of vehicle configuration data we provide. Each configuration must be tuned according to the constraints described above and match the search goal.
            The following vehicle configuration data SE are the vehicle configurations that match the search objectives and that place the vehicle in an unsafe situation to a greater extent:
            {SE_string}
            The following vehicle configuration data SF are vehicle configurations that do not quite fit the search objectives and do not effectively place the vehicle in an unsafe situation:
            {SF_string}
            Please change the SF vehicle configuration data to generate 5 new,more diverse and valid vehicle configuration data based on the above information and the vehicle configuration data information provided.
            The output format is:
            {{[max_rpm:value,dampRateFullT:value,dampRateZero_CE:value,dampRateZero_CD:value,gearSwitchTime:value,clutchStrength:value,mass:value,dragCoeff:value,tireFric:value,dampRate:value,radius:value,maxBrakeTorque:value],....,[]}}
            Please start the generation and format the output strictly according to the requirements, do not output redundant text analysis information.""".strip()
            # 2️⃣ 伪代码生成两个新个体（你可以换成交叉/插值/扰动等逻辑）
            completion = client.chat.completions.create(
                model="qwen-plus-2025-04-28",
                messages=[
                    {'role': 'system', 'content': 'You are a helpful assistant.'},
                    {'role': 'user', 'content': instruction}],
            )
            content = json.loads(completion.model_dump_json())["choices"][0]["message"]["content"]
            # 正则提取所有 [ ] 中内容
            matches = re.findall(r'\[(.*?)\]', content)
            # 得到 new_X1 和 new_X2
            new_X1 = parse_values(matches[0])
            new_X2 = parse_values(matches[1])
            new_X3 = parse_values(matches[2])
            new_X4 = parse_values(matches[3])
            new_X5 = parse_values(matches[4])


            # 3️⃣ 替换掉当前种群中两个最差个体（比如直接替换最差+次差）
            # 简单做法：用新个体替换当前种群中两个任意个体（比如最差两个）
            sorted_indices = np.argsort(np.sum(F_values, axis=1))  # 从好到差排序
            replace_indices = sorted_indices[-5:]  # 最差两个

            pop[replace_indices[0]].X = new_X1
            pop[replace_indices[1]].X = new_X2
            pop[replace_indices[2]].X = new_X3
            pop[replace_indices[3]].X = new_X4
            pop[replace_indices[4]].X = new_X5


            # 4️⃣ 重新评估修改后的个体（可以单评估两个，也可以整个pop）
            algorithm.evaluator.eval(problem, pop)

            F_values_update=np.array([ind.F for ind in pop])
            nds=NonDominatedSorting().do(F_values_update,only_non_dominated_front=False)
            replace_indices=sorted_indices[-5:]
            for i,idx in enumerate(replace_indices):
                rank=None
                for front_rank,front in enumerate(nds):
                    if idx in front:
                        rank=front_rank
                        break
                print(f"個體{i+1}在{rank}")




        # 更新算法状态
        algorithm.tell(infills=pop)



    # obtain the result objective from the algorithm
    res = algorithm.result()
    print(f"局部最优次数:{local_optima_count}")
    print(f"count1:{problem.count1},count2:{problem.count2},count3:{problem.count3},count4:{problem.count4}")
    f_r_model.close()




class carlaProblem(ElementwiseProblem):
    def __init__(self,isCrashModel,model1,model2,model3,tokenizer1,tokenizer2,tokenizer3):
        self.isCrashModel=isCrashModel
        self.model1 = model1
        self.model2 = model2
        self.model3 = model3
        self.tokenizer1 = tokenizer1
        self.tokenizer2 = tokenizer2
        self.tokenizer3 = tokenizer3
        self.isCrashModelPath = None
        self.safetyDegree0ModelPath = None
        self.safetyDegree1ModelPath = None
        self.count1=0
        self.count2=0
        self.count3=0
        self.count4=0
        super().__init__(n_var=12,
                         n_obj=5,  # 目标 3+TIT+TET
                         n_ieq_constr=1,  # 限制
                         xl=[4200, 0.1, 1.0, 0.2, 0.3, 8.0, 2040, 0.2, 1.0, 0.2, 31.7, 1200],
                         xu=[7000, 0.2, 3.0, 0.4, 0.6, 12.0, 2700, 0.5, 3.9, 0.3, 37.0, 1650]
                         )

# 多目标搜索计算
    def _evaluate(self, x, out, *args, **kwargs):  # 这个方法是对种群中的个体一个一个进行处理

        np.set_printoptions(suppress=True)
        th1 = 0.1
        unchange_count, x_after_th, maxPercent = self.unchangeCounter(x, th1)
        x = x_after_th
        x = [float('%.3f' % i) for i in x]
        x = np.array(x)
        param_names = list(config_ranges.keys())
        # 对每个值进行归一化
        normalized_x = [round(normalize(val, *config_ranges[name]),3) for val, name in zip(x, param_names)]
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        X_tensor = torch.tensor(normalized_x, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            output = self.isCrashModel(X_tensor)
            prob = output.item()
            isCrash = int(prob > 0.5)


        changed = 12 - unchange_count
        prompt1=self.generate_safetydegree_prompts1(x)
        response, history = self.model1.chat(self.tokenizer1, prompt1, history=None)
        result=self.parse_prediction(response)

        required_fields = {'TET', 'TIT'}
        retry_count = 0
        max_retries = 3  # 可以设个最大重试次数，避免死循环

        while (result is None or not required_fields.issubset(result.keys())) and retry_count < max_retries:
            # 如果result为空，或者缺少必要字段，就重新推理
            response, history = self.model1.chat(self.tokenizer1, prompt1, history=None)
            result = self.parse_prediction(response)
            retry_count += 1

        # 提取字段
        if result is not None:
            TET = result.get('TET')
            TIT = result.get('TIT')
        else:
            TET,TIT=None,None
        # 检查并赋随机数
        if TET in [None, '']:
            TET = round(random.uniform(0, 1.4), 3)
            self.count1+=1
        if TIT in [None, '']:
            TIT = round(random.uniform(0, 1.3), 3)
            self.count2+=1

        if isCrash == 0:
            prompt2 = self.generate_safetydegree_prompts2(x)
            response, history = self.model2.chat(self.tokenizer2, prompt2, history=None)
            result = self.parse_prediction(response)

            # 检查safetyDegree
            retry_count = 0
            max_retries = 3
            while (result is None or 'SafetyDegree' not in result) and retry_count < max_retries:
                response, history = self.model2.chat(self.tokenizer2, prompt2, history=None)
                result = self.parse_prediction(response)
                retry_count += 1
            if result is not None and 'SafetyDegree' in result and result.get('SafetyDegree') not in [None,'']:
                safetyDegree = result.get('SafetyDegree')
            else:
                safetyDegree = round(random.uniform(0, 5), 3)
                self.count3+=1

        else:
            prompt3 = self.generate_safetydegree_prompts3(x)
            response, history = self.model3.chat(self.tokenizer3, prompt3, history=None)
            result = self.parse_prediction(response)

            # 检查safetyDegree
            retry_count = 0
            max_retries = 3
            while (result is None or 'SafetyDegree' not in result) and retry_count < max_retries:
                response, history = self.model3.chat(self.tokenizer3, prompt3, history=None)
                result = self.parse_prediction(response)
                retry_count += 1
            if result is not None and 'SafetyDegree' in result and result.get('SafetyDegree') not in [None,'']:
                safetyDegree = result.get('SafetyDegree')
            else:
                safetyDegree = round(random.uniform(-5, 0), 3)
                self.count4+=1


        x = np.append(x, [safetyDegree,TIT,TET])
        writer_model.writerow(x.tolist())
        print(x)
        out["F"] = [safetyDegree, -TET, -TIT, changed, maxPercent]

    def parse_prediction(self,prediction_str):
        prediction_dict = {}
        try:
            for entry in prediction_str.split():
                key, value = entry.split(':')
                prediction_dict[key] = float(value)  # 其他值为浮点型
        except Exception:
            return None
        return prediction_dict

    def unchangeCounter(self, x, th):
        counter = 0
        default_x = [5800, 0.15, 2, 0.35, 0.5, 10, 2404, 0.3, 3.5, 0.25, 35.5, 1500]
        max_unchange, min_unchange = self.lowhigh_boundary()
        x_after_th = x
        maxPercent = 0
        for i in range(12):
            if (x[i] < max_unchange[i] and x[i] > min_unchange[i]):
                x_after_th[i] = default_x[i]
                counter += 1
            else:
                perc = abs(x_after_th[i] - default_x[i]) / default_x[i]
                if (perc > maxPercent):
                    maxPercent = perc
        return counter, x_after_th, maxPercent

        # 约束条件计算
    def lowhigh_boundary(self):
        th_low = []
        th_high = []
        origin_phy = [5800, 0.15, 2, 0.35, 0.5, 10, 2404, 0.3, 3.5, 0.25, 35.5, 1500]
        for i in origin_phy:
            if (i > 1000):
                th_high.append(i * 1.01)
                th_low.append(i * 0.99)
            elif (i > 100):
                th_high.append(i * 1.02)
                th_low.append(i * 0.98)
            elif (i > 1):
                th_high.append(i * 1.04)
                th_low.append(i * 0.96)
            else:
                th_high.append(i * 1.08)
                th_low.append(i * 0.92)
        return th_high, th_low

    def generate_safetydegree_prompts1(self,X):
        param_names = list(config_ranges.keys())
        # 对每个值进行归一化
        normalized_x = [normalize(val, *config_ranges[name]) for val, name in zip(X, param_names)]

        # 构建配置字符串
        config_data_str = "\n".join(f"{name}: {round(value, 3)}" for name, value in zip(param_names, normalized_x))
        prompt = (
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
        return prompt

    def generate_safetydegree_prompts2(self,X):
        param_names = list(config_ranges.keys())
        # 对每个值进行归一化
        normalized_x = [normalize(val, *config_ranges[name]) for val, name in zip(X, param_names)]

        # 构建配置字符串
        config_data_str = "\n".join(f"{name}: {round(value, 3)}" for name, value in zip(param_names, normalized_x))
        prompt = (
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
        return prompt

    def generate_safetydegree_prompts3(self,X):
        param_names = list(config_ranges.keys())
        # 对每个值进行归一化
        normalized_x = [normalize(val, *config_ranges[name]) for val, name in zip(X, param_names)]

        # 构建配置字符串
        config_data_str = "\n".join(f"{name}: {round(value, 3)}" for name, value in zip(param_names, normalized_x))
        prompt = (
            "You are a professional autonomous driving simulation prediction assistant, "
            "skilled in predicting safety performance metrics of the World on Rails autonomous driving system "
            "in the Carla simulator based on detailed vehicle configuration data. "
            "Your task is to receive a set of vehicle configuration data and predict specific values for the following key metric: SafetyDegree.\n\n"
            "SafetyDegree: Indicates the safety level when a crash occurs. SafetyDegree is represented by the negative value of the vehicle's instantaneous speed at the time of the crash; "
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
            "It is known that the vehicle has experienced a collision. Please predict and return a specific value for the SafetyDegree safety performance metric based on the following configuration data:\n\n"
            f"Configuration data: {{{config_data_str}}}\n\n"
            "The output format should be: SafetyDegree:value\n\n"
            "Please start your prediction based on the provided configuration data."
        )
        return prompt

if __name__ == '__main__':
    start=time.time()
    main()
    end=time.time()
    time=end-start
    minutes=int(time // 60)
    seconds=time % 60
    if minutes >0:
        print(f"time:{minutes}min{seconds:.2f}s")
    else:
        print(f"time:{seconds:.2f}s")