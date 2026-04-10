from single_agent_1114 import graph
from langchain_core.messages import HumanMessage

# %%
## 改写为函数形式，方便调用
def predict(trajectory):
    events = graph.invoke(
        {
            "messages": [
                HumanMessage(content=(
                            "## task:"
                            "阅读并理解轨迹信息，根据轨迹信息的特征对用户的身份进行分析，并给出分析结果并绘制图表体现出其轨迹的特征。推断他的身份、职业、收入水平、居住地等。"
                            "判断他可能是下列身份中的哪1个：{'全职妈妈', '网络诈骗犯', '无业游民', '个体工商户', '流浪乞讨人员', '学生', '慈善志愿者', '犯罪嫌疑人', '医生', '科技创业者', '非法赌博组织成员', '盗窃团伙成员', '夜店工作人员', '色情服务提供者', '吸毒者', '自由职业者', '企业职工'}。"
                            "如果信息不能够支撑给出确定的唯一身份，请给出1到2个最可能的身份"
                            "## steps:"
                            "1. 你需要先理解他的轨迹信息，然后根据轨迹信息的预设多个分析维度。"
                            "2. 针对一个分析维度进行分析"
                            "3. 绘制支持该分析结果的图表"
                            "4. 循环迭代第2、3步,直至完成所有分析维度。"
                            "5. 给出总结性结论。"
                            )),
                HumanMessage(content=trajectory),
            ],
        },
        # Maximum number of steps to take in the graph
        {"recursion_limit": 20},
    )
    res = [x.identity for x in events['final_response'].label]
    return res


# %%
## 读取所有轨迹数据
import os
import json

def read_json_files(folder_path):
    all_data = []
    # 确保提供的路径是存在的
    if not os.path.exists(folder_path):
        print(f"指定的文件夹路径不存在: {folder_path}")
        return

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        # 检查文件是否以.json结尾
        if filename.endswith(".json"):
            file_path = os.path.join(folder_path, filename)
            # 打开并读取json文件
            with open(file_path, 'r', encoding='utf-8') as file:
                try:
                    data = json.load(file)
                    all_data.extend(data.values())
                    # print(f"文件 {filename} 的内容：")
                    # print(data)
                except json.JSONDecodeError as e:
                    print(f"文件 {filename} 不是一个有效的JSON文件：{e}")
    return all_data

# 使用示例
folder_path = 'data\轨迹仿真数据'  # 替换为你的文件夹路径
all_data = read_json_files(folder_path)

# %%
## 批量执行并获取预测结果
predict_results = []
for data in all_data:
    label = data['label']
    trajectory = data['trajectory']
    trajectory = json.dumps(trajectory,ensure_ascii=False)
    try:
        predicted= predict(trajectory)
    except Exception as e:
        # raise e
        print(e)
        predicted = "ERROR"

    predict_results.append({"label":label,"predicted":predicted})
predict_results
