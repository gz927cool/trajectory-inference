### 轨迹数据统计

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
                    current_data = []
                    for name,trajectory in data.items():
                        trajectory['name']=name
                        current_data.append(trajectory)
                    all_data.extend(current_data)
                    # print(f"文件 {filename} 的内容：")
                    # print(data)
                except json.JSONDecodeError as e:
                    print(f"文件 {filename} 不是一个有效的JSON文件：{e}")
    return all_data

# 使用示例
folder_path = 'data\轨迹仿真数据'  # 替换为你的文件夹路径
all_data = read_json_files(folder_path)

traj_counts = []
for item in all_data:
    traj_count = sum([len(x_day['activities']) for x_day in item['trajectory']])
    # print(item['label'])
    # print(item['name'])
    # print(traj_count)
    traj_counts.append({'label':item['label'], 'name':item['name'], 'num':traj_count})
# print(traj_counts)
    # break
import pandas  as  pd

pd.DataFrame(traj_counts).to_excel('轨迹数据量统计1111.xlsx')