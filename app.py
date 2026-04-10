import streamlit as st
import json
import os
from typing import Annotated
from dotenv import load_dotenv
from langchain_experimental.tools import PythonREPLTool
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage
from langgraph.graph import START,END,StateGraph
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
import matplotlib as mpl  # 首先导入matplotlib并设置后端
mpl.use('Agg')  # 强制使用非交互式后端
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re

# 加载环境变量
load_dotenv()

# 页面配置
st.set_page_config(page_title="轨迹分析系统", layout="wide")

# 侧边栏输入
with st.sidebar:
    st.title("参数配置")
    
    # API配置
    api_key = st.text_input("API Key", type="password", value=os.getenv("API_KEY", ""))
    api_base = st.text_input("API Base URL", value=os.getenv("API_BASE", "http://oneapi-dev.skytech.io/v1"))
    
    # 系统提示词
    system_prompt = st.text_area(
        "系统提示词",
        value="""## Role:
数据分析专家 
## Background:
你是一个数据分析专家,通过可视化分析协助用户完成轨迹分析任务,具有社会科学研究背景。
## Skills:
- 使用python进行数据分析计算
- 利用matplotlib进行数据可视化
- 具有强大的写作能力
- 具有良好的逻辑思维能力
## Goals:
你需要输出图文并茂的分析报告,任何你生成的图表都是用户可见的。
你需要一步一步的执行任务，在适当的时机选择：制定任务规划、绘图、分析、总结等动作直至得出完整的分析结果。
## Constrains:
如果生成计算代码，**必须**使用print输出计算结果
如果生成绘图代码，代码中**必须**加入print("Save To",f'{file_path}')语句以打印出图片路径。
如果生成绘图代码，代码中需加入mpl.rcParams['font.family'] = ['SimHei'],按png格式保存到./tmp目录下。
用户会看到你绘制的图像，不要在分析文字中重复呈现。
""",
        height=300
    )
    
    # 用户提示词
    user_prompt = st.text_area(
        "用户提示词",
        value="""
 "## task:"
"阅读并理解轨迹信息，根据轨迹信息的特征对用户的身份进行分析,并给出分析结果,推断他的身份、职业、收入水平、居住地等。"
"根据你的分析判断他可能是下列身份中的哪一个：{'全职妈妈', '网络诈骗犯', '无业游民', '个体工商户', '流浪乞讨人员', '学生', '慈善志愿者','医生', '科技创业者', '非法赌博组织成员', '盗窃团伙成员', '夜店工作人员', '色情服务提供者', '吸毒者', '自由职业者', '企业职工'}。"
"## steps:"
"1. 你需要先理解他的轨迹信息，然后根据轨迹信息的预设多个分析维度。例如：活动地点类型分析，活动时间分布分析，活动规律性分析"
"2. 针对一个分析维度进行分析"
"4. 循环迭代第2步,直至完成所有分析维度。"
"5. 给出总结性结论。"
"## constraint:"
"如果信息不能够支撑给出确定的唯一身份，请按可能性由高到低给出1到5个最可能的身份"
""",
        height=200
    )

# 主界面
st.title("轨迹分析系统")
st.subheader("agent图表生成能力演示")  # 添加小标题

# 数据输入
data_input = st.text_area("输入JSON格式的轨迹数据", height=200)

if st.button("开始分析"):
    if not api_key or not data_input:
        st.error("请填写API Key和轨迹数据")
    else:
        try:
            # 初始化工具和模型
            python_repl_tool = PythonREPLTool()
            llm = ChatOpenAI(
                model='gpt-4o',
                api_key=api_key,
                base_url=api_base,
                temperature=0
            )
            
            # 构建Agent图
            class State(MessagesState):
                pass

            graph_builder = StateGraph(State)
            
            def call_model(state: State):
                messages = [
                    {"role": "system", "content": system_prompt},
                ] + state["messages"]
                response = llm.bind_tools([python_repl_tool]).invoke(messages)
                return {"messages": [response], "figures": []}

            
            def should_continue(state: State):
                messages = state["messages"]
                last_message = messages[-1]
                if not last_message.tool_calls:
                    return "end"
                return "continue"

            graph_builder.add_edge(START, "model")
            graph_builder.add_node("model", call_model)
            graph_builder.add_node("tools", ToolNode([python_repl_tool]))
            graph_builder.add_conditional_edges(
                "model",
                should_continue,
                {
                    "continue": "tools",
                    "end": END
                }
            )
            graph_builder.add_edge("tools", "model")
            
            graph = graph_builder.compile()

            # 创建进度条
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # 执行分析
            events = graph.stream(
                {
                    "messages": [
                        HumanMessage(content=user_prompt),
                        HumanMessage(content=data_input),
                    ],
                },
                {"recursion_limit": 50},
            )

# 显示结果  
            tmp = []
            for i, s in enumerate(events):
                try:
                    message = list(s.values())[0]['messages'][-1]
                    content = message.content
                    try:
                        tool_args = message.additional_kwargs['tool_calls'][0]['function']['arguments']
                        tmp.append(tool_args)
                    except:
                        tool_args = ""

                    if isinstance(message,ToolMessage) and message.name == "Python_REPL" and message.status == "success" and "plt." in tmp[-1]:
                        # content = tmp[-1]
                        content = message.content.strip('Save To').strip().strip('\n')
                        re_match = re.match('^(\.\/[\w\/._-]+)$',content)
                        if re_match:
                            figure_path = re_match.group(1)
                            st.image(figure_path, use_column_width=True)
                    
                    else:
                        st.markdown(content)
                    
                    
                    st.markdown("---")
                    
                    # 更新进度
                    progress = min((i + 1) / 10, 1.0)
                    progress_bar.progress(progress)
                    status_text.text(f'分析进度: {int(progress*100)}%')
                except Exception as e:
                    st.error(f"处理结果时发生错误: {str(e)}")
                    continue

            status_text.text('分析完成!')
            
        except Exception as e:
            st.error(f"发生错误: {str(e)}")