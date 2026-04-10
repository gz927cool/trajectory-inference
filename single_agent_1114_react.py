# %%
from typing import Annotated
from langchain_experimental.tools import PythonREPLTool
from langchain_core.tools import tool
import functools
import operator
from typing import Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langchain_core.messages import HumanMessage,AIMessage
from langgraph.graph import START,END,StateGraph
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Literal

import json
with open("data\轨迹仿真数据\样例轨迹.json","r",encoding="utf-8") as f:
    data = json.load(f)
    # print(data)
trajectory = data['张三']['trajectory']
trajectory = json.dumps(trajectory,ensure_ascii=False)  


# %%
python_repl_tool = PythonREPLTool()

llm  = ChatOpenAI(model= 'gpt-4o', api_key='sk-MAYrtIF6DkPruOiW4387E65e636a4a4f948eA8613721E2D8',base_url='https://api.gptapi.us/v1/',temperature=0)

# %%
system_prompt = """## Role:
数据分析专家 
## Background:
你是一个数据分析专家,通过可视化分析协助用户完成轨迹分析任务,具有社会科学研究背景。
## Skills:
- 使用python进行数据分析计算
- 利用matplotlib进行数据可视化
- 具有强大的写作能力
- 具有良好的逻辑思维能力
## Goals:
你需要输出图文并茂的分析报告,任何你生成的图表都是用户可见的
## Constrains:
生成图片时都要加入mpl.rcParams['font.family'] = ['SimHei']
"""
tools = [python_repl_tool]
graph = create_react_agent(llm, tools, state_modifier=system_prompt)
inputs = {"messages":[("user","")]}

# %%
from IPython.display import Image, display

try:
    display(Image(graph.get_graph(xray=True).draw_mermaid_png()))
except Exception:
    # This requires some extra dependencies and is optional
    pass