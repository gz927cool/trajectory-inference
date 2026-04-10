# %%
import os
from dotenv import load_dotenv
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
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Literal

# 加载环境变量
load_dotenv()

import json
with open("data\轨迹仿真数据\样例轨迹.json","r",encoding="utf-8") as f:
    data = json.load(f)
    # print(data)
trajectory = data['张三']['trajectory']
trajectory = json.dumps(trajectory,ensure_ascii=False)  

print(trajectory)

# %%
python_repl_tool = PythonREPLTool()
llm  = ChatOpenAI(model= 'gpt-4o', api_key=os.getenv("API_KEY"),base_url=os.getenv("API_BASE"),temperature=0)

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

## 你可以使用工具来完成分析任务，但是遇到无法解决的错误时，可以选择跳过当前步骤，继续后面的步骤。
## 使用代码工具时,请直接提供正确且完整的代码，不要任何额外的说明
## 请一步一步的进行分析，不要一次性给出所有结果。
"""
tools = [python_repl_tool]
# graph = create_react_agent(llm, tools, state_modifier=system_prompt)
inputs = {"messages":[("user","")]}

# %%
from typing import Union, List
from pydantic import BaseModel, Field

class Identity(BaseModel):
    identity: str = Field(..., enum=['全职妈妈', '网络诈骗犯', '无业游民', '个体工商户', '流浪乞讨人员', '学生', '慈善志愿者', '犯罪嫌疑人', '医生', '科技创业者', '非法赌博组织成员', '盗窃团伙成员', '夜店工作人员', '色情服务提供者', '吸毒者', '自由职业者', '企业职工'])


class PredictResponse(BaseModel):
    # 允许label字段是单个枚举值或枚举值列表
    label: List[Identity]= Field(
        ..., description="根据轨迹信息所预测的人员身份可能标签"
    )


# %%
# class PredictResponse(BaseModel):
#     label: str = Field(description="根据轨迹信息所预测的人员身份")

model_with_tools = llm.bind_tools(tools)
model_with_structured_output = llm.with_structured_output(PredictResponse)


# %% 
# ## 智能体结构定义
# class State(TypedDict):
#     messages: Annotated[list,add_messages]

class State(MessagesState):
    # Final structured response from the agent
    final_response: PredictResponse


graph_builder = StateGraph(State)

def  call_model(state:State):
    messages = [
        {"role": "system", "content": system_prompt},
    ] + state["messages"]
    response= model_with_tools.invoke(messages)
    return {"messages":[response]}


def respond(state:State):
    response = model_with_structured_output.invoke(
        [HumanMessage(content=state["messages"][-1].content)])
    return {"final_response":response}


def should_continue(state:State):
    messages = state["messages"]
    last_message  = messages[-1]
    if not last_message.tool_calls:
        return "respond"
    else:
        return "continue"


graph_builder.add_node("model",call_model)
graph_builder.add_node("tools",ToolNode(tools))
graph_builder.add_node("respond",respond)

graph_builder.add_edge(START,"model")
graph_builder.add_conditional_edges("model", should_continue,{"continue":"tools","respond":"respond"})
graph_builder.add_edge("tools","model")
graph_builder.add_edge("respond",END)
graph = graph_builder.compile()

# %%
# ## 结构显示
from IPython.display import Image, display

try:
    display(Image(graph.get_graph(xray=True).draw_mermaid_png()))
except Exception:
    # This requires some extra dependencies and is optional
    pass