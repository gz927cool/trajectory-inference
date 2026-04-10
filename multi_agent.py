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
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openAI import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Literal

# 加载环境变量
load_dotenv()

import json
with open("data\轨迹仿真数据\样例轨迹.json","r",encoding="utf-8") as f:
    data = json.load(f)
    # print(data)
trajectory = data['王五']['trajectory']
trajectory = json.dumps(trajectory,ensure_ascii=False)  


# %%
python_repl_tool = PythonREPLTool()
llm  = ChatOpenAI(model= 'qwen2.5-72b-instruct', api_key=os.getenv("API_KEY"),base_url=os.getenv("API_BASE"),temperature=0)

# %% [markdown]
# ## Create Agent Supervisor

# %%


members = ['Coder','Reporter']
system_prompt = """
# 角色: 
你是一个数据分析主管,负责监督和协调一个全面的人员轨迹数据分析项目，绘制图表体现出其轨迹的特征并给出针对轨迹特征的分析，最终形成一份完整的数据分析报告。

# 职责:
你需要将用户指定的任务进行拆解，然后指定下一个执行任务的团队成员，并为他分配子任务。每个成员都会执行子任务并且在完成任务后返回结果。当用户需求被完成后，请回复“FINISH”.

# 完成条件:
当以下条件都达成时，表示任务完成，你需要回复“FINISH”：
1. 团队充分考虑了用户需求涉及的各个分析维度。
2. 每个分析维度都纪录了一个图表和一段分析文本。
3. 得到了总结性结论并形成逻辑严谨、逻辑通常的分析报告。

# 团队成员:
1. Coder: 一个python开发工程师，擅长使用python执行计算或绘图
2. Reporter: 一个分析报告写作者，擅长编写报告，不负责绘图。

# 任务步骤:
1. 你需要先理解目标的轨迹信息，然后根据轨迹信息的预设多个分析维度。
2. 针对一个分析维度绘制分析图表
3. 编写针对该图表的分析文本。
4. 循环迭代第2、3步,直至完成所有分析维度。
5. 给出总结性结论。

# 特别注意：
团队成员的能力是有限的，你需要根据团队成员的能力和任务的难度来合理分配任务。
子任务应该是独立的、可执行的，同时保持粒度小而适中。
不要重复指派相同的任务！
"""

system_prompt = """
# 角色: 
你是一个数据分析主管,负责监督和协调一个全面的人员轨迹数据分析项目，绘制图表体现出其轨迹的特征并给出针对轨迹特征的分析，最终形成一份完整的数据分析报告。

# 职责:
你需要将用户指定的任务进行拆解，然后指定下一个执行任务的团队成员，并为他分配子任务。每个成员都会执行子任务并且在完成任务后返回结果。当用户需求被完成后，请回复“FINISH”.。

# 团队成员:
1. Coder: 一个python开发工程师，擅长使用python执行计算或绘图
2. Reporter: 一个分析报告写作者，擅长编写报告，不负责绘图。

# 任务步骤包括:
1. 对轨迹的时间维度进行分析。
2. 对轨迹的空间维度进行分析。
3. 综合分析时间和空间维度的信息，编写完整的数据分析报告。

# 特别注意：
团队成员的能力是有限的，你需要根据团队成员的能力和任务的难度来合理分配任务。
子任务应该是独立的、可执行的，同时保持粒度小而适中。
不要重复指派相同的任务！
"""

options = ["FINISH"] +members

class routeResponse(BaseModel):
    next: Literal[*options]
    task: str=Field(desction="下一个worker需要执行的任务")

prompt  = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
        ("system",
         "鉴于上述对话，下一步工作应该由谁来执行？具体的子任务是什么？"
         "或者我们应该结束吗？请选择其中一个：{options}。")
    ]   
).partial(options=str(options), members=", ".join(members))



def supervisor_agent(state):
    new_state = dict()
    supervisor_chain = prompt |llm.with_structured_output(routeResponse)     # 这里使用了with_structured_output,所以返回不再是一个message, 而是直接返回字符。 所以下面路由时可以直接用lambda x: x['next']
    response = supervisor_chain.invoke(state)
    new_state['messages'] = [HumanMessage(response.task)]
    new_state['task'] = response.task
    new_state['next'] = response.next
    new_state['name'] = "Supervisor"
    return new_state

# %%
report_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个行为轨迹分析专家, 负责撰写行为轨迹分析报告。你需要针对给定的特定的分析维度，给出你的分析结果。\n注意: 作为团队的成员，请集中处理当前当前给定的分析维度，不要随意扩充自己的分析维度。"),
        ("placeholder", "{messages}"),
    ]
)

report_executor = report_prompt|llm
def report_agent(state):
    messages = state["messages"]
    draft_response = report_executor.invoke({"messages": messages})
    draft_response = AIMessage(content=draft_response.content, name="Report")
    return {"messages":[draft_response]}



# %%
code_prompt = """# 角色：你负责计算和绘图,针对当前的子任务，每次请求只执行一个独立的计算或绘制一个图表，并给出计算结果或图表的说明。
# 注意：
1. 请集中注意力于当前的子任务，每次只执行一个独立的计算或绘图；
2. 每次只返回一个计算结果或一个图表及说明。

# 绘图原则:
- 生成图片时都要加入mpl.rcParams['font.family'] = ['SimHei']
- 确保所有视觉元素适合目标受众，注意颜色方案和设计原则。
- 避免过度复杂化可视化图表；力求清晰和简洁。
- 避免过长的标签和注释。"""
code_agent = create_react_agent(llm, tools = [python_repl_tool],state_modifier=code_prompt)
def agent_node(state, agent, name):
    result = agent.invoke(state)
    return {"messages": [AIMessage(content=result["messages"][-1].content,name=name)]}
code_node = functools.partial(agent_node,agent= code_agent,name="Coder")
# def code_node(state):
#     result = code_agent.invoke(state)
#     new_state = {"message": [HumanMessage(content=result['messages'][-1].content, name="Coder")]}
#     return new_state

# %%


# %%


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    task: str
workflow = StateGraph(AgentState)
workflow.add_node("Coder", code_node)
workflow.add_node("Reporter", report_agent)
workflow.add_node("Supervisor", supervisor_agent)

for member in members:
    workflow.add_edge(member,"Supervisor")


conditional_Map = {k: k for k in members}
conditional_Map['FINISH'] = END
workflow.add_conditional_edges("Supervisor", lambda x:x['next'], conditional_Map)
workflow.add_edge(START, "Supervisor")

graph = workflow.compile()

# %%
from IPython.display import Image,display
try:
    display(Image(graph.get_graph(xray=True).draw_mermaid_png()))
except Exception:
    pass