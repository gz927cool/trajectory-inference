# %%
for s in graph.stream(
    {
        "messages": [
            HumanMessage(content=("阅读并理解轨迹信息，根据轨迹信息的特征对用户的身份进行分析。给出分析结果并绘制图表体现出其轨迹的特征。推断他的身份、职业、收入水平、居住地等。\n "
            "# 可选的身份包括:" 
            "1. 学生 2. 企业职工 3. 普通居民 4. 无业游民5. 色情服务提供者 6. 外来人员\n")),
            HumanMessage(content=trajectory),
        ]
    }
):
    if "__end__" not in s:
        # print(s)
        print(list(s.values())[0]['messages'][-1].content)
        print("----")


# %%
events = graph.stream(
    {
        "messages": [
            HumanMessage(content=(
                        "## task:"
                        "阅读并理解轨迹信息，根据轨迹信息的特征对用户的身份进行分析，并给出分析结果并绘制图表体现出其轨迹的特征。推断他的身份、职业、收入水平、居住地等。"
                        "判断他可能是下列身份中的哪一个：\n 1. 学生\n 2. 企业职工\n 3. 普通居民\n 4. 无业游民\n 5. 色情服务提供者\n 6. 外来人员\n"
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
    {"recursion_limit": 50},
)
for s in events:
    try:
        print(list(s.values())[0]['messages'][-1].content)
        print("----")
    except:
        print(list(s.values())[0])

# %% [markdown]
# ## 改为非流式输出，不保留中间数据直接计算指标

# %%
events = graph.invoke(
    {
        "messages": [
            HumanMessage(content=(
                        "## task:"
                        "阅读并理解轨迹信息，根据轨迹信息的特征对用户的身份进行分析，并给出分析结果并绘制图表体现出其轨迹的特征。推断他的身份、职业、收入水平、居住地等。"
                        "根据你的分析判断他可能是下列身份中的哪一个：{'全职妈妈', '网络诈骗犯', '无业游民', '个体工商户', '流浪乞讨人员', '学生', '慈善志愿者','医生', '科技创业者', '非法赌博组织成员', '盗窃团伙成员', '夜店工作人员', '色情服务提供者', '吸毒者', '自由职业者', '企业职工'}。"
                        "## constraint:"
                        "如果信息不能够支撑给出确定的唯一身份，请按可能性由高到低给出1到5个最可能的身份"
                        "## steps:"
                        "1. 你需要先理解他的轨迹信息，然后根据轨迹信息的预设多个分析维度。例如：活动地点类型分析，活动时间分布分析，活动规律性分析"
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
events