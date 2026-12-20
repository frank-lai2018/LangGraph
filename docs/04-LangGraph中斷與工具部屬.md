# 8. 中斷

**`LangGraph`** 提供了兩種中斷機制：

- **動態中斷**：在圖的任意節點中呼叫 **`interrupt()`** 函式實現

  它可以放在程式碼的任意位置，並且可以根據應用邏輯設定條件觸發，所以是**動態**的。

  動態中斷提供了人機互動介面，使得呼叫者可以人為干預計算圖的執行，**是業務邏輯的一部分**。

- **靜態中斷**：在編譯或呼叫狀態圖時透過 **`interrupt_before`** 和 **`interrupt_after`** 引數設定斷點

  它是在執行前確定的，不能根據業務邏輯條件觸發，所以是**靜態**的。

  靜態中斷主要用於除錯，**不是業務邏輯的一部分**。

## 8.1. 動態中斷

### 8.1.1. 概述

**`LangGraph`** 的動態中斷機制允許使用者在圖執行過程中設定暫停點，等待外部輸入後再繼續執行，提供了人機互動介面。

當中斷觸發時，**`LangGraph`** 會透過持久化機制儲存當前圖狀態，並無限期等待直到使用者恢復執行。

中斷透過在任意圖節點中呼叫 **`interrupt()`** 函式實現，該函式可以接收任何可 **`JSON`** 序列化的值，並將該值暴露給呼叫方。

中斷觸發後，呼叫方根據 **`interrupt()`** 暴露的資訊生成反饋，重新呼叫圖時透過 **`Command`** 將反饋傳遞給計算圖，恢復圖的執行。

恢復執行後，呼叫方透過 **`Command`** 傳遞的反饋會作為 **`interrupt()`** 函式的返回值，參與後續計算。

### 8.1.2. 啟用中斷

1. 配置檢查點儲存器

2. 設定 **`thread_id`**

   如果要確保中斷後可以恢復執行，就需要儲存執行圖的完整狀態，所以必須**啟用可恢復執行**。

3. 在需要中斷的位置呼叫 **`interrupt()`**

### 8.1.3. 恢復中斷

滿足以下要求：

- 基於相同的配置再次呼叫計算圖

- 將輸入替換為 **`Command()`** 例項即可恢復執行。

**`LangGraph`** 會從中斷節點繼續執行，該節點會被再次執行。

透過 **`Command`** 例項的 **`resume`** 屬性將使用者反饋傳遞給計算圖，中斷節點重新執行時，傳遞給 **`resume`** 屬性的值將會作為 **`interrupt()`** 函式的返回值。

### 8.1.4. 常見使用模式

根據中斷髮生的位置、業務場景以及執行結構，動態中斷可以衍生出多種常見的使用模式。本節將介紹以下模式：

1. **基礎 HITL 模式**：狀態圖觸發一次中斷，獲取人類輸入後繼續執行。
2. **多個並行中斷**：多個並行任務分別產生中斷，並根據 **中斷 `ID`** 接收各自的恢復資料。
3. **審批模式**：根據人類審批（批准、拒絕或其它處理方式），決定後續執行路徑。
4. **稽核與編輯模式**：將模型生成的內容交給人類檢查，並允許人類直接修改後繼續處理。
5. **工具執行審批模式**：在呼叫工具或執行具有副作用的操作之前，由人類確認是否允許執行。
6. **單節點序列中斷模式**：在同一個節點內多次觸發中斷，上一個中斷恢復後才能觸發下一個。
7. **人類輸入驗證模式**：對人類輸入進行校驗；當輸入不符合要求時，再次中斷並要求重新輸入。

需要注意，這些模式並不是完全互斥的。例如，工具執行審批本質上也是審批模式的一種，只是它專門應用於工具呼叫場景。

#### 8.1.4.1. 基礎**`HITL`**模式

##### 8.1.4.1.1. 什麼是`HITL`

**`HITL(Human In The Loop)`** 即**人在環**，是一種經典的人機協同設計模式，它允許計算圖在執行過程中暫停，等待人工審批、修正意見或補充資訊，然後從暫停位置恢復執行。

##### 8.1.4.1.2. 基礎`HITL`模式的實現

呼叫 **`interrupt()`** 可以暫停狀態圖的執行，並等待外部輸入後恢復執行。因此它是實現 **`HITL`** 的核心機制。

不過，僅僅呼叫 **`interrupt()`** 並不一定構成 **`HITL`**。只有當中斷後的決策、輸入或修改確實由人類完成時，才能稱為 **`HITL`**；如果恢復資料完全由程式自動提供，本質上仍然是普通的中斷與恢復機制。

**示例如下**

```python
from typing import TypedDict

from langgraph.graph import StateGraph,START,END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver


#1. 宣告狀態
class OverAllState(TypedDict):
    username:str

#2. 宣告節點
def node_a(state:OverAllState)->OverAllState:
    username = interrupt("請輸入您的姓名")
    return {
        "username":username
    }

#3. 構建圖
builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a",node_a)
builder.add_edge(START,"node_a")
builder.add_edge("node_a",END)

#4. 想要使用中斷 => 必須配置檢查點
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

config = {"configurable":{"thread_id":"123"}}
interrupt_res = graph.invoke({},config=config)
print(interrupt_res)

prompt = interrupt_res['__interrupt__'][0].value
print(prompt)
username = input(prompt)
# 5. 恢復圖的中斷執行
resume_res = graph.invoke(Command(resume=username),config=config)
print(resume_res)
```

**執行結果如下**

![image-20260616144341319](images/image-20260616144341319.png)

```json
============================== -> interrupt_res <- ==============================

{'__interrupt__': [Interrupt(value='請輸入您的姓名', id='3543beca616d469fe1ccd35250ef5acf')]}

============================== -> resumed_res <- ==============================

{'username': '小黃'}
```

#### 8.1.4.2. 多個並行中斷

**示例如下**

```python
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

class OverAllState(TypedDict):
    username: str
    age: int

def node_a(state: OverAllState) -> OverAllState:
    username = interrupt("請輸入您的姓名")
    return {
        "username": username
    }

def node_b(state: OverAllState) -> OverAllState:
    age = interrupt("請輸入您的年齡")
    return {
        "age": age
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}
interrupted_res = graph.invoke({}, config=config)
print('=' * 30, '-> interrupt_res <-', '=' * 30)
print(interrupted_res)

# 構建 中斷ID -> 恢復指令 的對映
resume_map = {}
for i in interrupted_res['__interrupt__']:
    user_input = input(f"{i.value}: ")
    if "年齡" in i.value:
        resume_map[i.id] = int(user_input)
    else:
        resume_map[i.id] = user_input

resumed_res = graph.invoke(Command(resume=resume_map), config=config)
print('=' * 30, '-> resumed_res <-', '=' * 30)
print(resumed_res)
```

**執行結果如下**

![image-20260616144631814](images/image-20260616144631814.png)

```json
============================== -> interrupt_res <- ==============================

{'__interrupt__': [Interrupt(value='請輸入您的年齡', id='2770f00729006c756d481fffa712bb27'), Interrupt(value='請輸入您的姓名', id='db7e81e1d4f5cab611f07e0469e99854')]}

============================== -> resumed_res <- ==============================

{'username': '小黃', 'age': 19}
```

#### 8.1.4.3. 審批模式

**示例如下**

```python
from time import sleep
from typing import TypedDict, Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph,START,END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from langchain_deepseek import ChatDeepSeek

from dotenv import load_dotenv
load_dotenv(override=True)

model =ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking":{
            "type":"disabled"
        }
    }
)

#1. 宣告狀態
class OverAllState(TypedDict):
    topic:str
    poem:str
    is_approved:bool

#2. 宣告節點
def approve_node(state:OverAllState) -> Command[Literal["llm_node","default_node"]]:
    is_approved = interrupt("是否同意呼叫模型?")
    goto = "llm_node" if is_approved else "default_node"
    return Command(
        goto=goto,
        update={"is_approved":is_approved}
    )

def llm_node(state:OverAllState) -> OverAllState:
    topic = state["topic"]
    res = model.invoke([HumanMessage(content=f"幫我寫一首關於{topic}主題的七言絕句,只寫詩句,不需要賞析")]).content

    return {
        "poem":res
    }

def default_node(state:OverAllState) -> OverAllState:
    return {
        "poem":"請求被拒絕"
    }

#3. 構建圖
builder = StateGraph(state_schema=OverAllState)

builder.add_node("approve_node",approve_node)
builder.add_node("llm_node",llm_node)
builder.add_node("default_node",default_node)
builder.add_edge(START,"approve_node")
builder.add_edge("llm_node",END)
builder.add_edge("default_node",END)

#4. 新增檢查點後端
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

#5. 首次執行 -> 觸發中斷
config = {"configurable":{"thread_id":"234"}}
interrupt_res = graph.invoke({"topic":"菊花"},config=config)
print(interrupt_res)
#6. 人工稽核
user_approved = input("是否同意呼叫模型?(y/n)").strip().lower() == 'y'
# 重新呼叫圖
approved_res = graph.invoke(Command(resume=user_approved),config=config)
print(approved_res)

#7. 稽核不透過
config1 = {"configurable":{"thread_id":"456"}}
interrupt_res = graph.invoke({"topic":"牡丹花"},config=config1)
print(interrupt_res)

user_approved = input("是否同意呼叫模型?(y/n)").strip().lower() == 'y'
# 重新呼叫圖
approved_res = graph.invoke(Command(resume=user_approved),config=config1)
print(approved_res)
```

**執行結果如下**

![image-20260616144742361](images/image-20260616144742361.png)

```json
{'topic': '菊花', '__interrupt__': [Interrupt(value='是否同意呼叫模型?', id='91edf41ecf736a242c18fd61d40ad5b4')]}

{'topic': '菊花', 'poem': '《詠菊》\n西風獵獵卷霜華，獨抱秋心隱士家。\n冷豔不爭桃李色，寒香偏入野人茶。', 'is_approved': True}

{'topic': '牡丹花', '__interrupt__': [Interrupt(value='是否同意呼叫模型?', id='47958afc1277b7ce6bf850a5f27f2e46')]}
{'topic': '牡丹花', 'poem': '請求被拒絕', 'is_approved': False}
```

#### 8.1.4.4. 稽核與編輯模式

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
load_dotenv(override=True)

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)

class OverAllState(TypedDict):
    topic: str
    poem: str
    reviewed_poem: str

def llm_node(state: OverAllState) -> OverAllState:
    topic = state['topic']

    res = model.invoke([HumanMessage(content=f"幫我寫一首關於 {topic} 的七言絕句，只給出詩句，不要賞析")]).content
    return {
        "poem": res
    }

def review_node(state: OverAllState) -> OverAllState:
    reviewed_poem = interrupt({
        "instruction": "請稽核並修改大模型生成的七言絕句",
        "poem": state['poem']
    })
    return {
        "reviewed_poem": reviewed_poem
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("llm_node", llm_node)
builder.add_node("review_node", review_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", "review_node")
builder.add_edge("review_node", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "review_test"}}
interrupted_res = graph.invoke({"topic": "布偶貓"}, config=config)
print('=' * 30, '-> interrupt_res <-', '=' * 30)
print(interrupted_res)

print("原始詩句：")
print(interrupted_res['__interrupt__'][0].value['poem'])
user_review = input("請稽核並修改詩句（直接回車保留原詩）: ")
if not user_review.strip():
    user_review = interrupted_res['__interrupt__'][0].value['poem']
reviewed_res = graph.invoke(Command(resume=user_review), config=config)
print('=' * 30, '-> reviewed_res <-', '=' * 30)
print(reviewed_res)
```

**執行結果如下**

![image-20260616144804813](images/image-20260616144804813.png)

```json
============================== -> interrupt_res <- ==============================

{'topic': '布偶貓', 'poem': '《布偶貓》\n冰眸玉骨雪團身，藍影銜春臥月輪。\n偶啟朱唇呼入夢，雲鬟一枕醉紅塵。', '__interrupt__': [Interrupt(value={'instruction': '請稽核並修改大模型生成的七言絕句', 'poem': '《布偶貓》\n冰眸玉骨雪團身，藍影銜春臥月輪。\n偶啟朱唇呼入夢，雲鬟一枕醉紅塵。'}, id='de13581234c57fb8b5d9620295b8239e')]}

============================== -> reviewed_res <- ==============================

{'topic': '布偶貓', 'poem': '《布偶貓》\n冰眸玉骨雪團身，藍影銜春臥月輪。\n偶啟朱唇呼入夢，雲鬟一枕醉紅塵。', 'reviewed_poem': '已稽核：《布偶貓》\n冰眸玉骨雪團身，藍影銜春臥月輪。\n偶啟朱唇呼入夢，雲鬟一枕醉紅塵。'}
```

#### 8.1.4.5. 工具執行審批模式

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from loguru import logger
from dotenv import load_dotenv
load_dotenv(override=True)

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    查詢指定城市的當日天氣

    Args:
        city: 城市名稱
    """
    is_approved = interrupt({
        "action": "get_weather",
        "question": "是否同意查詢天氣？"
    })

    logger.info("is_approved: {}", is_approved)
    if is_approved:
        return f"{city} 今天天氣不錯"
    else:
        return "使用者拒絕查詢天氣"

tools_by_name = {"get_weather": get_weather}

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)
model_with_tools = model.bind_tools([get_weather])

def llm_node(state: MessagesState) -> MessagesState:
    messages = state['messages']
    response = model_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def tool_node(state: MessagesState) -> MessagesState:
    last_msg = state['messages'][-1]

    tool_msgs = []
    for tool_call in last_msg.tool_calls:
        tool = tools_by_name[tool_call["name"]]
        logger.info("工具 {} 被呼叫, 對應的 tool_call: {}", tool_call["name"], tool_call)
        tool_res = tool.invoke(tool_call["args"])
        tool_msg = ToolMessage(
            name = tool_call["name"],
            content = tool_res,
            tool_call_id = tool_call["id"]
        )
        tool_msgs.append(tool_msg)

    return {
        "messages": tool_msgs
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    if state['messages'][-1].tool_calls:
        return "tool_node"
    return END

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", tool_node)
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "tool_test"}}
interrupted_res = graph.invoke({"messages": [HumanMessage("今天北京天氣如何？")]}, config=config)
print('=' * 30, '-> interrupt_res <-', '=' * 30)
for msg in interrupted_res['messages']:
    msg.pretty_print()
print('=' * 30, '-> interrupt_info <-', '=' * 30)
print(interrupted_res['__interrupt__'])

user_approved = input("是否同意查詢天氣？(y/n): ").strip().lower() == 'y'
approved_res = graph.invoke(Command(resume=user_approved), config=config)
print('=' * 30, '-> approved_res <-', '=' * 30)
for msg in approved_res['messages']:
    msg.pretty_print()
```

**執行結果如下**

![image-20260616145202853](images/image-20260616145202853.png)

```json
2026-06-16 14:51:50.662 | INFO     | __main__:tool_node:59 - 工具 get_weather 被呼叫, 對應的 tool_call: {'name': 'get_weather', 'args': {'city': '北京'}, 'id': 'call_00_EGxsgveRV6mFkXsTtN4H9369', 'type': 'tool_call'}
============================== -> interrupt_res <- ==============================
================================ Human Message =================================

今天北京天氣如何？
================================== Ai Message ==================================

好的，我來查詢一下今天北京的天氣情況。
Tool Calls:
  get_weather (call_00_EGxsgveRV6mFkXsTtN4H9369)
 Call ID: call_00_EGxsgveRV6mFkXsTtN4H9369
  Args:
    city: 北京
============================== -> interrupt_info <- ==============================
[Interrupt(value={'action': 'get_weather', 'question': '是否同意查詢天氣？'}, id='907128d6bef87a8473833ec0c90589ea')]
2026-06-16 14:51:50.675 | INFO     | __main__:tool_node:59 - 工具 get_weather 被呼叫, 對應的 tool_call: {'name': 'get_weather', 'args': {'city': '北京'}, 'id': 'call_00_EGxsgveRV6mFkXsTtN4H9369', 'type': 'tool_call'}
2026-06-16 14:51:50.677 | INFO     | __main__:get_weather:27 - is_approved: True
============================== -> approved_res <- ==============================
================================ Human Message =================================

今天北京天氣如何？
================================== Ai Message ==================================

好的，我來查詢一下今天北京的天氣情況。
Tool Calls:
  get_weather (call_00_EGxsgveRV6mFkXsTtN4H9369)
 Call ID: call_00_EGxsgveRV6mFkXsTtN4H9369
  Args:
    city: 北京
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================== Ai Message ==================================

今天北京的天氣**不錯**哦！☀️ 是個適合出行的好天氣。如果需要更詳細的天氣資訊（如溫度、風力等），可以隨時告訴我，我幫你進一步查詢！
```

#### 8.1.4.6. 單節點序列中斷模式

**示例如下**

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

class OverAllState(TypedDict):
    username: str # 姓名
    age: int # 年齡
    gender: Literal["male", "female"] # 性別

def get_info_node(state: OverAllState) -> OverAllState:
    username = interrupt("請輸入您的使用者名稱：")
    age = interrupt("請輸入您的年齡：")
    gender = interrupt("請輸入您的性別：(male/female)")

    return {
        "username": username,
        "age": age,
        "gender": gender
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("get_info_node", get_info_node)
builder.add_edge(START, "get_info_node")
builder.add_edge("get_info_node", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "seq_interrupt_test"}}
username_interrupted_res = graph.invoke({}, config=config)
print('=' * 30, '-> username_interrupted_res <-', '=' * 30)
print(username_interrupted_res)

user_name = input("請輸入您的使用者名稱：")
age_interrupted_res = graph.invoke(Command(resume=user_name), config=config)
print('=' * 30, '-> age_interrupted_res <-', '=' * 30)
print(age_interrupted_res)

user_age = input("請輸入您的年齡：")
gender_interrupted_res = graph.invoke(Command(resume=int(user_age)), config=config)
print('=' * 30, '-> gender_interrupted_res <-', '=' * 30)
print(gender_interrupted_res)

user_gender = input("請輸入您的性別：(male/female): ")
resumed_res = graph.invoke(Command(resume=user_gender), config=config)
print('=' * 30, '-> resumed_res <-', '=' * 30)
print(resumed_res)
```

**執行結果如下**

```json
============================== -> username_interrupted_res <- ==============================
{'__interrupt__': [Interrupt(value='請輸入您的使用者名稱：', id='0359f8a0b1ca357d2d092d5c55d80ec1')]}
============================== -> age_interrupted_res <- ==============================
{'__interrupt__': [Interrupt(value='請輸入您的年齡：', id='0359f8a0b1ca357d2d092d5c55d80ec1')]}
============================== -> gender_interrupted_res <- ==============================
{'__interrupt__': [Interrupt(value='請輸入您的性別：(male/female)', id='0359f8a0b1ca357d2d092d5c55d80ec1')]}
============================== -> resumed_res <- ==============================
{'username': '小黃', 'age': 15, 'gender': 'male'}
```

中斷恢復時，整個被中斷的節點函式都會重新執行。

單個節點中序列地多次呼叫 **`interrupt()`** 函式時，檢查點儲存器會記錄歷史的 **`resume`** 資訊，**`LangGraph`** 執行時會讀取這些資訊，並在 **`interrupt()`** 函式中維護索引，按照節點內呼叫 **`interrupt()`** 函式的順序，逐個取出歷史 **`resume`** 的值，並將它們作為 **`interrupt()`** 函式的返回值。

所以，已經被恢復的 **`interrupt()`** 不會被重複觸發。並且，由此可以推斷，我們要保證歷史 **`resume`** 可以被正確應用，就應保證中斷恢復前後的多次 **`interrupt()`** 相對順序保持不變。

當歷史 **`resume`** 耗盡後，本次恢復執行時傳入的 **`resume`** 會作為本次中斷的返回值，然後節點函式繼續執行。

所有中斷都觸發並恢復後，計算圖正常結束。

### 8.1.5. 使用規範

#### 8.1.5.1. 不要用`try/catch`包裹`interrupt()`呼叫

中斷的觸發是透過丟擲 **`GraphInterrupt`** 異常實現的，如果用 **`try/catch`** 包裹，則底層執行時無法感知斷點，不會中斷計算圖。

**正確用法**

```python
def node_a(state: State):
    # ✅ 正確用法：先打斷點，再處理異常
    interrupt("What's your name?")
    try:
        fetch_data()  # 這一步可能失敗
    except Exception as e:
        print(e)
    return state
```

**錯誤用法**

```python
def node_a(state: State):
    # ❌ 錯誤用法，用 try/catch 包裹 interrupt()，這將會導致 GraphInterrupt 被捕獲而無法觸發中斷
    try:
        interrupt("What's your name?")
        fetch_data()  # 這一步可能失敗
    except Exception as e:
        print(e)
    return state
```

#### 8.1.5.2. 不要更改單個節點內`interrupt`的呼叫順序

上文提到：

1. 恢復執行時整個節點函式都會重新執行，而非精確地從斷點繼續
2. 同一節點中存在多個斷點時：歷史恢復記錄被記錄在檢查點中，並在恢復執行時按順序載入

一旦中斷恢復前後的斷點順序、數量不完全一致，將會導致語義混亂，程式執行結果無法滿足預期。

這條規範就是為了避免這樣的情況。

**正確用法**

```python
def node_a(state: State):
    # ✅ 正確用法，斷點順序固定
    name = interrupt("What's your name?")
    age = interrupt("What's your age?")
    city = interrupt("What's your city?")

    return {
        "name": name,
        "age": age,
        "city": city
    }
```

**錯誤用法**

**1. 可能跳過其中部分斷點**

```python
def node_a(state: State):
    # ❌ 錯誤用法，以狀態為條件，可能跳過部分斷點
    name = interrupt("What's your name?")

    # 第一次執行到此處時，可能不會觸發分支內的斷點
    # 恢復時，resume 本應作為 city，但如果分支內斷點觸發，將被錯誤地作為 age，導致語義混亂
    if state.get("needs_age"):
        age = interrupt("What's your age?")

    city = interrupt("What's your city?")

    return {"name": name, "city": city}
```

斷點以狀態為條件，如果中斷恢復前後狀態發生了變化，斷點的順序和數量可能發生變化，導致語義混亂。

**2. 基於不確定的資料迴圈，並在其中設定斷點**

```python
def node_a(state: State):
    # ❌ 錯誤用法：基於不確定的資料迴圈
    # 每次呼叫時的斷點數量可能不同
    results = []
    for item in state.get("dynamic_list", []):  # List might change between runs
        result = interrupt(f"Approve {item}?")
        results.append(result)

    return {"results": results}
```

基於狀態中可變的值迴圈，並在迴圈中設定斷點，如果中斷恢復前後狀態發生變化，斷點數量可能變化，導致語義混亂。

#### 8.1.5.3. 不要在`interrupt()`中傳遞複雜型別

**`LangGraph`** 執行時會將 **`interrupt()`** 函式接收到的引數經過 **`JSON` 序列化** 之後傳遞給呼叫者。

如果傳遞不支援 **`JSON` 序列化** 的複雜型別，如函式，將會丟擲異常，如下所示

```json
TypeError: Type is not msgpack serializable: Interrupt
```

**正確用法**

**1. 簡單型別**

```python
def node_a(state: State):
    # ✅ 正確用法：傳遞可以序列化的簡單型別資料
    name = interrupt("What's your name?")
    count = interrupt(42)
    approved = interrupt(True)

    return {"name": name, "count": count, "approved": approved}
```

**2. 結構化資料**

```python
def node_a(state: State):
    # ✅ 正確用法：傳遞僅包含基本資料型別的可序列化字典
    response = interrupt({
        "question": "Enter user details",
        "fields": ["name", "email", "age"],
        "current_values": state.get("user", {})
    })

    return {"user": response}
```

**錯誤用法**

**1. 函式**

```python
def validate_input(value):
    return len(value) > 0

def node_a(state: State):
    # ❌ 錯誤用法：傳遞函式
    # 函式不支援 JSON 序列化
    response = interrupt({
        "question": "What's your name?",
        "validator": validate_input  # 此處會導致失敗
    })
    return {"name": response}
```

**2. 類的例項**

```python
class DataProcessor:
    def __init__(self, config):
        self.config = config

def node_a(state: State):
    processor = DataProcessor({"mode": "strict"})

    # ❌ 錯誤用法：傳遞類的例項
    # 此處的自定義例項不支援 JSON 序列化
    response = interrupt({
        "question": "Enter data to process",
        "processor": processor  # 這將會導致失敗
    })
    return {"result": response}
```

#### 8.1.5.4. 斷點之前的副作用操作必須是冪等的

- **副作用操作**：修改了外部環境的操作，如
  - 寫資料庫
  - 寫檔案
  - 傳送郵件或訊息
- **冪等性**：多次執行的結果等價於一次執行。

我們知道，中斷恢復時，斷點所在的函式會被重複執行，所以，如果斷點之前存在不滿足冪等性的副作用操作，將會導致多次呼叫結果不一致。

如：寫資料操作不滿足冪等性，可能導致寫入多條重複記錄。

**正確用法**

**1. 在斷點之前使用滿足冪等性的操作**

```python
def node_a(state: State):
    # ✅ 正確用法：使用冪等的 upsert 操作
    # 多次執行結果一致
    db.upsert_user(
        user_id=state["user_id"],
        status="pending_approval"
    )

    approved = interrupt("Approve this change?")

    return {"approved": approved}
```

**`upsert`** 的語義是：**寫入或更新**，如果有相同記錄則覆蓋更新，否則新增。滿足冪等性。

**2. 將副作用操作放在斷點之後**

```python
def node_a(state: State):
    # ✅ 正確用法：將副作用操作放在斷點之後
    # 確保副作用操作只執行一次
    approved = interrupt("Approve this change?")

    if approved:
        db.create_audit_log(
            user_id=state["user_id"],
            action="approved"
        )

    return {"approved": approved}
```

上述程式碼將副作用操作置於斷點之後，之後中斷觸發並恢復執行之後，副作用操作才會被執行，後者只會被執行一次。

**3. 將副作用操作和斷點置於不同的節點**

```python
def approval_node(state: State):
    # ✅ 正確用法：當前節點只做中斷
    approved = interrupt("Approve this change?")

    return {"approved": approved}

def notification_node(state: State):
    # ✅ 正確用法：副作用操作發生在獨立的節點中
    # 當前節點獨立於中斷，所以副作用操作，不會因為中斷恢復而重複執行
    if (state.approved):
        send_notification(
            user_id=state["user_id"],
            status="approved"
        )

    return state
```

這種方式更徹底，將中斷和副作用操作完全隔離。

**錯誤用法**

**1. 在斷點之前向資料庫中新增資料**

```python
def node_a(state: State):
    # ❌ 錯誤用法：在斷點之前向資料庫中新增資料
    # 中斷恢復會導致資料重複
    audit_id = db.create_audit_log({
        "user_id": state["user_id"],
        "action": "pending_approval",
        "timestamp": datetime.now()
    })

    approved = interrupt("Approve this change?")

    return {"approved": approved, "audit_id": audit_id}
```

**2. 將資料追加到已存在的列表**

```python
def node_a(state: State):
    # ❌ 錯誤用法：在斷點之前向列表追加資料
    # 這將會在中斷恢復時導致列表資料重複
    db.append_to_history(state["user_id"], "approval_requested")

    approved = interrupt("Approve this change?")

    return {"approved": approved}
```

### 8.1.6. 中斷觸發和恢復前後的檢查點

#### 8.1.6.1. 基礎`HITL`模式

##### 8.1.6.1.1. 示例程式碼

```python
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

class OverAllState(TypedDict):
    username: str
    age: int

def node_a(state: OverAllState) -> OverAllState:
    username = interrupt("請輸入您的姓名")
    age = interrupt("請輸入您的年齡")
    return {
        "username": username,
        "age": age
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "123"}}
username_interrupted_res = graph.invoke({}, config=config)
print('=' * 30, '-> username_interrupted_res <-', '=' * 30)
print(username_interrupted_res)
username_interrupted_his = list(graph.get_state_history(config=config))
print('=' * 30, '-> username_interrupted_his <-', '=' * 30)
print(username_interrupted_his)

age_interrupted_res = graph.invoke(Command(resume="小黃"), config=config)
print('=' * 30, '-> age_interrupted_res <-', '=' * 30)
print(age_interrupted_res)
age_interrupted_his = list(graph.get_state_history(config=config))
print('=' * 30, '-> age_interrupted_his <-', '=' * 30)
print(age_interrupted_his)

resumed_res = graph.invoke(Command(resume=123), config=config)
print('=' * 30, '-> resumed_res <-', '=' * 30)
print(resumed_res)
resumed_his = list(graph.get_state_history(config=config))
print('=' * 30, '-> resumed_his <-', '=' * 30)
print(resumed_his)
```

##### 8.1.6.1.2. 執行結果分析

###### 8.1.6.1.2.1. 第一次中斷

**呼叫結果**

```json
============================== -> username_interrupted_res <- ==============================
{'__interrupt__': [Interrupt(value='請輸入您的姓名', id='488d1fa95a4053d41ab09786f5260ae9')]}
```

**歷史檢查點**

```json
============================== -> username_interrupted_his <- ==============================
[
    StateSnapshot(
        values={},
        next=('node_a',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4aa0-631a-8000-12a45e5b02a0'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.195818+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4a9d-68e8-bfff-3573d795ed80'
            }
        },
        tasks=(
            PregelTask(
                id='a7e05e86-30c1-a590-a7bf-e3542eb53d4b',
                name='node_a',
                path=('__pregel_pull', 'node_a'),
                error=None,
                interrupts=(
                    Interrupt(
                        value='請輸入您的姓名',
                        id='488d1fa95a4053d41ab09786f5260ae9'
                    ),
                ),
                state=None,
                result=None
            ),
        ),
        interrupts=(
            Interrupt(
                value='請輸入您的姓名',
                id='488d1fa95a4053d41ab09786f5260ae9'
            ),
        )
    ),

    StateSnapshot(
        values={},
        next=('__start__',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4a9d-68e8-bfff-3573d795ed80'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.194743+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='173d6621-cd7b-3edd-a3d5-8d1c3bb8dc53',
                name='__start__',
                path=('__pregel_pull', '__start__'),
                error=None,
                interrupts=(),
                state=None,
                result={}
            ),
        ),
        interrupts=()
    )
]
```

當前工作流只有一個節點，所以只有一個真正執行使用者自定義節點的超步，對應的超步編號為 **`1`**

中斷觸發時，檢查點儲存器中記錄的最新檢查點超步為 **`0`**，中斷資訊只能和這個超步繫結

中斷資訊存了兩份：

- **`StateSnapshot`** 的 **`tasks`** 屬性下記錄的 **`PregelTask`** 例項的 **`interrupts`** 欄位記錄了當前任務觸發的中斷資訊。

- **`StateSnapshot`** 的 **`interrupts`** 屬性記錄了當前超步發生的所有中斷

當存在多個並行中斷時

- 中斷資訊被記錄在各自所屬任務的 **`PregelTask`** 例項中
- 同時也會被彙總在 **`StateSnapshot`** 的 **`tasks`** 屬性中

###### 8.1.6.1.2.2. 第一次恢復

**呼叫結果**

```json
============================== -> age_interrupted_res <- ==============================
{'__interrupt__': [Interrupt(value='請輸入您的年齡', id='488d1fa95a4053d41ab09786f5260ae9')]}
```

**歷史檢查點**

```json
============================== -> age_interrupted_his <- ==============================

[
    StateSnapshot(
        values={},
        next=('node_a',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4aa0-631a-8000-12a45e5b02a0'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.195818+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4a9d-68e8-bfff-3573d795ed80'
            }
        },
        tasks=(
            PregelTask(
                id='a7e05e86-30c1-a590-a7bf-e3542eb53d4b',
                name='node_a',
                path=('__pregel_pull', 'node_a'),
                error=None,
                interrupts=(
                    Interrupt(
                        value='請輸入您的年齡',
                        id='488d1fa95a4053d41ab09786f5260ae9'
                    ),
                ),
                state=None,
                result={}
            ),
        ),
        interrupts=(
            Interrupt(
                value='請輸入您的年齡',
                id='488d1fa95a4053d41ab09786f5260ae9'
            ),
        )
    ),

    StateSnapshot(
        values={},
        next=('__start__',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4a9d-68e8-bfff-3573d795ed80'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.194743+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='173d6621-cd7b-3edd-a3d5-8d1c3bb8dc53',
                name='__start__',
                path=('__pregel_pull', '__start__'),
                error=None,
                interrupts=(),
                state=None,
                result={}
            ),
        ),
        interrupts=()
    )
]
```

**`checkpoint_id`、任務`id`、中斷`id`** 和歷史檢查點完全一致，只是 **`Interrupt`** 例項的 **`value`** 屬性變成了第二次中斷的值。

由此可見，恢復執行時檢查點的更新確實是覆蓋寫入，歷史中斷資訊不會被保留。

並且，中斷恢復時傳遞的 **`resume`** 在 **`graph.get_state_history()`** 時也不可見。

###### 8.1.6.1.2.3. 第二次恢復

**呼叫結果**

```json
============================== -> resumed_res <- ==============================
{'username': '小黃', 'age': 123}
```

**歷史檢查點**

```json
============================== -> resumed_his <- ==============================

[
    StateSnapshot(
        values={
            'username': '小黃',
            'age': 123
        },
        next=(),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4ab5-60bc-8001-df8746dc9400'
            }
        },
        metadata={
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.204348+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4aa0-631a-8000-12a45e5b02a0'
            }
        },
        tasks=(),
        interrupts=()
    ),

    StateSnapshot(
        values={},
        next=('node_a',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4aa0-631a-8000-12a45e5b02a0'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.195818+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4a9d-68e8-bfff-3573d795ed80'
            }
        },
        tasks=(
            PregelTask(
                id='a7e05e86-30c1-a590-a7bf-e3542eb53d4b',
                name='node_a',
                path=('__pregel_pull', 'node_a'),
                error=None,
                interrupts=(
                    Interrupt(
                        value='請輸入您的年齡',
                        id='488d1fa95a4053d41ab09786f5260ae9'
                    ),
                ),
                state=None,
                result={
                    'username': '小黃',
                    'age': 123
                }
            ),
        ),
        interrupts=(
            Interrupt(
                value='請輸入您的年齡',
                id='488d1fa95a4053d41ab09786f5260ae9'
            ),
        )
    ),

    StateSnapshot(
        values={},
        next=('__start__',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a255-4a9d-68e8-bfff-3573d795ed80'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-17T08:19:59.194743+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='173d6621-cd7b-3edd-a3d5-8d1c3bb8dc53',
                name='__start__',
                path=('__pregel_pull', '__start__'),
                error=None,
                interrupts=(),
                state=None,
                result={}
            ),
        ),
        interrupts=()
    )
]
```

兩個斷點全部恢復執行後，編號為 **`1`** 的超步終於完成，任務例項的 **`result`** 被更新，狀態被更新，最後一個超步的 **`values`** 是更新後的狀態值，計算圖執行完成。

#### 8.1.6.2. 多個並行中斷觸發時的檢查點

##### 8.1.6.2.1. 示例程式碼

```python
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

class OverAllState(TypedDict):
    username: str
    age: int

def node_a(state: OverAllState) -> OverAllState:
    username = interrupt("請輸入您的姓名")
    return {
        "username": username
    }

def node_b(state: OverAllState) -> OverAllState:
    age = interrupt("請輸入您的年齡")
    return {
        "age": age
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}
interrupted_res = graph.invoke({}, config=config)
print('=' * 30, '-> interrupt_res <-', '=' * 30)
print(interrupted_res)

list(graph.get_state_history(config=config))

# 6. 恢復執行
resume_map = {}
for i in interrupted_res['__interrupt__']:
    user_input = input(f"{i.value}:")
    if "年齡" in i.value:
        resume_map[i.id] = int(user_input)
    else:
        resume_map[i.id] = user_input

resumed_res = graph.invoke(Command(resume=resume_map),config=config)
print(resumed_res)

list(graph.get_state_history(config=config))
```

##### 8.1.6.2.2. 結果分析

![image-20260617175548170](images/image-20260617175548170.png)

**計算圖返回值**

```python
============================== -> interrupt_res <- ==============================

{
    '__interrupt__': [
        Interrupt(
            value='請輸入您的姓名',
            id='0cae1932a74087f02711c6f1677b4b17'
        ),
        Interrupt(
            value='請輸入您的年齡',
            id='cd216e1ad6907c2432636ff5f32cfcf3'
        )
    ]
}
```

同一個超步中並行觸發的中斷資訊被放在列表中返回。

**歷史檢查點列表**

```python
[
    StateSnapshot(
        values={},

        next=(
            'node_a',
            'node_b'
        ),

        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a329-8b50-69e0-8000-7bdce1ba7379'
            }
        },

        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },

        created_at='2026-06-17T09:54:56.810630+00:00',

        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a329-8b4e-6085-bfff-3100dea319cc'
            }
        },

        tasks=(
            PregelTask(
                id='689d8040-4b34-02a2-eb32-d901bbb3c67c',
                name='node_a',
                path=(
                    '__pregel_pull',
                    'node_a'
                ),
                error=None,
                interrupts=(
                    Interrupt(
                        value='請輸入您的姓名',
                        id='0cae1932a74087f02711c6f1677b4b17'
                    ),
                ),
                state=None,
                result=None
            ),

            PregelTask(
                id='034cbe3c-e0a6-025a-ce03-46436ce38fc3',
                name='node_b',
                path=(
                    '__pregel_pull',
                    'node_b'
                ),
                error=None,
                interrupts=(
                    Interrupt(
                        value='請輸入您的年齡',
                        id='cd216e1ad6907c2432636ff5f32cfcf3'
                    ),
                ),
                state=None,
                result=None
            )
        ),

        interrupts=(
            Interrupt(
                value='請輸入您的姓名',
                id='0cae1932a74087f02711c6f1677b4b17'
            ),
            Interrupt(
                value='請輸入您的年齡',
                id='cd216e1ad6907c2432636ff5f32cfcf3'
            )
        )
    ),


    StateSnapshot(
        values={},

        next=(
            '__start__',
        ),

        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a329-8b4e-6085-bfff-3100dea319cc'
            }
        },

        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },

        created_at='2026-06-17T09:54:56.809574+00:00',

        parent_config=None,

        tasks=(
            PregelTask(
                id='3df213dc-5fa0-a8aa-b1dc-428da9010be6',
                name='__start__',
                path=(
                    '__pregel_pull',
                    '__start__'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={}
            ),
        ),

        interrupts=()
    )
]
```

如前所述，編號為 **`1`** 的超步執行時中斷觸發，此時檢查點後端中儲存的最新的超步編號為 **`0`**，因此中斷資訊記錄在超步 **`0`** 的 **`StateSnapshot`** 例項中。

- 快照例項的 **`interrupts`** 屬性記錄了並行觸發的兩個中斷的資訊。

- 並且，各自的中斷資訊被記錄在對應的任務例項中。

#### 8.1.6.3. 同一超步部分任務觸發中斷時的檢查點

##### 8.1.6.3.1. 示例程式碼

```python
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

class OverAllState(TypedDict):
    username: str
    age: int

def node_a(state: OverAllState) -> OverAllState:
    username = interrupt("請輸入您的姓名")
    return {
        "username": username
    }

def node_b(state: OverAllState) -> OverAllState:
    age = 12
    return {
        "age": age
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}
interrupted_res = graph.invoke({}, config=config)
print('=' * 30, '-> interrupt_res <-', '=' * 30)
print(interrupted_res)

list(graph.get_state_history(config=config))
```

##### 8.1.6.3.2. 結果分析

![image-20260617180203915](images/image-20260617180203915.png)

**計算圖返回值**

```python
============================== -> interrupt_res <- ==============================

{
    'age': 12,
    '__interrupt__': [
        Interrupt(
            value='請輸入您的姓名',
            id='bbff88193340fd0ed196be702608e385'
        )
    ]
}
```

**歷史檢查點列表**

```python
============================== -> state_history <- ==============================

[
    StateSnapshot(
        values={},
        next=(
            'node_a',
            'node_b'
        ),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a32c-b47b-6ca9-8000-79ee3c65e7ce'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-17T09:56:21.658113+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a32c-b479-6766-bfff-901ed37f684d'
            }
        },
        tasks=(
            PregelTask(
                id='e16690fc-c0f8-e9fc-e30d-706a64f24209',
                name='node_a',
                path=(
                    '__pregel_pull',
                    'node_a'
                ),
                error=None,
                interrupts=(
                    Interrupt(
                        value='請輸入您的姓名',
                        id='bbff88193340fd0ed196be702608e385'
                    ),
                ),
                state=None,
                result=None
            ),
            PregelTask(
                id='b628264b-d4ca-c09f-5197-6eb1c953b947',
                name='node_b',
                path=(
                    '__pregel_pull',
                    'node_b'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'age': 12
                }
            )
        ),
        interrupts=(
            Interrupt(
                value='請輸入您的姓名',
                id='bbff88193340fd0ed196be702608e385'
            ),
        )
    ),

    StateSnapshot(
        values={},
        next=(
            '__start__',
        ),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16a32c-b479-6766-bfff-901ed37f684d'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-17T09:56:21.657164+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='5dc4ad26-1baa-7c18-2580-153a19d4c175',
                name='__start__',
                path=(
                    '__pregel_pull',
                    '__start__'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={}
            ),
        ),
        interrupts=()
    )
]
```

由上可知，同一個超步中：

- 發生中斷的任務，其中斷資訊被記錄在任務例項和快照的 **`interrupts`** 欄位中

- 未觸發中斷的任務正常結束，其結果被記錄在任務例項的 **`result`** 欄位中

底層負責執行節點邏輯的是超步的第二階段，如果存在多個並行任務，則會將任務提交到執行緒池，在獨立的執行緒中執行，負責執行第二階段的 **`PregelRunner`** 例項會收集提交後的 **`future`** 物件，並等待所有任務完成。

當中斷觸發時，對應的執行緒會丟擲 **`GraphInterrupt`**，對應的 **`future`** 物件會收集異常。

**`PregelRunner`** 例項在 **`future`** 對應的任務完成後，收集中斷資訊或任務執行結果，寫入檢查點儲存器。

所以一個超步中某個任務觸發中斷，不會導致其它並行任務的終止，正常執行的任務結果、中斷任務的中斷資訊都被記錄在檢查點後端。

## 8.2. 靜態斷點

**`LangGraph`** 提供了用於除錯的 **靜態斷點**。

它是在狀態圖編譯或呼叫時設定的，不會在執行時動態觸發，不屬於業務邏輯，所以稱為 **靜態** 斷點。

動態斷點提供了接收人類反饋的介面，而靜態斷點只是暫停計算圖的執行，不能向呼叫者傳遞資訊，也不能接收呼叫者的反饋。

### 8.2.1. 用法說明

1. 靜態斷點也需要基於檢查點恢復，所以必須配置檢查點，啟用可恢復執行機制。

2. 計算圖會在 **`interrupt_before`** 指定的節點執行之前產生中斷，暫停計算

3. 計算圖會在 **`interrupt_after`** 指定的節點執行之後產生中斷，暫停計算

4. 計算圖執行到斷點位置會中斷，和動態斷點不同的是，它會在超步邊界而非內部中斷。

   斷點前的超步：三個階段全部完成；斷點後的超步：三個階段都沒有開始。

5. 靜態斷點不會返回任何中斷資訊，只會將當前最新的狀態返回。

   因此，我們可以用靜態斷點檢視每個超步邊界的中間狀態。

6. 傳入相同的配置並將 **`None`** 作為輸入，再次呼叫計算圖，會從斷點位置繼續執行。

7. 支援在兩個階段設定靜態斷點

   - 狀態圖編譯時

     ```python
     graph = builder.compile(
         checkpointer=checkpointer,
         interrupt_before=["node_a", "node_b"],
         interrupt_after=["node_a", "node_b"]
     )
     ```

   - 計算圖呼叫時

     ```python
     first_res = graph.invoke(
         {},
         config=config,
         interrupt_before=["node_a", "node_b"],
         interrupt_after=["node_a", "node_b"]
     )
     ```

   斷點都是在執行時生效，計算圖呼叫時設定的斷點優先順序更高。

   如果呼叫時傳入的斷點列表不為空，則會覆蓋編譯時配置。

### 8.2.2. 底層原理

1. 編譯時設定的靜態斷點儲存在編譯圖的 **`interrupt_before_nodes`** 和 **`interrupt_after_nodes`** 中。

   執行時採用呼叫引數優先、編譯配置兜底的規則。

   呼叫時傳入非空節點列表會完全覆蓋編譯配置，而 **`None`** 或空列表會回退到編譯配置。

2. **`interrupt_before`** 在超步的第一階段：當前超步的任務列表計算完成後、節點任務開始執行前進行檢查。

   - 如果檢查點中的狀態和上一次靜態斷點或圖的初始狀態相比，產生了變化
   - 並且當前超步的任務列表和 **`interrupt_before`** 列表存在交集

   則丟擲 **`GraphInterrupt`**。

3. **`interrupt_after`** 在超步的第三階段：當前超步的任務全部執行完成、寫入應用到通道並建立檢查點之後進行檢查。

   - 如果檢查點中的狀態和上一次靜態斷點或圖的初始狀態相比，產生了變化
   - 並且當前超步的任務列表和 **`interrupt_after`** 列表存在交集

   則丟擲 **`GraphInterrupt`**。

4. 如果存在這樣的拓撲圖

   ```python
   node_a -> node_b
   ```

   那麼在 **`node_a` 之後** 和 **`node_b` 之前** 設定斷點只會中斷一次。

   因為二者對應同一個超步邊界，如果同時配置：

   - **`node_a`** 的 **`after`** 先觸發；

   - 恢復執行時檢查點中記錄的上次斷點可見狀態會被更新，和最新狀態保持一致

   - 而產生中斷之前已經儲存了檢查點，恢復執行時會從 **`node_b`** 的超步開始
   - **`node_b`** 的超步第一階段，檢查點和上次靜態斷點相比，沒有變化，所以不會中斷
   - 因此，**`node_a` 之後** 和 **`node_b` 之前** 設定斷點只會中斷一次

### 8.2.3. 示例

#### 8.2.3.1. 編譯時設定斷點

##### 8.2.3.1.1. 順序結構設定斷點

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from loguru import logger

class OverAllState(TypedDict):
    final_res: str

def node_a(state: OverAllState) -> OverAllState:
    logger.info("node_a 被執行")
    return {
        "final_res": "node_a 執行的中間結果"
    }

def node_b(state: OverAllState) -> OverAllState:
    logger.info("node_b 被執行")
    return {
        "final_res": "node_b 執行的中間結果"
    }

def node_c(state: OverAllState) -> OverAllState:
    logger.info("node_c 被執行")
    return {
        "final_res": "node_c 執行的中間結果"
    }


builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", "node_c")
builder.add_edge("node_c", END)

checkpointer = InMemorySaver()
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}

logger.info("{}-> 第一次執行 <-{}", "=" * 10, "=" * 10)
first_res = graph.invoke({}, config=config)
logger.info("第一次執行結果：{}", first_res)

logger.info("{}-> 第二次執行 <-{}", "=" * 10, "=" * 10)
second_res = graph.invoke(None, config=config)
logger.info("第二次執行結果：{}", second_res)

logger.info("{}-> 第三次執行 <-{}", "=" * 10, "=" * 10)
third_res = graph.invoke(None, config=config)
logger.info("第三次執行結果：{}", third_res)

logger.info("{}-> 第四次執行 <-{}", "=" * 10, "=" * 10)
final_res = graph.invoke(None, config=config)
logger.info("第四次執行結果：{}", final_res)

logger.info("{}-> 完畢 <-{}", "=" * 10, "=" * 10)
```

**執行結果如下**

![image-20260618112251743](images/image-20260618112251743.png)

編譯時設定的斷點在渲染拓撲結構時被感知，圖中對應結點新增了斷點標記：

```python
__interrupt = before,after
```

這表示該節點之前和之後都設定了斷點。

**日誌如下**

```json
2026-06-18 11:22:52.094 | INFO     | __main__:<module>:51 - ==========-> 第一次執行 <-==========
2026-06-18 11:22:52.100 | INFO     | __main__:<module>:53 - 第一次執行結果：None
2026-06-18 11:22:52.100 | INFO     | __main__:<module>:55 - ==========-> 第二次執行 <-==========
2026-06-18 11:22:52.102 | INFO     | __main__:node_a:11 - node_a 被執行
2026-06-18 11:22:52.104 | INFO     | __main__:<module>:57 - 第二次執行結果：{'final_res': 'node_a 執行的中間結果'}
2026-06-18 11:22:52.104 | INFO     | __main__:<module>:59 - ==========-> 第三次執行 <-==========
2026-06-18 11:22:52.105 | INFO     | __main__:node_b:17 - node_b 被執行
2026-06-18 11:22:52.107 | INFO     | __main__:<module>:61 - 第三次執行結果：{'final_res': 'node_b 執行的中間結果'}
2026-06-18 11:22:52.107 | INFO     | __main__:<module>:63 - ==========-> 第四次執行 <-==========
2026-06-18 11:22:52.108 | INFO     | __main__:node_c:23 - node_c 被執行
2026-06-18 11:22:52.110 | INFO     | __main__:<module>:65 - 第四次執行結果：{'final_res': 'node_c 執行的中間結果'}
2026-06-18 11:22:52.111 | INFO     | __main__:<module>:67 - ==========-> 完畢 <-==========
```

由日誌可知，**`node_a`** 和 **`node_b`** 之間只產生了一次中斷，和分析相符。

##### 8.2.3.1.2. 存在並行節點時設定斷點

為了確定斷點是 **以節點** 為邊界還是 **以超步** 為邊界設定的，我們在存在並行節點的計算圖中測試

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from loguru import logger

class OverAllState(TypedDict):
    final_res: str

def node_a(state: OverAllState) -> OverAllState:
    logger.info("node_a 被執行")
    return {
        "final_res": "node_a 執行的中間結果"
    }

def node_b(state: OverAllState) -> OverAllState:
    logger.info("node_b 被執行")
    return {
        "final_res": "node_b 執行的中間結果"
    }

def node_c(state: OverAllState) -> OverAllState:
    logger.info("node_c 被執行")
    return {
        "final_res": "node_c 執行的中間結果"
    }

def node_d(state: OverAllState) -> OverAllState:
    logger.info("node_d 被執行")
    return {}

def node_e(state: OverAllState) -> OverAllState:
    logger.info("node_e 被執行")
    return {}

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_node("node_d", node_d)
builder.add_node("node_e", node_e)

builder.add_edge(START, "node_a")
builder.add_edge(START, "node_d")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_d", "node_e")
builder.add_edge(["node_b", "node_e"], "node_c")
builder.add_edge("node_c", END)

checkpointer = InMemorySaver()
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}

logger.info("{}-> 第一次執行 <-{}", "=" * 10, "=" * 10)
first_res = graph.invoke({}, config=config)
logger.info("第一次執行結果：{}", first_res)

logger.info("{}-> 第二次執行 <-{}", "=" * 10, "=" * 10)
second_res = graph.invoke(None, config=config)
logger.info("第二次執行結果：{}", second_res)

logger.info("{}-> 第三次執行 <-{}", "=" * 10, "=" * 10)
third_res = graph.invoke(None, config=config)
logger.info("第三次執行結果：{}", third_res)

logger.info("{}-> 第四次執行 <-{}", "=" * 10, "=" * 10)
final_res = graph.invoke(None, config=config)
logger.info("第四次執行結果：{}", final_res)

logger.info("{}-> 完畢 <-{}", "=" * 10, "=" * 10)
```

**執行結果如下**

![image-20260618112859465](images/image-20260618112859465.png)

```json
2026-06-18 11:28:49.920 | INFO     | __main__:<module>:62 - ==========-> 第一次執行 <-==========
2026-06-18 11:28:49.922 | INFO     | __main__:<module>:64 - 第一次執行結果：None
2026-06-18 11:28:49.923 | INFO     | __main__:<module>:66 - ==========-> 第二次執行 <-==========
2026-06-18 11:28:49.925 | INFO     | __main__:node_a:11 - node_a 被執行
2026-06-18 11:28:49.927 | INFO     | __main__:node_d:29 - node_d 被執行
2026-06-18 11:28:49.931 | INFO     | __main__:<module>:68 - 第二次執行結果：{'final_res': 'node_a 執行的中間結果'}
2026-06-18 11:28:49.931 | INFO     | __main__:<module>:70 - ==========-> 第三次執行 <-==========
2026-06-18 11:28:49.933 | INFO     | __main__:node_b:17 - node_b 被執行
2026-06-18 11:28:49.935 | INFO     | __main__:node_e:33 - node_e 被執行
2026-06-18 11:28:49.939 | INFO     | __main__:<module>:72 - 第三次執行結果：{'final_res': 'node_b 執行的中間結果'}
2026-06-18 11:28:49.940 | INFO     | __main__:<module>:74 - ==========-> 第四次執行 <-==========
2026-06-18 11:28:49.940 | INFO     | __main__:node_c:23 - node_c 被執行
2026-06-18 11:28:49.942 | INFO     | __main__:<module>:76 - 第四次執行結果：{'final_res': 'node_c 執行的中間結果'}
2026-06-18 11:28:49.943 | INFO     | __main__:<module>:78 - ==========-> 完畢 <-==========
```

**`node_a`** 和 **`node_d`** 屬於同一個超步

**`node_b`** 和 **`node_e`** 屬於同一個超步

我們只在 **`node_a`** 和 **`node_b`** 前後設定了超步，但它們的並行節點也被中斷了。

顯然，中斷髮生在超步邊界，而非節點邊界，與分析相符。

#### 8.2.3.2. 呼叫時設定斷點

呼叫時的斷點配置只對本次呼叫生效。

##### 8.2.3.2.1. 正確用法：恢復呼叫時設定相同的斷點

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from loguru import logger

class OverAllState(TypedDict):
    final_res: str

def node_a(state: OverAllState) -> OverAllState:
    logger.info("node_a 被執行")
    return {
        "final_res": "node_a 執行的中間結果"
    }

def node_b(state: OverAllState) -> OverAllState:
    logger.info("node_b 被執行")
    return {
        "final_res": "node_b 執行的中間結果"
    }

def node_c(state: OverAllState) -> OverAllState:
    logger.info("node_c 被執行")
    return {
        "final_res": "node_c 執行的中間結果"
    }


builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", "node_c")
builder.add_edge("node_c", END)

checkpointer = InMemorySaver()
graph = builder.compile(
    checkpointer=checkpointer
)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}

logger.info("{}-> 第一次執行 <-{}", "=" * 10, "=" * 10)
first_res = graph.invoke(
    {},
    config=config,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)
logger.info("第一次執行結果：{}", first_res)

logger.info("{}-> 第二次執行 <-{}", "=" * 10, "=" * 10)
second_res = graph.invoke(
    None,
    config=config,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)
logger.info("第二次執行結果：{}", second_res)

logger.info("{}-> 第三次執行 <-{}", "=" * 10, "=" * 10)
third_res = graph.invoke(
    None,
    config=config,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)
logger.info("第三次執行結果：{}", third_res)

logger.info("{}-> 第四次執行 <-{}", "=" * 10, "=" * 10)
final_res = graph.invoke(
    None,
    config=config,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)
logger.info("第四次執行結果：{}", final_res)

logger.info("{}-> 完畢 <-{}", "=" * 10, "=" * 10)
```

**執行結果如下**

![image-20260618113316239](images/image-20260618113316239.png)

```json
2026-06-18 11:32:55.457 | INFO     | __main__:<module>:49 - ==========-> 第一次執行 <-==========
2026-06-18 11:32:55.460 | INFO     | __main__:<module>:56 - 第一次執行結果：None
2026-06-18 11:32:55.460 | INFO     | __main__:<module>:58 - ==========-> 第二次執行 <-==========
2026-06-18 11:32:55.461 | INFO     | __main__:node_a:11 - node_a 被執行
2026-06-18 11:32:55.463 | INFO     | __main__:<module>:65 - 第二次執行結果：{'final_res': 'node_a 執行的中間結果'}
2026-06-18 11:32:55.463 | INFO     | __main__:<module>:67 - ==========-> 第三次執行 <-==========
2026-06-18 11:32:55.463 | INFO     | __main__:node_b:17 - node_b 被執行
2026-06-18 11:32:55.465 | INFO     | __main__:<module>:74 - 第三次執行結果：{'final_res': 'node_b 執行的中間結果'}
2026-06-18 11:32:55.466 | INFO     | __main__:<module>:76 - ==========-> 第四次執行 <-==========
2026-06-18 11:32:55.467 | INFO     | __main__:node_c:23 - node_c 被執行
2026-06-18 11:32:55.468 | INFO     | __main__:<module>:83 - 第四次執行結果：{'final_res': 'node_c 執行的中間結果'}
2026-06-18 11:32:55.468 | INFO     | __main__:<module>:85 - ==========-> 完畢 <-==========
```

我們期望在 **`node_a`** 和 **`node_b`** 前後中斷，此時執行結果和預期相符。

##### 8.2.3.2.2. 錯誤用法：恢復呼叫時不再設定斷點

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from loguru import logger

class OverAllState(TypedDict):
    final_res: str

def node_a(state: OverAllState) -> OverAllState:
    logger.info("node_a 被執行")
    return {
        "final_res": "node_a 執行的中間結果"
    }

def node_b(state: OverAllState) -> OverAllState:
    logger.info("node_b 被執行")
    return {
        "final_res": "node_b 執行的中間結果"
    }

def node_c(state: OverAllState) -> OverAllState:
    logger.info("node_c 被執行")
    return {
        "final_res": "node_c 執行的中間結果"
    }


builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", "node_c")
builder.add_edge("node_c", END)

checkpointer = InMemorySaver()
graph = builder.compile(
    checkpointer=checkpointer
)

from IPython.display import display
display(graph)

config = {"configurable": {"thread_id": "123"}}

logger.info("{}-> 第一次執行 <-{}", "=" * 10, "=" * 10)
first_res = graph.invoke(
    {},
    config=config,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)
logger.info("第一次執行結果：{}", first_res)

logger.info("{}-> 第二次執行 <-{}", "=" * 10, "=" * 10)
second_res = graph.invoke(
    None,
    config=config,
    interrupt_before=["node_a", "node_b"],
    interrupt_after=["node_a", "node_b"]
)
logger.info("第二次執行結果：{}", second_res)

logger.info("{}-> 第三次執行 <-{}", "=" * 10, "=" * 10)
third_res = graph.invoke(None, config=config)
logger.info("第三次執行結果：{}", third_res)

logger.info("{}-> 第四次執行 <-{}", "=" * 10, "=" * 10)
final_res = graph.invoke(None, config=config)
logger.info("第四次執行結果：{}", final_res)

logger.info("{}-> 完畢 <-{}", "=" * 10, "=" * 10)
```

**執行結果如下**

![image-20260618113535376](images/image-20260618113535376.png)

```json
2026-06-18 11:35:16.236 | INFO     | __main__:<module>:49 - ==========-> 第一次執行 <-==========
2026-06-18 11:35:16.259 | INFO     | __main__:<module>:56 - 第一次執行結果：None
2026-06-18 11:35:16.260 | INFO     | __main__:<module>:58 - ==========-> 第二次執行 <-==========
2026-06-18 11:35:16.261 | INFO     | __main__:node_a:11 - node_a 被執行
2026-06-18 11:35:16.263 | INFO     | __main__:<module>:65 - 第二次執行結果：{'final_res': 'node_a 執行的中間結果'}
2026-06-18 11:35:16.263 | INFO     | __main__:<module>:67 - ==========-> 第三次執行 <-==========
2026-06-18 11:35:16.264 | INFO     | __main__:node_b:17 - node_b 被執行
2026-06-18 11:35:16.265 | INFO     | __main__:node_c:23 - node_c 被執行
2026-06-18 11:35:16.266 | INFO     | __main__:<module>:69 - 第三次執行結果：{'final_res': 'node_c 執行的中間結果'}
2026-06-18 11:35:16.267 | INFO     | __main__:<module>:71 - ==========-> 第四次執行 <-==========
2026-06-18 11:35:16.267 | INFO     | __main__:<module>:73 - 第四次執行結果：{'final_res': 'node_c 執行的中間結果'}
2026-06-18 11:35:16.268 | INFO     | __main__:<module>:75 - ==========-> 完畢 <-==========
```

本例中，我們只在初次呼叫和第一次恢復執行時設定斷點。

由日誌可知，按照期望，第二次恢復執行之後，**`node_b`** 執行完成後還應中斷一次，然而，因為本次沒有設定斷點，因此計算圖不再中斷，**`node_b`** 和 **`node_c`** 都在本次呼叫完成，計算圖結束。

在第四次呼叫時，計算圖已經執行完畢，恢復執行實際上不會執行任何邏輯，只是將計算圖的最終狀態返回。

# 9. 專案部署

## 9.1. 本地部署並對接`LangSmith`

**`LangSmith`** 是 **`LangChain`** 官方提供的 **`Agent`** 應用工程平臺，主要用於對基於 **`LangGraph`**、**`LangChain`** 等框架開發的 **`Agent`** 應用進行執行鏈路追蹤、除錯、評估和生產監控。

**`LangChain`** 官方提供了開箱即用的 **`LangSmith` 雲服務**，訪問地址為：

> [https://smith.langchain.com](https://smith.langchain.com/)

此外，**`LangSmith`** 也支援混合部署和私有化部署。

除了基本的執行鏈路追蹤，**`LangSmith` 雲服務** 還提供了用於除錯的 **`studio`**，要使用這個模組的功能，需要在本地部署 **`LangGraph`** 專案，這正是本節要完成的任務。

本節將部署一個經典的 **`HITL`** 應用，並在 **`LangSmith` 雲服務** 的 **`studio`** 中除錯。

### 9.1.1. 補充依賴

本章用命令列工具 **`langgraph-cli`** 部署專案，需要補充相關依賴，如下所示。

在 **`requiremtents_full.txt`** 中補充依賴

```json
# LangGraph 本地 Agent Server、Studio、熱過載
langgraph-cli[inmem]==0.4.30
```

放在

```json
# =========================================================
# LangGraph / Agent 編排
# 作用：構建 Agent、狀態圖、多步驟工作流、檢查點、PostgreSQL 持久化
# =========================================================
```

模組下

然後命令列啟用專案的 **`conda`** 環境，執行

```powershell
(langgraph) PS C:\Users\Lenovo\OneDrive\文件\AI\langgraph> pip install -r .\requirements_full.txt
```

即可。

### 9.1.2. 準備本地專案

在專案任意位置建立 **`hitl_demo`** 目錄，作為 **`LangGraph`** 本地專案的根目錄。

#### 9.1.2.1. 專案結構

專案結構如下所示

```powershell
hitl_demo/
├── src
    ├── __init__.py
│   └── agent.py
├── .env
└── langgraph.json
```

其中：

- **`src`**：原始碼包，存放業務程式碼
  - **`__init__.py`**：**`Python`** 包的初始化檔案
  - **`agent.py`**：原始碼檔案，包含業務邏輯，**`langgraph-cli`** 會根據配置檔案讀取其中的 **`Agent`** 或 **`Graph`** 物件。

- **`.env`**：當前專案的環境變數，本次部署時，**`langgraph-cli`** 會從中載入環境變數。對接 **`LangSmith` 雲服務** 時，需要確保該檔案中包含相關的環境變數。
- **`langgraph.json`**：專案配置檔案，用於管理依賴並定位原始碼中的 **`agent`** 物件。

#### 9.1.2.2. 程式碼清單

##### 9.1.2.2.1. `__init__.py`

留空即可。

##### 9.1.2.2.2. `agent.py`

寫入以下內容

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class OverAllState(TypedDict):
    username: str # 姓名
    age: int # 年齡
    gender: Literal["male", "female"] # 性別

def get_info_node(state: OverAllState) -> OverAllState:
    username = interrupt("請輸入您的使用者名稱：")
    age = interrupt("請輸入您的年齡：")
    gender = interrupt("請輸入您的性別：(male/female)")

    return {
        "username": username,
        "age": age,
        "gender": gender
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("get_info_node", get_info_node)
builder.add_edge(START, "get_info_node")
builder.add_edge("get_info_node", END)

graph = builder.compile()
```

**`graph`** 物件是我們希望除錯的計算圖例項。

**注意：** **`langgraph-cli`** 啟動的本地服務會幫我們管理檢查點，所以程式碼中不要傳遞檢查點儲存器，否則啟動本地服務時將報錯。

##### 9.1.2.2.3. `.env`

確保該檔案中有 **`LANGSMITH_API_KEY`** 變數

```properties
LANGSMITH_API_KEY=xxx
```

可以根據需求新增所需的環境變數。

如果希望同時啟用 **`LangSmith`** 的追蹤功能，需要新增以下環境變數

```properties
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_PROJECT="hitl-demo" # 專案名稱，自定義
```

配置後，可以在 **`LangSmith` 雲服務** 的以下介面根據專案名稱追蹤應用執行的詳細資訊。

![image-20260618155610059](images/image-20260618155610059.png)

##### 9.1.2.2.4. `langgraph.json`

寫入以下內容

```json
{
  "dependencies": ["."],
  "graphs": {
    "graph": "./src/agent.py:graph"
  },
  "env": ".env"
}
```

- **`dependencies`**：**`langgraph-cli`** 啟動的本地服務的依賴項，接收型別為列表的值

  列表元素只有 **`"."`** 表示從本次環境中載入依賴。如果在名為 **`langchain`** 的 **`conda`** 環境中載入啟動 **`LangGraph`** 本地服務，則會從該環境中載入依賴。

- **`graphs`**：計算圖或 **`Agent`** 物件的對映

  這是個字典，其中每個鍵值對錶示一條對映關係

  - **`Key`**：在 **`LangSmith Studio`** 中顯示的應用名稱
  - **`Value`**：相應的**應用例項**在專案原始碼中的路徑
    - **`:`** 之前為應用例項所在的程式碼
    - **`:`** 之後為應用例項在程式碼中的**變數名**

- **`env`**：環境變數檔案路徑

### 9.1.3. 啟動專案

在命令列執行 

```powershell
langgraph dev
```

該命令將會啟動一個輕量的本地服務，用於測試。

```
#報錯
UnicodeDecodeError: 'gbk' codec can't decode byte 0xaf in position 60: illegal multibyte sequence
#原因
  agent.py 裡有中文註釋（# 姓名、# 年齡），在 Windows 下 Python 預設用 GBK 編碼讀取 .py 檔案，遇到 GBK 無法解碼的位元組就報
  UnicodeDecodeError。
  
  解決方法

  在 PowerShell 中（你平時用的終端），執行前先設定環境變數：

conda activate langgraph
$env:PYTHONUTF8 = "1"
langgraph dev
  
  或者一行搞定：

conda activate langgraph; $env:PYTHONUTF8 = "1"; langgraph dev

  永久修復（推薦）

  在 conda 的 langgraph 環境中設定該變數，之後 activate 就自動生效：

conda activate langgraph
conda env config vars set PYTHONUTF8=1
conda deactivate
conda activate langgraph

  這樣以後每次 langgraph dev 都不用再手動設定了。
```



**如下所示**

```powershell
(langgraph) PS C:\Users\Lenovo\OneDrive\文件\AI\langgraph\tutorials\hitl_demo> langgraph dev
```

**啟動日誌如下**

![image-20260618145109521](images/image-20260618145109521.png)

如果配置無誤，執行命令後通常會自動跳轉至

**`Studio UI`** 路徑 

> https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024

如果沒有跳轉，在瀏覽器輸入連結即可。

**頁面如下所示**

![image-20260618145350749](images/image-20260618145350749.png)

可以看到計算圖的拓撲結構。

### 9.1.4. 除錯

#### 9.1.4.1. 首次呼叫

該應用不需要任何輸入狀態，**`Input`** 字典留空即可

點選 **`Submit`** 啟動計算圖

![image-20260618150027247](images/image-20260618150027247.png)

#### 9.1.4.2. 第一次恢復執行

計算圖觸發第一個斷點，只需要輸入本地開發時傳遞給 **`Command(resume)`** 的值即可

![image-20260618150257805](images/image-20260618150257805.png)

#### 9.1.4.3. 第二次恢復執行

輸入年齡

![image-20260618150507901](images/image-20260618150507901.png)

#### 9.1.4.4. 第三次恢復執行

輸入性別

![image-20260618150603796](images/image-20260618150603796.png)

#### 9.1.4.5. 最終結果

![image-20260618150618027](images/image-20260618150618027.png)

### 9.1.5. 除錯時新增靜態斷點

我們可以在除錯時新增靜態斷點

![image-20260622094203428](images/image-20260622094203428.png)

我們在 **`get_info_node`** 之前新增斷點

![image-20260622094313578](images/image-20260622094313578.png)

執行

![image-20260622094329281](images/image-20260622094329281.png)

中斷後繼續

![image-20260622094437681](images/image-20260622094437681.png)

開始執行正常的節點計算邏輯

![image-20260622094515519](images/image-20260622094515519.png)

## 9.2. 本地部署並對接`AgentChatUI`

**`AgentChatUI`** 是 **`langchain-ai`** 旗下另一個開源框架，專為帶有 **`messages`** 狀態欄位的計算圖或 **`Agent`** 應用提供前端互動頁面。

預設情況下，狀態中的其它欄位可以被後端正常處理，但是不會在前端展示。

**官方倉庫地址如下**

> https://github.com/langchain-ai/agent-chat-ui

同樣提供了開箱即用的**雲服務**

> https://agentchat.vercel.app/

### 9.2.1. 準備檔案

#### 9.2.1.1. `chat_agent.py` 

在專案的 **`src`** 目錄下新建 **`chat_agent.py`**，寫入以下內容

```python
from typing import Literal

from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.types import interrupt

from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    根據城市名稱，查詢當日天氣。

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣很好"

tools = [get_weather]
tools_by_name = {
    current_tool.name: current_tool
    for current_tool in tools
}
model_with_tools = model.bind_tools(tools)

def llm_node(state: MessagesState) -> dict:
    response = model_with_tools.invoke(state["messages"])

    return {
        "messages": [response]
    }

def tool_node(state: MessagesState) -> dict:
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls

    # 一次中斷，提交所有待審批的工具呼叫
    resume_value = interrupt({
        "action_requests": [
            {
                "name": tool_call["name"],
                "args": tool_call["args"],
                "description": (
                    f"是否允許呼叫工具 {tool_call['name']}，"
                    f"引數為 {tool_call['args']}？"
                ),
            }
            for tool_call in tool_calls
        ],
        "review_configs": [
            {
                "action_name": tool_call["name"],
                "allowed_decisions": [
                    "approve",
                    "reject",
                    "edit",
                ],
            }
            for tool_call in tool_calls
        ],
    })

    decisions = resume_value.get("decisions", [])
    tool_messages = []

    for index, tool_call in enumerate(tool_calls):
        decision = (
            decisions[index]
            if index < len(decisions)
            else {"type": "reject"}
        )

        decision_type = decision.get("type")

        if decision_type == "approve":
            selected_tool = tools_by_name[tool_call["name"]]
            result = selected_tool.invoke(tool_call["args"])

        elif decision_type == "edit":
            edited_action = decision["edited_action"]
            edited_args = edited_action["args"]

            selected_tool = tools_by_name[tool_call["name"]]
            result = selected_tool.invoke(edited_args)

        else:
            result = decision.get(
                "message",
                "使用者拒絕呼叫該工具",
            )

        tool_messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
            )
        )

    return {
        "messages": tool_messages
    }


def router(
    state: MessagesState,
) -> Literal["tool_node", END]:
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tool_node"

    return END


builder = StateGraph(state_schema=MessagesState)

builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_node")

builder.add_conditional_edges(
    "llm_node",
    router,
    ["tool_node", END],
)

builder.add_edge("tool_node", "llm_node")

chat_graph = builder.compile()
```

此處返回的中斷資訊，遵循 **`AgentChatUI`** 定義的 **`HITL`** 協議，遵循此協議，則前端可以正確渲染中斷資訊，前端期望的中斷資訊格式如下：

```json
{
    "action_requests": [
        {
            "name": "get_weather",
            "args": {
                "city": "杭州"
            },
            "description": "是否允許查詢杭州天氣？"
        }
    ],
    "review_configs": [
        {
            "action_name": "get_weather",
            "allowed_decisions": [
                "approve",
                "reject",
                "edit"
            ]
        }
    ]
}
```

當中斷髮生時，前端會將中斷資訊渲染在對話方塊中，根據使用者操作的不同，後端拿到的反饋資料樣式如下

- **`approve`**：

  ```json
  {
      "decisions": [
          {
              "type": "approve"
          }
      ]
  }
  ```

- **`reject`**：

  ```json
  {
      "decisions": [
          {
              "type": "reject",
              "message": "不允許執行該操作"
          }
      ]
  }

- **`edit`**：

  ```json
  {
      "decisions": [
          {
              "type": "edit",
              "edited_action": {
                  "name": "get_weather",
                  "args": {
                      "city": "上海"
                  }
              }
          }
      ]
  }

#### 9.2.1.2. 更改`langgraph.json`

在 **`graphs`** 中新增條目，如下

```json
{
  "dependencies": ["."],
  "graphs": {
    "graph": "./src/agent.py:graph",
    "chat_graph": "./src/chat_agent.py:chat_graph"
  },
  "env": ".env"
}
```

### 9.2.2. 對接`AgentChatUI`

#### 9.2.2.1. 重啟本地服務

#### 9.2.2.2. 訪問雲服務

在官方雲服務入口頁面填入需要的資訊

![image-20260618162305375](images/image-20260618162305375.png)

- **`Deployment URL`**：本地服務 **`URL`**
- **`Assistant / Graph ID`**：配置檔案中宣告的應用名稱
- **`LangSmith API Key`**：略

點選 **`Continue`**，如果配置正確，則跳轉至以下頁面

![image-20260618162323141](images/image-20260618162323141.png)

### 9.2.3. 測試

#### 9.2.3.1. 對話

![image-20260618162337948](images/image-20260618162337948.png)

#### 9.2.3.2. 工具呼叫

在工具節點新增了 **`HITL`** 機制，所以呼叫工具會觸發中斷

![image-20260618162433292](images/image-20260618162433292.png)

##### 9.2.3.2.1. 同意呼叫

點選 **`Approve`** 按鈕

![image-20260618162626628](images/image-20260618162626628.png)

**結果如下**

![image-20260618162813994](images/image-20260618162813994.png)

##### 9.2.3.2.2. 修改引數後呼叫

![image-20260618162911108](images/image-20260618162911108.png)

**修改後提交，結果如下**

![image-20260618163010522](images/image-20260618163010522.png)

##### 9.2.3.2.3. 拒絕呼叫

![image-20260618163130038](images/image-20260618163130038.png)

**編輯原因後拒絕，結果如下**

![image-20260618163143688](images/image-20260618163143688.png)

#### 9.2.3.3. 檢視歷史記錄

![image-20260618163230394](images/image-20260618163230394.png)

左側列出了歷史會話，點選會話名稱即可檢視歷史會話

![image-20260618163307768](images/image-20260618163307768.png)

如果配置了 **`LangSmith`** 追蹤所需的環境變數，還可以在以下頁面追蹤呼叫的詳細資訊。

![image-20260618162754391](images/image-20260618162754391.png)

# 10. 工具呼叫節點

## 10.1. 工具節點的實現

工具是 **`Agent`** 擴充套件外部能力的重要元件之一。本節以最基礎的 **`ReAct` 式工具呼叫迴圈**為例，分別介紹手動實現工具節點和使用預構建 **`ToolNode`** 兩種方式。

手動實現有助於理解工具呼叫的基本流程：模型生成工具呼叫請求，工具節點根據名稱查詢並執行工具，再將執行結果封裝成與原工具呼叫對應的 **`ToolMessage`**。不過，實際專案還需要處理引數校驗、異常處理、執行時注入、並行執行以及 **`Command`** 傳播等問題。

**`ToolNode`** 對這些通用邏輯進行了封裝，適合在需要自定義圖結構和工具呼叫流程的場景中使用。

### 10.1.1. 手動處理工具呼叫

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from loguru import logger
from dotenv import load_dotenv
load_dotenv(override=True)

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    查詢指定城市的當日天氣

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣不錯"

@tool(parse_docstring=True)
def get_news(home_or_abroad: bool) -> str:
    """
    查詢國內外新聞

    Args:
        home_or_abroad: 查詢國內還是國外新聞，True: 國內新聞，False：國外新聞
    """
    if home_or_abroad:
        return "Kimi 新模型釋出"
    return "Anthropic 暫停新模型訪問"

tools_by_name = {
    "get_weather": get_weather,
    "get_news": get_news
}
tools = [get_weather, get_news]

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)
model_with_tools = model.bind_tools(tools=tools)

def llm_node(state: MessagesState) -> MessagesState:
    messages = state['messages']
    response = model_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def tool_node(state: MessagesState) -> MessagesState:
    last_msg = state['messages'][-1]
    if not last_msg.tool_calls:
        return {}

    tool_msgs = []
    for tool_call in last_msg.tool_calls:
        tool = tools_by_name[tool_call["name"]]
        logger.info("工具 {} 被呼叫, 對應的 tool_call: {}", tool_call["name"], tool_call)
        tool_res = tool.invoke(tool_call["args"])
        tool_msg = ToolMessage(
            name = tool_call["name"],
            content = tool_res,
            tool_call_id = tool_call["id"]
        )
        tool_msgs.append(tool_msg)

    return {
        "messages": tool_msgs
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    if state['messages'][-1].tool_calls:
        return "tool_node"
    return END

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", tool_node)
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

graph = builder.compile()

from IPython.display import display
display(graph)

res = graph.invoke({"messages": [HumanMessage("今天北京天氣如何？國內有哪些新聞")]})
for msg in res['messages']:
    msg.pretty_print()
```

> **注意**
>
> 上面的手動實現會按照 **`tool_calls`** 的順序序列執行工具，主要用於展示底層流程。**`ToolNode`** 在同步呼叫中可透過執行器並行處理多個工具呼叫，在非同步呼叫中則使用 **`asyncio.gather()`** 併發執行。

**執行結果如下**

![image-20260622095910802](images/image-20260622095910802.png)

```json
2026-06-22 09:59:05.258 | INFO     | __main__:tool_node:67 - 工具 get_weather 被呼叫, 對應的 tool_call: {'name': 'get_weather', 'args': {'city': '北京'}, 'id': 'call_00_lpemFmfsKxTtEKjweosB0896', 'type': 'tool_call'}
2026-06-22 09:59:05.259 | INFO     | __main__:tool_node:67 - 工具 get_news 被呼叫, 對應的 tool_call: {'name': 'get_news', 'args': {'home_or_abroad': True}, 'id': 'call_01_DDLZCKnovq6EtdrD6XXw2202', 'type': 'tool_call'}
================================ Human Message =================================

今天北京天氣如何？國內有哪些新聞
================================== Ai Message ==================================

好的，我來查詢今天北京的天氣和國內新聞。
Tool Calls:
  get_weather (call_00_lpemFmfsKxTtEKjweosB0896)
 Call ID: call_00_lpemFmfsKxTtEKjweosB0896
  Args:
    city: 北京
  get_news (call_01_DDLZCKnovq6EtdrD6XXw2202)
 Call ID: call_01_DDLZCKnovq6EtdrD6XXw2202
  Args:
    home_or_abroad: True
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================= Tool Message =================================
Name: get_news

Kimi 新模型釋出
================================== Ai Message ==================================

以下是今天的查詢結果：

### 🌤️ 北京天氣
今天北京的天氣**不錯**，適合外出活動哦！

### 📰 國內新聞
目前有一條重要新聞：**Kimi 新模型釋出**

如果你想了解更多詳情，可以繼續問我！
```

### 10.1.2. 用`ToolNode`處理工具呼叫

上一節的工具節點完成了以下工作：讀取最後一條 **`AIMessage`** 中的 **`tool_calls`**，根據工具名稱查詢並執行對應工具，再把執行結果封裝成與原工具呼叫一一對應的 **`ToolMessage`**。

這種實現適合幫助我們理解工具呼叫的基本流程，但它只覆蓋了最簡單的場景。實際專案還需要處理無效工具名、引數校驗、異常處理、執行時引數注入、**`Command`** 傳播以及多個工具呼叫的並行執行等問題。

**`LangGraph`** 提供了預構建的 **`ToolNode`**。只需傳入工具列表，它便可以完成上述所有操作。

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt.tool_node import ToolNode
from langgraph.graph.message import MessagesState
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from dotenv import load_dotenv
load_dotenv(override=True)

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    查詢指定城市的當日天氣

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣不錯"

@tool(parse_docstring=True)
def get_news(home_or_abroad: bool) -> str:
    """
    查詢國內外新聞

    Args:
        home_or_abroad: 查詢國內還是國外新聞，True: 國內新聞，False：國外新聞
    """
    if home_or_abroad:
        return "Kimi 新模型釋出"
    return "Anthropic 暫停新模型訪問"

tools = [get_weather, get_news]

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)
model_with_tools = model.bind_tools(tools=tools)

def llm_node(state: MessagesState) -> MessagesState:
    messages = state['messages']
    response = model_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    if state['messages'][-1].tool_calls:
        return "tool_node"
    return END

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", ToolNode(tools=tools))
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

graph = builder.compile()

from IPython.display import display
display(graph)

res = graph.invoke({"messages": [HumanMessage("今天北京天氣如何？國內有哪些新聞？")]})
for msg in res['messages']:
    msg.pretty_print()
```

**執行結果如下**

![image-20260622100605743](images/image-20260622100605743.png)

```json
================================ Human Message =================================

今天北京天氣如何？國內有哪些新聞？
================================== Ai Message ==================================

好的，我來同時查詢北京天氣和國內新聞。
Tool Calls:
  get_weather (call_00_BBHYjTwSiWbGolSrp7yb9812)
 Call ID: call_00_BBHYjTwSiWbGolSrp7yb9812
  Args:
    city: 北京
  get_news (call_01_3XEu887comx2s1SMtw8h3282)
 Call ID: call_01_3XEu887comx2s1SMtw8h3282
  Args:
    home_or_abroad: True
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================= Tool Message =================================
Name: get_news

Kimi 新模型釋出
================================== Ai Message ==================================

以下是您查詢的資訊：

---

### 🌤️ 北京今日天氣
北京今天**天氣不錯**，適合外出活動。

### 📰 國內新聞
今日國內有一條重要新聞：**Kimi 新模型釋出**。

如果您想了解更多詳細內容，隨時可以繼續問我！
```

## 10.2. 進階用法

### 10.2.1. `ToolRuntime`介紹

**`ToolRuntime`** 是專門面向工具呼叫的執行時物件。

按照官方規範：

- 工具函式中存在名為 **`runtime`**
- 並且型別標註為 **`ToolRuntime`** 的引數時

底層執行時會在呼叫工具前自動注入 **`ToolRuntime`** 例項。根據原始碼實現，某些不規範的寫法也能注入執行時例項，但並不規範，不推薦。

需要注意，**`ToolRuntime`** 與圖節點中使用的 **`langgraph.runtime.Runtime`** 並不是同一個型別。前者額外提供了當前圖狀態、執行配置和工具呼叫 ID 等工具呼叫專屬資訊。

當前版本，**`ToolRuntime`** 的核心定義如下：

```python
@dataclass
class ToolRuntime(_DirectlyInjectedToolArg, Generic[ContextT, StateT]):
    state: StateT
    context: ContextT
    config: RunnableConfig
    stream_writer: StreamWriter
    tool_call_id: str | None
    store: BaseStore | None
```

- **`state`**：圖狀態，短期記憶
- **`context`**：執行時上下文
- **`config`**：執行時配置，包含後設資料
- **`stream_writer`**：自定義流式輸出寫入器
- **`tool_call_id`**：工具呼叫 **`ID`**
- **`store`**：長期記憶

藉助 **`runtime`**，工具可以訪問上述所有資源。

### 10.2.2. 在工具中更新狀態

工具不僅可以返回普通結果，還可以返回 **`Command(update=...)`**，將業務結果寫入圖狀態。

當工具由模型發起呼叫時，訊息歷史中的 **`AIMessage.tool_calls`** 必須緊跟與之匹配的 **`ToolMessage`**。

當工具返回普通結果時，**`ToolNode`** 會幫我們完成執行結果到 **`ToolMessage`** 的轉換，並追加到訊息列表。

但工具返回 **`Command`** 時，上述操作需要開發者完成，此時還應在 **`Command.update`** 的訊息欄位中寫入對應的 **`ToolMessage`**。

如果同一輪並行執行的多個工具可能更新同一個普通狀態欄位，需要為該欄位配置合適的歸併函式；否則可能出現併發更新衝突。本例中的兩個工具分別更新 **`weather_res`** 和 **`news_res`**，因此不存在該問題。

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt.tool_node import ToolNode, ToolRuntime
from langgraph.types import Command
from langgraph.graph.message import MessagesState

from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from dotenv import load_dotenv
load_dotenv(override=True)

class OverAllState(MessagesState):
    weather_res: str
    news_res: str

@tool(parse_docstring=True)
def get_weather(city: str, runtime: ToolRuntime) -> Command:
    """
    查詢指定城市的當日天氣

    Args:
        city: 城市名稱
    """
    res = f"{city} 今天天氣不錯"
    tool_call_id = runtime.tool_call_id
    tool_msg = ToolMessage(tool_call_id=tool_call_id, content=res)
    return Command(
        update = {
            "weather_res": res,
            "messages": [tool_msg]
        }
    )

@tool(parse_docstring=True)
def get_news(home_or_abroad: bool, runtime: ToolRuntime) -> Command:
    """
    查詢國內外新聞

    Args:
        home_or_abroad: 查詢國內還是國外新聞，True: 國內新聞，False：國外新聞
    """
    if home_or_abroad:
        res = "Kimi 新模型釋出"
    else:
        res = "Anthropic 暫停新模型訪問"
    tool_call_id = runtime.tool_call_id
    tool_msg = ToolMessage(tool_call_id=tool_call_id, content=res)
    return Command(
        update = {
            "news_res": res,
            "messages": [tool_msg]
        }
    )

tools = [get_weather, get_news]

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)
model_with_tools = model.bind_tools(tools=tools)

def llm_node(state: OverAllState) -> OverAllState:
    messages = state['messages']
    response = model_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def router(state: OverAllState) -> Literal["tool_node", END]:
    if state['messages'][-1].tool_calls:
        return "tool_node"
    return END

builder = StateGraph(state_schema=OverAllState)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", ToolNode(tools=tools))
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

graph = builder.compile()

from IPython.display import display
display(graph)

res = graph.invoke({"messages": [HumanMessage("今天北京天氣如何？國內有哪些新聞？")]})
print('=' * 30, '-> messages <-', '=' * 30)
for msg in res.pop('messages'):
    msg.pretty_print()

print('=' * 30, '-> res without messages <-', '=' * 30)
print(res)
```

**執行結果如下**

![image-20260622104243639](images/image-20260622104243639.png)

```json
============================== -> messages <- ==============================
================================ Human Message =================================

今天北京天氣如何？國內有哪些新聞？
================================== Ai Message ==================================

好的，我來同時查詢北京天氣和國內新聞。
Tool Calls:
  get_weather (call_00_hbEppxygz7DLDwaxg8X19090)
 Call ID: call_00_hbEppxygz7DLDwaxg8X19090
  Args:
    city: 北京
  get_news (call_01_wkG4j5Hjq4wkyTOaxzxT5267)
 Call ID: call_01_wkG4j5Hjq4wkyTOaxzxT5267
  Args:
    home_or_abroad: True
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================= Tool Message =================================
Name: get_news

Kimi 新模型釋出
================================== Ai Message ==================================

為您查詢到以下資訊：

### 🌤️ 北京今日天氣
今天北京的天氣**不錯**，比較適宜出行。

### 📰 國內新聞
- **Kimi 新模型釋出** — 國內AI領域又有新動態。

如果您想了解更多詳情，可以繼續問我！
============================== -> res without messages <- ==============================
{'weather_res': '北京 今天天氣不錯', 'news_res': 'Kimi 新模型釋出'}
```



### 10.2.3. 工具節點執行與容錯機制

**`ToolNode`** 提供同步工具呼叫包裝器 **`wrap_tool_call`**，用於在工具執行前後插入自定義邏輯。

它與 **`LangChain Agent`** 中介軟體 **`wrap_tool_call`** 的核心機制相同：接收當前工具呼叫請求 **`request`** 和真正執行工具的回撥 **`execute`**，可以選擇不呼叫、呼叫一次或多次 **`execute(request)`**，並最終返回 **`ToolMessage`** 或 **`Command`**。

因此，**`wrap_tool_call`** 可以用於重試、快取、請求改寫、短路返回和自定義控制流等場景。非同步工具鏈路還可以使用對應的 **`awrap_tool_call`**。

此處透過重試和快取機制的實現，介紹 **`wrap_tool_call`** 的用法。

#### 10.2.3.1. 實現重試機制

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt.tool_node import ToolNode
from langgraph.graph.message import MessagesState

from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from dataclasses import dataclass
from loguru import logger
from dotenv import load_dotenv
load_dotenv(override=True)

import random

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    查詢指定城市的當日天氣

    Args:
        city: 城市名稱
    """
    # 70% 機率因網路波動而呼叫失敗
    rand_int = random.randint(1,10)
    if rand_int < 8:
        raise ConnectionError("網路波動失敗")
    return f"{city} 今天天氣不錯"

tools = [get_weather]

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)
model_with_tools = model.bind_tools(tools=tools)

@dataclass
class UserContext:
    max_attempts: int

def llm_node(state: MessagesState) -> MessagesState:
    messages = state['messages']
    response = model_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    if state['messages'][-1].tool_calls:
        return "tool_node"
    return END

def wrap_tool_call(request, execute):
    max_attempts = request.runtime.context.max_attempts
    tool_call_id = request.runtime.tool_call_id

    tool_msg = ""
    for i in range(max_attempts):
        try:
            tool_msg = execute(request)
            break
        except ConnectionError as e:
            logger.info("工具呼叫失敗，當前呼叫次數: {}, 呼叫次數上限: {}, 異常資訊: {}", i + 1, max_attempts, e)

    if not tool_msg:
        tool_msg = ToolMessage(
            tool_call_id = tool_call_id,
            content = "呼叫次數到達上限，呼叫失敗"
        )

    return tool_msg

builder = StateGraph(state_schema=MessagesState, context_schema=UserContext)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", ToolNode(tools=tools, wrap_tool_call=wrap_tool_call))
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

graph = builder.compile()

from IPython.display import display
display(graph)

res = graph.invoke(
    {"messages": [HumanMessage("今天北京天氣如何？")]},
    context = UserContext(max_attempts=3))
for msg in res['messages']:
    msg.pretty_print()
```

**執行結果如下**

![image-20260622105919179](images/image-20260622105919179.png)

按照當前設計，每次工具呼叫有 **`70%`** 的機率失敗，最多嘗試 **`3`** 次。仍然可能最終失敗，如下所示。

```json
2026-06-22 11:12:21.039 | INFO     | __main__:wrap_tool_call:71 - 工具呼叫失敗，當前呼叫次數: 1, 呼叫次數上限: 3, 異常資訊: 網路波動失敗
2026-06-22 11:12:21.042 | INFO     | __main__:wrap_tool_call:71 - 工具呼叫失敗，當前呼叫次數: 1, 呼叫次數上限: 3, 異常資訊: 網路波動失敗
2026-06-22 11:12:21.046 | INFO     | __main__:wrap_tool_call:71 - 工具呼叫失敗，當前呼叫次數: 1, 呼叫次數上限: 3, 異常資訊: 網路波動失敗
================================ Human Message =================================

今天北京天氣如何？
================================== Ai Message ==================================

好的，我來查詢一下北京今天的天氣情況。
Tool Calls:
  get_weather (call_00_iYUeyQlDB0NuAAkcU1Zy3110)
 Call ID: call_00_iYUeyQlDB0NuAAkcU1Zy3110
  Args:
    city: 北京
================================= Tool Message =================================

呼叫次數到達上限，呼叫失敗
================================== Ai Message ==================================

抱歉，查詢天氣的服務暫時遇到了問題，無法獲取到北京今天的天氣資訊。可能是以下原因導致的：

1. **服務暫時不可用** - 可能是天氣資料介面出現了臨時故障
2. **網路問題** - 查詢過程中網路連線不穩定

建議您可以：
- **稍後再試**，看看服務是否恢復
- 透過手機上的天氣App或瀏覽器搜尋"北京天氣"來獲取最新資訊

非常抱歉給您帶來不便！如果還有其他問題需要幫助，請隨時告訴我。
```

也有可能最終成功，如下

```json
2026-06-22 14:03:22.371 | INFO     | __main__:wrap_tool_call:70 - 工具呼叫失敗，當前呼叫次數: 1, 呼叫次數上限: 3, 異常資訊: 網路波動失敗
================================ Human Message =================================

今天北京天氣如何？
================================== Ai Message ==================================

好的，我來幫你查詢一下今天北京的天氣情況。
Tool Calls:
  get_weather (call_00_IXWZ2mg3lxI09gzm9BbZ4314)
 Call ID: call_00_IXWZ2mg3lxI09gzm9BbZ4314
  Args:
    city: 北京
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================== Ai Message ==================================

今天北京的天氣**不錯**，是個適合外出活動的好日子！☀️

如果你需要更詳細的天氣資訊（比如具體溫度、風向等），可以告訴我，我再幫你進一步查詢。
```

#### 10.2.3.2. 實現快取機制

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt.tool_node import ToolNode
from langgraph.graph.message import MessagesState

from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from loguru import logger
import json
from dotenv import load_dotenv
load_dotenv(override=True)

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    查詢指定城市的當日天氣

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣不錯"

tools = [get_weather]

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)
model_with_tools = model.bind_tools(tools=tools)

def llm_node(state: MessagesState) -> MessagesState:
    messages = state['messages']
    response = model_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    if state['messages'][-1].tool_calls:
        return "tool_node"
    return END

global_cache = dict()
def wrap_tool_call(request, execute):
    tool_name = request.tool_call["name"]
    tool_args = json.dumps(request.tool_call["args"])
    tool_call_id = request.runtime.tool_call_id

    cache_key = (tool_name, tool_args)
    cache = global_cache.get(cache_key)

    if cache:
        logger.info("{} 呼叫命中快取", tool_name)
        tool_msg = ToolMessage(
            tool_call_id = tool_call_id,
            content = cache
        )
    else:
        tool_msg = execute(request)
        logger.info("將 {} 的呼叫結果寫入快取", tool_name)
        global_cache[cache_key] = tool_msg.content

    return tool_msg

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", ToolNode(tools=tools, wrap_tool_call=wrap_tool_call))
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

graph = builder.compile()

from IPython.display import display
display(graph)

print('=' * 30, '-> 第一次呼叫 - 北京 <-', '=' * 30)
res = graph.invoke({"messages": [HumanMessage("今天北京天氣如何？")]})
for msg in res['messages']:
    msg.pretty_print()

print('=' * 30, '-> 第二次呼叫 - 北京 <-', '=' * 30)
res = graph.invoke({"messages": [HumanMessage("今天北京天氣如何？")]})
for msg in res['messages']:
    msg.pretty_print()

print('=' * 30, '-> 第三次呼叫 - 杭州 <-', '=' * 30)
res = graph.invoke({"messages": [HumanMessage("今天杭州天氣如何？")]})
for msg in res['messages']:
    msg.pretty_print()
```

> **注意**
>
> 這裡使用的 **`global_cache`** 只是程序內快取，主要用於演示：它沒有 **`TTL`**、容量限制、併發保護和持久化能力，也只快取普通 **`ToolMessage`** 的內容。生產環境應根據資料時效性選擇 **`Redis`** 等快取系統，並把使用者、許可權、地域、工具版本等會影響結果的因素納入快取鍵；具有副作用的工具通常不應直接快取。

**執行結果如下**

![image-20260622112113218](images/image-20260622112113218.png)

```json
============================== -> 第一次呼叫 - 北京 <- ==============================
2026-06-22 14:05:29.845 | INFO     | __main__:wrap_tool_call:67 - 將 get_weather 的呼叫結果寫入快取
================================ Human Message =================================

今天北京天氣如何？
================================== Ai Message ==================================

好的，我來查詢一下北京今天的天氣情況。
Tool Calls:
  get_weather (call_00_RWpYgZGeskrexH2dOWol2713)
 Call ID: call_00_RWpYgZGeskrexH2dOWol2713
  Args:
    city: 北京
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================== Ai Message ==================================

北京今天天氣不錯哦！☀️ 是個適合外出活動的好天氣。不過具體溫度、風力等詳細資訊我就沒法提供了，建議您出門前可以根據自己的體感適當增減衣物。希望您度過愉快的一天！😊
============================== -> 第二次呼叫 - 北京 <- ==============================
2026-06-22 14:05:32.277 | INFO     | __main__:wrap_tool_call:60 - get_weather 呼叫命中快取
================================ Human Message =================================

今天北京天氣如何？
================================== Ai Message ==================================

好的，我來查詢一下北京今天的天氣情況。
Tool Calls:
  get_weather (call_00_Kimj3ySGhtIFhuYjIuw67098)
 Call ID: call_00_Kimj3ySGhtIFhuYjIuw67098
  Args:
    city: 北京
================================= Tool Message =================================

北京 今天天氣不錯
================================== Ai Message ==================================

北京今天天氣不錯！☀️ 是個適合出門的好天氣。不過具體的溫度和風力等詳細資訊沒有提供，如果你需要了解更多細節，可以告訴我哦~ 😊
============================== -> 第三次呼叫 - 杭州 <- ==============================
2026-06-22 14:05:34.514 | INFO     | __main__:wrap_tool_call:67 - 將 get_weather 的呼叫結果寫入快取
================================ Human Message =================================

今天杭州天氣如何？
================================== Ai Message ==================================

好的，我來查詢一下杭州今天的天氣情況。
Tool Calls:
  get_weather (call_00_KvnVrq2WNq1C9I0xKb3U7776)
 Call ID: call_00_KvnVrq2WNq1C9I0xKb3U7776
  Args:
    city: 杭州
================================= Tool Message =================================
Name: get_weather

杭州 今天天氣不錯
================================== Ai Message ==================================

杭州今天天氣不錯！☀️ 看起來是一個適合出行或者戶外活動的好日子。如果你有出門的計劃，可以放心安排哦～不過如果需要更具體的溫度、風力等資訊，建議可以再查一下實時的天氣預報。😊
```

