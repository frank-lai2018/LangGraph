# 11. 流式執行

## 11.1. 概述

### 11.1.1. 什麼是流式執行

**流式執行（`Streaming Execution`）**，是指程式在任務尚未全部完成時，就將執行過程中已經產生的中間結果、狀態變化或事件持續輸出給呼叫方，而不是等待整個任務結束後一次性返回最終結果。

簡而言之：流式執行就是

> 邊執行、邊產生事件、邊向呼叫方返回結果。

### 11.1.2. 什麼是`LangGraph`的流式執行

**`LangGraph`** 的流式執行是指，狀態圖計算過程中，將節點輸出、狀態更新、訊息增量、自定義事件或除錯資訊等寫入流式佇列，並在特定的時機將流式佇列中的資訊返還給呼叫者。

在同步執行中，這些資料最終進入內部的**同步流式佇列**；在非同步執行中，則進入對應的**非同步佇列**。呼叫方透過**迭代器**逐條消費這些資料，因此不必等到整張圖執行完畢後再獲得反饋。

### 11.1.3. `LangGraph`的流式執行`API`

**`LangGraph`** 提供了兩套流式執行 **`API`**

#### 11.1.3.1. `stream/astream`

獲取 **`LangGraph`** 執行過程中的業務資料或執行時資料

- **`stream`**：同步 **`API`**
- **`astream`**：非同步 **`API`**

呼叫方透過 **`stream_mode`** 選擇需要消費的內容，例如狀態、節點更新、模型訊息、自定義資料、檢查點或任務事件。這是本章的重點。

**`stream`與`astream`的區別**

| 維度 | `stream()` | `astream()` |
|:---|:---|:---|
| 呼叫方式 | 同步迭代 `for chunk in graph.stream(...)` | 非同步迭代 `async for chunk in graph.astream(...)` |
| 執行環境 | 普通 Python 指令碼 | `asyncio` 事件迴圈（Jupyter、FastAPI 等） |
| 引數與輸出 | 相同 `stream_mode`，語義一致 | 相同 `stream_mode`，語義一致 |
| 適用場景 | 同步批處理、CLI 工具 | `async` 服務端、結合其他非同步 IO |

#### 11.1.3.2. `astream_events`

獲取圖執行過程中產生的 **`Runnable`** 標準事件（元件生命週期、父子呼叫關係、輸入輸出等）。詳見 **[11.3. `astream_events`](#113-astream_events)**。

## 11.2. `stream/astream`

**`astream`** 是 **`stream`** 的非同步版本。二者使用相同的流模式，且在引數一致時，輸出資料的語義和封裝格式一致；區別主要在於呼叫方分別使用同步迭代和非同步迭代進行消費。

前面的章節我們都是透過 **`invoke`** 呼叫狀態圖。實際上，**`invoke`** 會在內部消費 **`stream`**，並把流式執行結果彙總為最終返回值；**`ainvoke`** 與 **`astream`** 的關係同理。

### 11.2.1. 輸出格式版本說明

從 **`LangGraph 1.1`** 開始，**`stream/astream`** 支援兩種輸出格式版本：

- **`v1`**：當前預設格式。輸出形態會隨引數變化：
  - 單個流模式通常直接返回該模式的資料；
  - 多個流模式返回 **`(mode, data)`**；
  - 啟用子圖流式輸出後，還會增加名稱空間資訊。
- **`v2`**：在 **`v1`** 基礎上做了封裝，統一返回 **`StreamPart`** 字典，固定包含 **`type`**、**`ns`** 和 **`data`** 三個欄位，增強了輸出的可讀性，簡化了解析難度、並補充了校驗機制。

本節基於 **`v1`** 展開。示例刻意把 **`stream_mode`** 寫成列表，即使每次只指定一種模式，也會得到 **`(mode, data)`** 二元組，便於觀測模式名稱，並且可以無縫擴充套件到指定多種模式的情況。

### 11.2.2. `stream_mode`

流式輸出支援不同的輸出模式 **`stream_mode`**，這規定了流式輸出的內容（在 **`LangGraph`** 中稱為 **`chunk`**）。**`stream_mode`** 可傳入單個字串或模式列表。

| 模式 | 輸出內容 | 適用場景 |
|:---|:---|:---|
| **`values`** | 每個超步後的完整狀態 | 需要完整狀態快照 |
| **`updates`** | 節點產生的狀態更新（增量） | 只關心節點輸出變化 |
| **`messages`** | `messages` 狀態欄位的增量更新 | LLM 對話流式輸出 |
| **`checkpoints`** | 檢查點更新事件（需檢查點儲存器） | 持久化監控、中斷除錯 |
| **`tasks`** | 任務開始/結果事件（含觸發通道、異常） | 執行時觀測、任務追蹤 |
| **`debug`** | `checkpoints` + `tasks` 的統一封裝，附加超步編號、時間戳 | 除錯排錯 |
| **`custom`** | 節點/工具透過 `stream_writer` 主動寫出的自定義資料 | 進度通知、階段說明 |

為便於觀察每種模式的資料結構，本節每次只啟用一種模式，但仍使用列表形式傳參（得到 `(mode, data)` 二元組）。

#### 11.2.2.1. `values`

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class OverAllState(TypedDict):
    initial_state: str
    node_a_output: str
    node_b_output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "node_a_output": "節點A的輸出"
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()
for chunk in graph.stream(
    {"initial_state": "初始狀態"},
    stream_mode=["values"],
):
    print(chunk)
```

**執行結果如下**

```json
('values', {'initial_state': '初始狀態'})
('values', {'initial_state': '初始狀態', 'node_a_output': '節點A的輸出'})
('values', {'initial_state': '初始狀態', 'node_a_output': '節點A的輸出', 'node_b_output': '節點B的輸出'})
```

#### 11.2.2.2. `updates`

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class OverAllState(TypedDict):
    initial_state: str
    node_a_output: str
    node_b_output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "node_a_output": "節點A的輸出"
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()
for chunk in graph.stream(
    {"initial_state": "初始狀態"},
    stream_mode=["updates"],
):
    print(chunk)
```

**執行結果如下**

```json
('updates', {'node_a': {'node_a_output': '節點A的輸出'}})
('updates', {'node_b': {'node_b_output': '節點B的輸出'}})
```

#### 11.2.2.3. `messages`

**示例如下**

```python
from langgraph.graph import StateGraph, START, END, MessagesState

from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek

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

def llm_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    response = model.invoke(messages)

    return {
        "messages": [response],
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

graph = builder.compile()

for chunk in graph.stream(
        {
            "messages":[HumanMessage(content="你好!")]
        },
    stream_mode=["values","messages"],
):
    print(chunk)

```

**執行結果如下**

```json
('values', {'messages': [HumanMessage(content='你好!', additional_kwargs={}, response_metadata={}, id='0f0ff522-bc84-4ead-8228-66221903e9b4')]})
('messages', (AIMessageChunk(content='', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='你好', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='！', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='很高興', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='見到', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='你', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='，', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='有什麼', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='可以', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='幫', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='你的', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='嗎', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='？', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='無論是', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='聊天', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='、', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='解答', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='問題', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='，', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='還是', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='需要', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='幫助', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='，', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='都可以', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='告訴我', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='哦', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='！', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='😊', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='', additional_kwargs={}, response_metadata={'finish_reason': 'stop', 'model_name': 'deepseek-v4-flash', 'system_fingerprint': 'fp_8b330d02d0_prod0820_fp8_kvcache_20260402', 'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], usage_metadata={'input_tokens': 6, 'output_tokens': 28, 'total_tokens': 34, 'input_token_details': {'cache_read': 0}, 'output_token_details': {}}, tool_call_chunks=[]), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('messages', (AIMessageChunk(content='', additional_kwargs={}, response_metadata={}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[], chunk_position='last'), {'langgraph_step': 1, 'langgraph_node': 'llm_node', 'langgraph_triggers': ('branch:to:llm_node',), 'langgraph_path': ('__pregel_pull', 'llm_node'), 'langgraph_checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'checkpoint_ns': 'llm_node:e0f03332-6641-0bb0-cf08-e99ffeb6c7a6', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
('values', {'messages': [HumanMessage(content='你好!', additional_kwargs={}, response_metadata={}, id='0f0ff522-bc84-4ead-8228-66221903e9b4'), AIMessage(content='你好！很高興見到你，有什麼可以幫你的嗎？無論是聊天、解答問題，還是需要幫助，都可以告訴我哦！😊', additional_kwargs={}, response_metadata={'finish_reason': 'stop', 'model_name': 'deepseek-v4-flash', 'system_fingerprint': 'fp_8b330d02d0_prod0820_fp8_kvcache_20260402', 'model_provider': 'deepseek'}, id='lc_run--019f5a6a-64cf-7573-874a-e669e00000ba', tool_calls=[], invalid_tool_calls=[], usage_metadata={'input_tokens': 6, 'output_tokens': 28, 'total_tokens': 34, 'input_token_details': {'cache_read': 0}, 'output_token_details': {}})]})
```

#### 11.2.2.4. `checkpoints`

**`checkpoints`** 模式依賴檢查點儲存器。它輸出的是執行時構造的檢查點事件，其結構接近 **`get_state()`** 返回的狀態快照.

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from langgraph.types import interrupt, Command

class OverAllState(TypedDict):
    initial_state: str
    parallel_node_a_1: str
    parallel_node_a_2: str
    node_b_output: str

def parallel_node_a_1(state: OverAllState) -> OverAllState:
    return {
        "parallel_node_a_1": "並行節點A-1的輸出"
    }

def parallel_node_a_2(state: OverAllState) -> OverAllState:
    return {
        "parallel_node_a_2": "並行節點A-2的輸出"
    }

def node_b(state: OverAllState) -> OverAllState:
    interrupt("hello")
    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("parallel_node_a_1", parallel_node_a_1)
builder.add_node("parallel_node_a_2", parallel_node_a_2)
builder.add_node("node_b", node_b)
builder.add_edge(START, "parallel_node_a_1")
builder.add_edge(START, "parallel_node_a_2")
builder.add_edge(["parallel_node_a_1", "parallel_node_a_2"], "node_b")
builder.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "123"}}
for chunk in graph.stream(
    {"initial_state": "初始狀態"},
    stream_mode=["checkpoints"],
    config=config
):
    print(chunk)

print('=' * 30, '-> 中斷前後分界線 <-', '=' * 30)

for chunk in graph.stream(
    Command(resume=""),
    stream_mode=["checkpoints"],
    config=config
):
    print(chunk)
```

**執行結果如下**

```python
# === 第 1 個檢查點：input 階段（step=-1），僅有 __start__ 任務 ===
(
    'checkpoints',
    {
        'config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a431-6009-bfff-dd033caf8a09'
            }
        },
        'parent_config': None,
        'values': {},
        'metadata': {
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        'next': ['__start__'],
        'tasks': [
            {
                'id': '6f4add75-8430-fd5b-46d5-93f40b5f142a',
                'name': '__start__',
                'interrupts': (),
                'state': None
            }
        ]
    }
)

# === 第 2 個檢查點：loop 階段（step=0），兩個並行節點待執行 ===
(
    'checkpoints',
    {
        'config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a436-66f0-8000-61f51460d18e'
            }
        },
        'parent_config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a431-6009-bfff-dd033caf8a09'
            }
        },
        'values': {
            'initial_state': '初始狀態'
        },
        'metadata': {
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        'next': ['parallel_node_a_1', 'parallel_node_a_2'],
        'tasks': [
            {
                'id': '0aa4a4d7-1e7f-f02f-25ef-46c088c7e1e0',
                'name': 'parallel_node_a_1',
                'interrupts': (),
                'state': None
            },
            {
                'id': 'd3670671-0bdb-6574-be1e-915be93b239e',
                'name': 'parallel_node_a_2',
                'interrupts': (),
                'state': None
            }
        ]
    }
)

# === 第 3 個檢查點：loop 階段（step=1），並行節點執行完畢，node_b 待執行 ===
(
    'checkpoints',
    {
        'config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a439-67c6-8001-f441fbddc2f9'
            }
        },
        'parent_config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a436-66f0-8000-61f51460d18e'
            }
        },
        'values': {
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出'
        },
        'metadata': {
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        'next': ['node_b'],
        'tasks': [
            {
                'id': 'cc97ac77-de6f-470b-d3c5-d0a94ea5534e',
                'name': 'node_b',
                'interrupts': (),
                'state': None
            }
        ]
    }
)

============================== -> 中斷前後分界線 <- ==============================

# === 第 4 個檢查點：中斷髮生時（step=1），node_b 的 interrupts 欄位包含中斷資訊 ===
(
    'checkpoints',
    {
        'config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a439-67c6-8001-f441fbddc2f9'
            }
        },
        'parent_config': {
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f17e909-a436-66f0-8000-61f51460d18e'
            }
        },
        'values': {
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出'
        },
        'metadata': {
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        'next': ['node_b'],
        'tasks': [
            {
                'id': 'cc97ac77-de6f-470b-d3c5-d0a94ea5534e',
                'name': 'node_b',
                'interrupts': (
                    {
                        'value': 'hello',
                        'id': '486f817f7367de26620067969c8780eb'
                    },
                ),
                'state': None
            }
        ]
    }
)

# === 第 5 個檢查點：resume 後（step=2），node_b 執行完畢，next 為空 ===
(
    'checkpoints',
    {
        'config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e926-5137-6203-8002-4e1f7ffb6aa1'
            }
        },
        'parent_config': {
            'configurable': {
                'checkpoint_ns': '',
                'thread_id': '123',
                'checkpoint_id': '1f17e909-a439-67c6-8001-f441fbddc2f9'
            }
        },
        'values': {
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出',
            'node_b_output': '節點B的輸出'
        },
        'metadata': {
            'source': 'loop',
            'step': 2,
            'parents': {}
        },
        'next': [],
        'tasks': []
    }
)
```

**檢視歷史檢查點列表**

```python
list(graph.get_state_history(config=config))
```

**執行結果如下**

```json
[
    StateSnapshot(
        values={
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出',
            'node_b_output': '節點B的輸出'
        },
        next=(),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16eb81-f230-641b-8002-53e494a0e53c'
            }
        },
        metadata={
            'source': 'loop',
            'step': 2,
            'parents': {}
        },
        created_at='2026-06-23T04:00:50.062223+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16eb81-f229-6a9b-8001-4049f4629aea'
            }
        },
        tasks=(),
        interrupts=()
    ),

    StateSnapshot(
        values={
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出'
        },
        next=(
            'node_b',
        ),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16eb81-f229-6a9b-8001-4049f4629aea'
            }
        },
        metadata={
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        created_at='2026-06-23T04:00:50.059522+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16eb81-f225-646d-8000-b7e7c665f75a'
            }
        },
        tasks=(
            PregelTask(
                id='f2153246-63f8-7422-31f6-2712d781be78',
                name='node_b',
                path=(
                    '__pregel_pull',
                    'node_b'
                ),
                error=None,
                interrupts=(
                    Interrupt(
                        value='hello',
                        id='6e3aa823181df313cfac730c024f4ed7'
                    ),
                ),
                state=None,
                result={
                    'node_b_output': '節點B的輸出'
                }
            ),
        ),
        interrupts=(
            Interrupt(
                value='hello',
                id='6e3aa823181df313cfac730c024f4ed7'
            ),
        )
    ),

    StateSnapshot(
        values={
            'initial_state': '初始狀態'
        },
        next=(
            'parallel_node_a_1',
            'parallel_node_a_2'
        ),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16eb81-f225-646d-8000-b7e7c665f75a'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-23T04:00:50.057725+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16eb81-f221-6a80-bfff-d157e04c0492'
            }
        },
        tasks=(
            PregelTask(
                id='419afd20-961a-9a90-49dd-d19f1448ebe0',
                name='parallel_node_a_1',
                path=(
                    '__pregel_pull',
                    'parallel_node_a_1'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'parallel_node_a_1': '並行節點A-1的輸出'
                }
            ),
            PregelTask(
                id='339d1e80-39f2-24d5-c677-3fb3f8314fd6',
                name='parallel_node_a_2',
                path=(
                    '__pregel_pull',
                    'parallel_node_a_2'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'parallel_node_a_2': '並行節點A-2的輸出'
                }
            )
        ),
        interrupts=()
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
                'checkpoint_id': '1f16eb81-f221-6a80-bfff-d157e04c0492'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-23T04:00:50.056245+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='20116610-8f9e-c556-b647-778737961e5a',
                name='__start__',
                path=(
                    '__pregel_pull',
                    '__start__'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'initial_state': '初始狀態'
                }
            ),
        ),
        interrupts=()
    )
]
```

| 對比維度 | `get_state_history()` | `checkpoints` 流 |
|:---|:---|:---|
| 排序方式 | 時間倒序（最新在前） | 超步編號升序（正向執行順序） |
| 頂層 `interrupts` | 有 | **無**（中斷資訊附著在 `tasks[].interrupts` 中） |

**中斷時序說明**：檢查點 `chunk` 在超步**第一階段**輸出，中斷在**第二階段**觸發。因此中斷髮生時最新檢查點仍為上一步（`step=1`），任務中斷資訊尚為空；恢復執行後第一階段重新輸出 `step=1` 檢查點時，中斷資訊已被記錄。

#### 11.2.2.5. `tasks`

**`tasks`** 模式以任務為單位輸出開始事件和結果事件。它比 **`updates`** 更偏向執行時觀測：除了任務結果，還會暴露任務輸入、觸發通道、異常和中斷資訊。

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class OverAllState(TypedDict):
    initial_state: str
    parallel_node_a_1: str
    parallel_node_a_2: str
    node_b_output: str

def parallel_node_a_1(state: OverAllState) -> OverAllState:
    return {
        "parallel_node_a_1": "並行節點A-1的輸出"
    }

def parallel_node_a_2(state: OverAllState) -> OverAllState:
    return {
        "parallel_node_a_2": "並行節點A-2的輸出"
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("parallel_node_a_1", parallel_node_a_1)
builder.add_node("parallel_node_a_2", parallel_node_a_2)
builder.add_node("node_b", node_b)
builder.add_edge(START, "parallel_node_a_1")
builder.add_edge(START, "parallel_node_a_2")
builder.add_edge(["parallel_node_a_1", "parallel_node_a_2"], "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()

for chunk in graph.stream(
    {"initial_state": "初始狀態"},
    stream_mode=["tasks"]
):
    print(chunk)
```

**執行結果如下**

```json
(
    'tasks',
    {
        'id': '0b0c1e51-456f-d37c-346c-2109d78f8c2a',
        'name': 'parallel_node_a_1',
        'input': {
            'initial_state': '初始狀態'
        },
        'triggers': (
            'branch:to:parallel_node_a_1',
        )
    }
)

(
    'tasks',
    {
        'id': '018ab5c2-0a5a-9094-8876-05668d3f27e0',
        'name': 'parallel_node_a_2',
        'input': {
            'initial_state': '初始狀態'
        },
        'triggers': (
            'branch:to:parallel_node_a_2',
        )
    }
)

(
    'tasks',
    {
        'id': '0b0c1e51-456f-d37c-346c-2109d78f8c2a',
        'name': 'parallel_node_a_1',
        'error': None,
        'result': {
            'parallel_node_a_1': '並行節點A-1的輸出'
        },
        'interrupts': []
    }
)

(
    'tasks',
    {
        'id': '018ab5c2-0a5a-9094-8876-05668d3f27e0',
        'name': 'parallel_node_a_2',
        'error': None,
        'result': {
            'parallel_node_a_2': '並行節點A-2的輸出'
        },
        'interrupts': []
    }
)

(
    'tasks',
    {
        'id': '6ebeabdb-1735-2cab-ca3e-ea2fa67be0ff',
        'name': 'node_b',
        'input': {
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出'
        },
        'triggers': (
            'branch:to:node_b',
            'join:parallel_node_a_1+parallel_node_a_2:node_b'
        )
    }
)

(
    'tasks',
    {
        'id': '6ebeabdb-1735-2cab-ca3e-ea2fa67be0ff',
        'name': 'node_b',
        'error': None,
        'result': {
            'node_b_output': '節點B的輸出'
        },
        'interrupts': []
    }
)
```

**任務 `chunk` 分為兩類**：

| 事件型別 | 產生時機 | 關鍵欄位 |
|:---|:---|:---|
| **任務開始事件** | 任務準備完畢，尚未執行 | `input`（任務輸入）、`triggers`（觸發通道） |
| **任務結果事件** | 任務執行完成/失敗/中斷後 | `error`（異常，`None`=正常）、`result`、`interrupts` |

並行任務時：所有**開始事件**（第一階段）全部輸出後，才出現**結果事件**（第二階段）。

#### 11.2.2.6. `debug`

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from langgraph.types import interrupt, Command

class OverAllState(TypedDict):
    initial_state: str
    parallel_node_a_1: str
    parallel_node_a_2: str
    node_b_output: str

def parallel_node_a_1(state: OverAllState) -> OverAllState:
    return {
        "parallel_node_a_1": "並行節點A-1的輸出"
    }

def parallel_node_a_2(state: OverAllState) -> OverAllState:
    return {
        "parallel_node_a_2": "並行節點A-2的輸出"
    }

def node_b(state: OverAllState) -> OverAllState:
    interrupt("hello")
    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("parallel_node_a_1", parallel_node_a_1)
builder.add_node("parallel_node_a_2", parallel_node_a_2)
builder.add_node("node_b", node_b)
builder.add_edge(START, "parallel_node_a_1")
builder.add_edge(START, "parallel_node_a_2")
builder.add_edge(["parallel_node_a_1", "parallel_node_a_2"], "node_b")
builder.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "123"}}
for chunk in graph.stream(
    {"initial_state": "初始狀態"},
    stream_mode=["debug"],
    config=config
):
    print(chunk)

print('=' * 30, '-> 中斷前後分界線 <-', '=' * 30)

for chunk in graph.stream(
    Command(resume=""),
    stream_mode=["debug"],
    config=config
):
    print(chunk)
```

**執行結果如下**

```json
(
    'debug',
    {
        'step': -1,
        'timestamp': '2026-06-23T06:02:59.369405+00:00',
        'type': 'checkpoint',
        'payload': {
            'config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbe6-68b4-bfff-30257767db2f'
                }
            },
            'parent_config': None,
            'values': {},
            'metadata': {
                'source': 'input',
                'step': -1,
                'parents': {}
            },
            'next': [
                '__start__'
            ],
            'tasks': [
                {
                    'id': '3a25e32c-3a9a-a6fa-3c77-e958d2cf0021',
                    'name': '__start__',
                    'interrupts': (),
                    'state': None
                }
            ]
        }
    }
)

(
    'debug',
    {
        'step': 0,
        'timestamp': '2026-06-23T06:02:59.371035+00:00',
        'type': 'checkpoint',
        'payload': {
            'config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbe9-63f9-8000-bc529e935a70'
                }
            },
            'parent_config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbe6-68b4-bfff-30257767db2f'
                }
            },
            'values': {
                'initial_state': '初始狀態'
            },
            'metadata': {
                'source': 'loop',
                'step': 0,
                'parents': {}
            },
            'next': [
                'parallel_node_a_1',
                'parallel_node_a_2'
            ],
            'tasks': [
                {
                    'id': '8f4954b8-e096-ed44-fd3b-b5741b66ce14',
                    'name': 'parallel_node_a_1',
                    'interrupts': (),
                    'state': None
                },
                {
                    'id': '33b02562-5b8b-c072-3dd4-d939f02f3835',
                    'name': 'parallel_node_a_2',
                    'interrupts': (),
                    'state': None
                }
            ]
        }
    }
)

(
    'debug',
    {
        'step': 1,
        'timestamp': '2026-06-23T06:02:59.371050+00:00',
        'type': 'task',
        'payload': {
            'id': '8f4954b8-e096-ed44-fd3b-b5741b66ce14',
            'name': 'parallel_node_a_1',
            'input': {
                'initial_state': '初始狀態'
            },
            'triggers': (
                'branch:to:parallel_node_a_1',
            )
        }
    }
)

(
    'debug',
    {
        'step': 1,
        'timestamp': '2026-06-23T06:02:59.371054+00:00',
        'type': 'task',
        'payload': {
            'id': '33b02562-5b8b-c072-3dd4-d939f02f3835',
            'name': 'parallel_node_a_2',
            'input': {
                'initial_state': '初始狀態'
            },
            'triggers': (
                'branch:to:parallel_node_a_2',
            )
        }
    }
)

(
    'debug',
    {
        'step': 1,
        'timestamp': '2026-06-23T06:02:59.371811+00:00',
        'type': 'task_result',
        'payload': {
            'id': '8f4954b8-e096-ed44-fd3b-b5741b66ce14',
            'name': 'parallel_node_a_1',
            'error': None,
            'result': {
                'parallel_node_a_1': '並行節點A-1的輸出'
            },
            'interrupts': []
        }
    }
)

(
    'debug',
    {
        'step': 1,
        'timestamp': '2026-06-23T06:02:59.371861+00:00',
        'type': 'task_result',
        'payload': {
            'id': '33b02562-5b8b-c072-3dd4-d939f02f3835',
            'name': 'parallel_node_a_2',
            'error': None,
            'result': {
                'parallel_node_a_2': '並行節點A-2的輸出'
            },
            'interrupts': []
        }
    }
)

(
    'debug',
    {
        'step': 1,
        'timestamp': '2026-06-23T06:02:59.372140+00:00',
        'type': 'checkpoint',
        'payload': {
            'config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbee-6f65-8001-4e724c2acb07'
                }
            },
            'parent_config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbe9-63f9-8000-bc529e935a70'
                }
            },
            'values': {
                'initial_state': '初始狀態',
                'parallel_node_a_1': '並行節點A-1的輸出',
                'parallel_node_a_2': '並行節點A-2的輸出'
            },
            'metadata': {
                'source': 'loop',
                'step': 1,
                'parents': {}
            },
            'next': [
                'node_b'
            ],
            'tasks': [
                {
                    'id': 'e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
                    'name': 'node_b',
                    'interrupts': (),
                    'state': None
                }
            ]
        }
    }
)

(
    'debug',
    {
        'step': 2,
        'timestamp': '2026-06-23T06:02:59.372150+00:00',
        'type': 'task',
        'payload': {
            'id': 'e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
            'name': 'node_b',
            'input': {
                'initial_state': '初始狀態',
                'parallel_node_a_1': '並行節點A-1的輸出',
                'parallel_node_a_2': '並行節點A-2的輸出'
            },
            'triggers': (
                'branch:to:node_b',
                'join:parallel_node_a_1+parallel_node_a_2:node_b'
            )
        }
    }
)

(
    'debug',
    {
        'step': 2,
        'timestamp': '2026-06-23T06:02:59.372332+00:00',
        'type': 'task_result',
        'payload': {
            'id': 'e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
            'name': 'node_b',
            'error': None,
            'result': {},
            'interrupts': [
                {
                    'value': 'hello',
                    'id': 'b195d3f05c81aac2aab438899fe67823'
                }
            ]
        }
    }
)

============================== -> 中斷前後分界線 <- ==============================

(
    'debug',
    {
        'step': 1,
        'timestamp': '2026-06-23T06:02:59.373847+00:00',
        'type': 'checkpoint',
        'payload': {
            'config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbee-6f65-8001-4e724c2acb07'
                }
            },
            'parent_config': {
                'configurable': {
                    'thread_id': '123',
                    'checkpoint_ns': '',
                    'checkpoint_id': '1f16ec92-fbe9-63f9-8000-bc529e935a70'
                }
            },
            'values': {
                'initial_state': '初始狀態',
                'parallel_node_a_1': '並行節點A-1的輸出',
                'parallel_node_a_2': '並行節點A-2的輸出'
            },
            'metadata': {
                'source': 'loop',
                'step': 1,
                'parents': {}
            },
            'next': [
                'node_b'
            ],
            'tasks': [
                {
                    'id': 'e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
                    'name': 'node_b',
                    'interrupts': (
                        {
                            'value': 'hello',
                            'id': 'b195d3f05c81aac2aab438899fe67823'
                        },
                    ),
                    'state': None
                }
            ]
        }
    }
)

(
    'debug',
    {
        'step': 2,
        'timestamp': '2026-06-23T06:02:59.373864+00:00',
        'type': 'task',
        'payload': {
            'id': 'e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
            'name': 'node_b',
            'input': {
                'initial_state': '初始狀態',
                'parallel_node_a_1': '並行節點A-1的輸出',
                'parallel_node_a_2': '並行節點A-2的輸出'
            },
            'triggers': (
                'branch:to:node_b',
                'join:parallel_node_a_1+parallel_node_a_2:node_b'
            )
        }
    }
)

(
    'debug',
    {
        'step': 2,
        'timestamp': '2026-06-23T06:02:59.374037+00:00',
        'type': 'task_result',
        'payload': {
            'id': 'e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
            'name': 'node_b',
            'error': None,
            'result': {
                'node_b_output': '節點B的輸出'
            },
            'interrupts': []
        }
    }
)

(
    'debug',
    {
        'step': 2,
        'timestamp': '2026-06-23T06:02:59.374356+00:00',
        'type': 'checkpoint',
        'payload': {
            'config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbf3-6ffe-8002-32361c07b81c'
                }
            },
            'parent_config': {
                'configurable': {
                    'checkpoint_ns': '',
                    'thread_id': '123',
                    'checkpoint_id': '1f16ec92-fbee-6f65-8001-4e724c2acb07'
                }
            },
            'values': {
                'initial_state': '初始狀態',
                'parallel_node_a_1': '並行節點A-1的輸出',
                'parallel_node_a_2': '並行節點A-2的輸出',
                'node_b_output': '節點B的輸出'
            },
            'metadata': {
                'source': 'loop',
                'step': 2,
                'parents': {}
            },
            'next': [],
            'tasks': []
        }
    }
)
```

**檢視歷史檢查點**

```python
list(graph.get_state_history(config=config))
```

**結果如下**

```json
[
    StateSnapshot(
        values={
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出',
            'node_b_output': '節點B的輸出'
        },
        next=(),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16ec92-fbf3-6ffe-8002-32361c07b81c'
            }
        },
        metadata={
            'source': 'loop',
            'step': 2,
            'parents': {}
        },
        created_at='2026-06-23T06:02:59.374073+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16ec92-fbee-6f65-8001-4e724c2acb07'
            }
        },
        tasks=(),
        interrupts=()
    ),

    StateSnapshot(
        values={
            'initial_state': '初始狀態',
            'parallel_node_a_1': '並行節點A-1的輸出',
            'parallel_node_a_2': '並行節點A-2的輸出'
        },
        next=(
            'node_b',
        ),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16ec92-fbee-6f65-8001-4e724c2acb07'
            }
        },
        metadata={
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        created_at='2026-06-23T06:02:59.372008+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16ec92-fbe9-63f9-8000-bc529e935a70'
            }
        },
        tasks=(
            PregelTask(
                id='e7d4c64e-8ab7-99ec-4031-170fd0122ed7',
                name='node_b',
                path=(
                    '__pregel_pull',
                    'node_b'
                ),
                error=None,
                interrupts=(
                    Interrupt(
                        value='hello',
                        id='b195d3f05c81aac2aab438899fe67823'
                    ),
                ),
                state=None,
                result={
                    'node_b_output': '節點B的輸出'
                }
            ),
        ),
        interrupts=(
            Interrupt(
                value='hello',
                id='b195d3f05c81aac2aab438899fe67823'
            ),
        )
    ),

    StateSnapshot(
        values={
            'initial_state': '初始狀態'
        },
        next=(
            'parallel_node_a_1',
            'parallel_node_a_2'
        ),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16ec92-fbe9-63f9-8000-bc529e935a70'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-23T06:02:59.369665+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16ec92-fbe6-68b4-bfff-30257767db2f'
            }
        },
        tasks=(
            PregelTask(
                id='8f4954b8-e096-ed44-fd3b-b5741b66ce14',
                name='parallel_node_a_1',
                path=(
                    '__pregel_pull',
                    'parallel_node_a_1'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'parallel_node_a_1': '並行節點A-1的輸出'
                }
            ),
            PregelTask(
                id='33b02562-5b8b-c072-3dd4-d939f02f3835',
                name='parallel_node_a_2',
                path=(
                    '__pregel_pull',
                    'parallel_node_a_2'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'parallel_node_a_2': '並行節點A-2的輸出'
                }
            )
        ),
        interrupts=()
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
                'checkpoint_id': '1f16ec92-fbe6-68b4-bfff-30257767db2f'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-23T06:02:59.368563+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='3a25e32c-3a9a-a6fa-3c77-e958d2cf0021',
                name='__start__',
                path=(
                    '__pregel_pull',
                    '__start__'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'initial_state': '初始狀態'
                }
            ),
        ),
        interrupts=()
    )
]
```

**`debug` 模式 = `checkpoints` + `tasks` 的統一封裝**，外層增加除錯欄位：

| 欄位 | 含義 |
|:---|:---|
| `step` | 超步編號 |
| `timestamp` | chunk 生成時間 |
| `type` | `checkpoint` / `task` / `task_result` |
| `payload` | 對應模式下 chunk 的原始內容 |

**chunk 輸出順序**：每個超步第一階段按 `準備任務 → 檢查點日誌 → 任務日誌` 的順序生成，因此任務 chunk 位於前後兩個超步的檢查點 chunk 之間。中斷恢復時對應超步會重新執行，任務 chunk 會再次生成。

   具體來說，**`step=2`** 的超步發生了中斷，恢復執行時，**`step=2`** 會重新執行，其第一階段會再次準備任務，並生成這一階段的所有任務 **`chunk`**。

#### 11.2.2.7. `custom`

**`custom`** 模式允許**節點或工具**主動寫出自定義資料，呼叫方透過 **`stream/astream`** 消費這些資料。

它適合輸出進度、階段說明、外部 API 的增量結果等非狀態資料。

##### 11.2.2.7.1. 節點中寫出內容

節點中寫出內容透過 **`Runtime`** 例項的 **`stream_writer`**（也可透過 `get_stream_writer()` 獲取，二者等效）。當 `stream_mode` 包含 `custom` 時，底層會定義 `stream_writer` 並注入 `Runtime`，相關原始碼：

**定義 `stream_writer`**

```python
if "custom" in stream_modes:

    def stream_writer(c: Any) -> None:
        stream.put(
            (
                tuple(
                    get_config()[CONF][CONFIG_KEY_CHECKPOINT_NS].split(
                        NS_SEP
                    )[:-1]
                ),
                "custom",
                c,
            )
        )
```

建立 **`Runtime`** 例項

```python
runtime = Runtime(
    context=_coerce_context(self.context_schema, context),
    store=store,
    stream_writer=stream_writer,
    previous=None,
)
```

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime

class OverAllState(TypedDict):
    initial_state: str
    node_a_output: str
    node_b_output: str

def node_a(state: OverAllState, runtime: Runtime) -> OverAllState:
    stream_writer = runtime.stream_writer
    stream_writer("節點 A 正在執行...")

    return {
        "node_a_output": "節點A的輸出"
    }

def node_b(state: OverAllState, runtime: Runtime) -> OverAllState:
    stream_writer = runtime.stream_writer
    stream_writer("節點 B 正在執行...")

    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()
for chunk in graph.stream(
    {"initial_state": "初始狀態"},
    stream_mode=["custom"],
):
    print(chunk)
```

**執行結果如下**

```json
('custom', '節點 A 正在執行...')
('custom', '節點 B 正在執行...')
```

##### 11.2.2.7.2. 工具中寫出內容

工具中寫出內容透過 **`ToolRuntime`** 例項的 **`stream_writer`**，用法與節點中一致。

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt.tool_node import ToolNode, ToolRuntime
from langgraph.runtime import Runtime
from langchain.tools import tool

from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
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

@tool(parse_docstring=True)
def get_weather(city: str, runtime: ToolRuntime) -> str:
    """
    根據城市查詢當日天氣

    Args:
        city: 城市名稱
    """
    stream_writer = runtime.stream_writer
    stream_writer(f"正在查詢 {city} 今天的天氣...")
    return f"{city} 今天天氣不錯"

tools = [get_weather]
model_with_tools = model.bind_tools(tools=tools)

def llm_node(state: MessagesState, runtime: Runtime) -> MessagesState:
    messages = state["messages"]
    response = model_with_tools.invoke(messages)

    stream_writer = runtime.stream_writer
    stream_writer("正在執行 llm_node...")

    return {
        "messages": [response]
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tool_node"
    return END

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", ToolNode(tools=tools))
builder.add_edge(START, "llm_node")
builder.add_conditional_edges("llm_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "llm_node")

graph = builder.compile()

for chunk in graph.stream(
    {"messages": [HumanMessage("今天北京天氣如何？")]},
    stream_mode=["custom"]
):
    print(chunk)
```

**執行結果如下**

```json
('custom', '正在執行 llm_node...')
('custom', '正在查詢 北京 今天的天氣...')
('custom', '正在執行 llm_node...')
```

### 11.2.3. 底層機制

以 **`LangGraph 1.1.2`** 的 **`stream()`** 為例，流式處理分為三個階段：

| 階段 | 說明 |
|:---|:---|
| **建立佇列** | `stream()` 呼叫 `SyncQueue()` 建立 FIFO 佇列，接收執行時寫入的 chunk |
| **生產** | 根據 `stream_mode`，在執行時的不同階段將原始資料寫入佇列 |
| **消費** | 在兩處呼叫 `_output()` 函式，按 FIFO 從佇列取出資料 `yield` 給呼叫者：① `runner.tick()` 交還控制權時；② 超步迴圈結束後清空收尾 |

對 **`messages`** 和 **`custom`** 等需及時輸出的模式，框架啟用**等待器**，佇列有新資料時立即交還控制權。

## 11.3. `astream_events`

**`astream_events`** 用於非同步獲取圖執行過程中產生的 **`Runnable` 標準事件**。它關注的是可執行元件的生命週期、父子呼叫關係、輸入輸出和後設資料，而不是單純返回圖狀態。

**`Runnable`介面**

**`Runnable`** 是 `LangChain` 與 `LangGraph` 生態的統一可執行物件協議（`langchain_core.runnables`），統一了模型、工具、Agent、節點和編譯圖等元件的呼叫方式。

| 方法 | 說明 |
|:---|:---|
| `invoke()` / `ainvoke()` | 同步/非同步呼叫 |
| `stream()` / `astream()` | 同步/非同步流式執行 |
| `astream_events()` | 非同步獲取標準事件 |
| `batch()` | 批次執行 |

常見 `Runnable` 元件：`CompiledStateGraph`、`PromptTemplate`、`ChatModel`、`Tool`、`Retriever`、`RunnableSequence`。

**`Runnable`事件**

**`Runnable`** 執行過程會被框架轉換為標準化事件，遵循 `on_<type>_<phase>` 命名規則：

| 階段 | 事件字尾 | 含義 |
|:---|:---|:---|
| 開始 | `_start` | 元件開始執行 |
| 中間 | `_stream` | 產生中間結果 |
| 結束 | `_end` | 元件執行結束 |

型別（`<type>`）可為 `chain`、`chat_model`、`llm`、`tool`、`retriever`、`prompt` 等。並非所有型別都有三種事件——例如工具通常只有 `on_tool_start` 和 `on_tool_end`。

實際執行拿到的 **`Runnable` 事件** 示例如下

```json
{
    'event': 'on_chain_start',
    'data': {
        'input': {
            'initial_state': '初始狀態'
        }
    },
    'name': 'LangGraph',
    'tags': [],
    'run_id': '019eeedd-9dfd-7400-b465-6b95f7292333',
    'metadata': {},
    'parent_ids': []
}
```

### 11.3.1. `astream_events`的版本

從 **`LangGraph 1.2.0`** 開始，**`astream_events`** 支援三個版本：

| 版本 | 基礎 | 特點 | 入口 |
|:---|:---|:---|:---|
| **`v1`** | `Runnable` 標準事件 | `parent_ids` 始終為空列表 | `astream_events(version="v1")` |
| **`v2`**（預設） | `Runnable` 標準事件 | `parent_ids` 可表達完整父級執行鏈，改進父子呼叫關係 | `astream_events(version="v2")` |
| **`v3`** | `Pregel` 原始流（= `stream/astream` 底層） | 全新協議，透過型別化投影消費（見下表），獨立於 v1/v2 | `astream_events(version="v3")` / `stream_events(version="v3")` |

**`v3`** 從底層 `stream/astream` 獲取 `Pregel` 原始流資料，經事件路由器與 `StreamTransformer` 生成型別化投影。投影之間可獨立/併發消費：

| 投影                     | 用法                         |
| :----------------------- | :--------------------------- |
| **`stream`**             | 遍歷每個協議事件             |
| **`stream.messages`**    | 流式傳輸聊天模型的訊息。     |
| **`stream.values`**      | 流式傳輸狀態快照             |
| **`stream.output`**      | 等待計算圖的最終輸出         |
| **`stream.subgraphs`**   | 觀測子圖的執行               |
| **`stream.interrupts`**  | 觀測 **`HITL`** 的中斷資訊   |
| **`stream.interrupted`** | 檢查執行是否因人工輸入而中斷 |
| **`stream.extensions`**  | 消費自定義流的投影           |

不同投影之間可以獨立或併發消費，讀取 **`stream.messages`** 不會消耗 **`stream.values`** 、 **`stream.subgraphs`** 或 **`stream.output`** 所需的事件。

`Pregel` 流即 `stream/astream` 的底層支援，上文 7 種 `stream_mode` 分別對應其中的 7 類流式資料。v3 並非 v1/v2 的封裝——二者資料協議和內部管線獨立，但共享同一組公開 API 入口和底層圖執行時。

![image-20260623180949275](images/image-20260623180949275.png)

當前版本（**`LangGraph 1.1.2`**）僅支援 `astream_events` 的 **`v1/v2`**，預設版本為 **`v2`**。

### 11.3.2. `astream_events`的用法

事件流不是我們研究的重點，此處僅提供最簡示例。

**示例如下**

底層也會呼叫 **`astream`** 來真正觸發計算圖的執行。

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class OverAllState(TypedDict):
    initial_state: str
    node_a_output: str
    node_b_output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "node_a_output": "節點A的輸出"
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "node_b_output": "節點B的輸出"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()
async for chunk in graph.astream_events(
    {"initial_state": "初始狀態"},
    version="v2"
):
    print(chunk)
```

**執行結果如下**

```python
{
    'event': 'on_chain_start',
    'data': {
        'input': {
            'initial_state': '初始狀態'
        }
    },
    'name': 'LangGraph',
    'tags': [],
    'run_id': '019ef40f-2522-7212-9ad6-cb83c499652d',
    'metadata': {},
    'parent_ids': []
}

{
    'event': 'on_chain_start',
    'data': {
        'input': {
            'initial_state': '初始狀態'
        }
    },
    'name': 'node_a',
    'tags': [
        'graph:step:1'
    ],
    'run_id': '019ef40f-2524-7f83-9501-9248f93fd0a4',
    'metadata': {
        'langgraph_step': 1,
        'langgraph_node': 'node_a',
        'langgraph_triggers': (
            'branch:to:node_a',
        ),
        'langgraph_path': (
            '__pregel_pull',
            'node_a'
        ),
        'langgraph_checkpoint_ns': 'node_a:9a47e3e1-ccab-85cc-f837-f3c986bafd1f'
    },
    'parent_ids': [
        '019ef40f-2522-7212-9ad6-cb83c499652d'
    ]
}

{
    'event': 'on_chain_stream',
    'run_id': '019ef40f-2524-7f83-9501-9248f93fd0a4',
    'name': 'node_a',
    'tags': [
        'graph:step:1'
    ],
    'metadata': {
        'langgraph_step': 1,
        'langgraph_node': 'node_a',
        'langgraph_triggers': (
            'branch:to:node_a',
        ),
        'langgraph_path': (
            '__pregel_pull',
            'node_a'
        ),
        'langgraph_checkpoint_ns': 'node_a:9a47e3e1-ccab-85cc-f837-f3c986bafd1f'
    },
    'data': {
        'chunk': {
            'node_a_output': '節點A的輸出'
        }
    },
    'parent_ids': [
        '019ef40f-2522-7212-9ad6-cb83c499652d'
    ]
}

{
    'event': 'on_chain_end',
    'data': {
        'output': {
            'node_a_output': '節點A的輸出'
        },
        'input': {
            'initial_state': '初始狀態'
        }
    },
    'run_id': '019ef40f-2524-7f83-9501-9248f93fd0a4',
    'name': 'node_a',
    'tags': [
        'graph:step:1'
    ],
    'metadata': {
        'langgraph_step': 1,
        'langgraph_node': 'node_a',
        'langgraph_triggers': (
            'branch:to:node_a',
        ),
        'langgraph_path': (
            '__pregel_pull',
            'node_a'
        ),
        'langgraph_checkpoint_ns': 'node_a:9a47e3e1-ccab-85cc-f837-f3c986bafd1f'
    },
    'parent_ids': [
        '019ef40f-2522-7212-9ad6-cb83c499652d'
    ]
}

{
    'event': 'on_chain_stream',
    'run_id': '019ef40f-2522-7212-9ad6-cb83c499652d',
    'name': 'LangGraph',
    'tags': [],
    'metadata': {},
    'data': {
        'chunk': {
            'node_a': {
                'node_a_output': '節點A的輸出'
            }
        }
    },
    'parent_ids': []
}

{
    'event': 'on_chain_start',
    'data': {
        'input': {
            'initial_state': '初始狀態',
            'node_a_output': '節點A的輸出'
        }
    },
    'name': 'node_b',
    'tags': [
        'graph:step:2'
    ],
    'run_id': '019ef40f-2526-70a3-8ad1-04ce18598b65',
    'metadata': {
        'langgraph_step': 2,
        'langgraph_node': 'node_b',
        'langgraph_triggers': (
            'branch:to:node_b',
        ),
        'langgraph_path': (
            '__pregel_pull',
            'node_b'
        ),
        'langgraph_checkpoint_ns': 'node_b:1fc56ad3-e5a9-e2a2-4c3e-b8cffec34d9c'
    },
    'parent_ids': [
        '019ef40f-2522-7212-9ad6-cb83c499652d'
    ]
}

{
    'event': 'on_chain_stream',
    'run_id': '019ef40f-2526-70a3-8ad1-04ce18598b65',
    'name': 'node_b',
    'tags': [
        'graph:step:2'
    ],
    'metadata': {
        'langgraph_step': 2,
        'langgraph_node': 'node_b',
        'langgraph_triggers': (
            'branch:to:node_b',
        ),
        'langgraph_path': (
            '__pregel_pull',
            'node_b'
        ),
        'langgraph_checkpoint_ns': 'node_b:1fc56ad3-e5a9-e2a2-4c3e-b8cffec34d9c'
    },
    'data': {
        'chunk': {
            'node_b_output': '節點B的輸出'
        }
    },
    'parent_ids': [
        '019ef40f-2522-7212-9ad6-cb83c499652d'
    ]
}

{
    'event': 'on_chain_end',
    'data': {
        'output': {
            'node_b_output': '節點B的輸出'
        },
        'input': {
            'initial_state': '初始狀態',
            'node_a_output': '節點A的輸出'
        }
    },
    'run_id': '019ef40f-2526-70a3-8ad1-04ce18598b65',
    'name': 'node_b',
    'tags': [
        'graph:step:2'
    ],
    'metadata': {
        'langgraph_step': 2,
        'langgraph_node': 'node_b',
        'langgraph_triggers': (
            'branch:to:node_b',
        ),
        'langgraph_path': (
            '__pregel_pull',
            'node_b'
        ),
        'langgraph_checkpoint_ns': 'node_b:1fc56ad3-e5a9-e2a2-4c3e-b8cffec34d9c'
    },
    'parent_ids': [
        '019ef40f-2522-7212-9ad6-cb83c499652d'
    ]
}

{
    'event': 'on_chain_stream',
    'run_id': '019ef40f-2522-7212-9ad6-cb83c499652d',
    'name': 'LangGraph',
    'tags': [],
    'metadata': {},
    'data': {
        'chunk': {
            'node_b': {
                'node_b_output': '節點B的輸出'
            }
        }
    },
    'parent_ids': []
}

{
    'event': 'on_chain_end',
    'data': {
        'output': {
            'initial_state': '初始狀態',
            'node_a_output': '節點A的輸出',
            'node_b_output': '節點B的輸出'
        }
    },
    'run_id': '019ef40f-2522-7212-9ad6-cb83c499652d',
    'name': 'LangGraph',
    'tags': [],
    'metadata': {},
    'parent_ids': []
}
```

**事件分類**：縱向按生命週期分為 `on_xxx_start`（開始）、`on_xxx_stream`（中間結果）、`on_xxx_end`（結束）；橫向按 `Runnable` 型別分為以下事件：

| 元件型別 | 事件字首 | name 示例 |
|:---|:---|:---|
| 模型 | `on_chat_model_*` / `on_llm_*` | `'[model name]'` |
| 工具 | `on_tool_*`（僅 start/end） | `'some_tool'` |
| 檢索器 | `on_retriever_*` | `'[retriever name]'` |
| 提示詞模板 | `on_prompt_*` | `'[template_name]'` |
| 通用（含編譯圖、普通節點） | `on_chain_*` | `'format_docs'` 等 |

**關鍵欄位**：

| 欄位 | 含義 |
|:---|:---|
| `event` | 事件型別 |
| `run_id` | 當前 Runnable 執行例項的唯一 ID |
| `name` | 執行例項名稱 |
| `metadata` | 執行相關後設資料 |
| `data` | 事件輸入/輸出/中間結果 |
| `parent_ids` | 從根執行例項到父執行例項的 ID 鏈（最外層 LangGraph 為空，子節點包含父 run_id） |

# 12. 子圖

狀態圖節點中呼叫另外的狀態圖或直接將另外的狀態圖作為其節點則後者為子圖。

**注意：**

為節點命名時特別注意避開 **`Mermaid`** 關鍵字，否則拓撲結構渲染可能失敗，常見的 **`Mermaid`** 關鍵字如下

```python
subgraph
end
graph
flowchart
classDef
```

## 12.1. 兩種子圖嵌入方式

| 方式 | 用法 | 適用場景 | 通訊方式 |
|:---|:---|:---|:---|
| **節點函式中呼叫子圖** | 在節點函式內 `subgraph.invoke()` | 父子圖狀態完全隔離 | 手動做輸入輸出對映 |
| **子圖直接作為父圖節點** | `add_node("name", compiled_subgraph)` | 父子圖共享狀態欄位 | 透過共享欄位自動通訊 |

### 12.1.1. 在節點函式中呼叫子圖

如果父圖和子圖狀態完全隔離，可以用這種方式。

#### 12.1.1.1. 用法

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 構建子圖
class SubgraphState(TypedDict):
    raw_text: str # 未清洗文字
    stripped_text: str # 去除收尾空格的文字
    punctuated_text: str # 句尾新增句號的文字

def subgraph_strip_node(state: SubgraphState) -> SubgraphState:
    raw_text = state["raw_text"]
    stripped_text = raw_text.strip()

    return {
        "stripped_text": stripped_text
    }

def subgraph_punctuate_node(state: SubgraphState) -> SubgraphState:
    stripped_text = state["stripped_text"]
    punctuated_text = stripped_text + "。"

    return {
        "punctuated_text": punctuated_text
    }

builder = StateGraph(state_schema=SubgraphState)
builder.add_node("subgraph_strip_node", subgraph_strip_node)
builder.add_node("subgraph_punctuate_node", subgraph_punctuate_node)

builder.add_edge(START, "subgraph_strip_node")
builder.add_edge("subgraph_strip_node", "subgraph_punctuate_node")
builder.add_edge("subgraph_punctuate_node", END)

subgraph = builder.compile()

# 構建父圖
class ParentState(TypedDict):
    input_text: str # 輸入的未清洗的文字
    cleaned_text: str # 清洗後的文字

def call_subgraph(state: ParentState) -> ParentState:
    input_text = state["input_text"]

    res = subgraph.invoke({"raw_text": input_text})
    cleaned_text = res["punctuated_text"]
    return {
        "cleaned_text": cleaned_text
    }

builder = StateGraph(state_schema=ParentState)
builder.add_node("call_subgraph", call_subgraph)

builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

parent_graph = builder.compile()

input_text = "   LangGraph 真有意思        "
res = parent_graph.invoke({"input_text": input_text})
cleaned_text = res["cleaned_text"]
print("=" * 30, "->   原始文字   <-", "=" * 30)
print(input_text)
print("=" * 30, "-> 清洗後的文字 <-", "=" * 30)
print(cleaned_text)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

呼叫 **`get_graph()`** 時傳遞的 **`xray=True`** 表示自動解析並遞迴獲取子圖的拓撲結構。

**執行結果如下**

```json
============================== ->   原始文字   <- ==============================
   LangGraph 真有意思        
============================== -> 清洗後的文字 <- ==============================
LangGraph 真有意思。
```

![image-20260625084145735](images/image-20260625084145735.png)

**注意：**

當前方式的子圖資訊依賴於 **`LangGraph`** 對於節點函式程式碼的解析，解析的關鍵程式碼如下

```python
res = subgraph.invoke({"raw_text": input_text})
```

這是推薦的寫法，呼叫子圖時最好不要鏈式呼叫，否則解析失敗，**`LangGraph`** 可能無法感知子圖，這不僅會導致 **`display`** 渲染時不包含子圖的拓撲結構，還會導致啟用檢查點儲存器時，無法檢視子圖檢查點快照。

**錯誤寫法示例如下**

當前案例看不到效果，下文的 **`Multi-turn`** 案例能看到差別

```python
assistant_response = subgraph.invoke(
    {"messages": messages}
)["messages"][-1].content
```

此時，**`LangGraph`** 無法感知這裡的子圖 **`subgraph`**

**正確寫法如下**

```python
subgraph_response = subgraph.invoke(
    {"messages": messages}
)

assistant_response = subgraph_response["messages"][-1].content
```

#### 12.1.1.2. 檢視子圖

在上述程式碼的基礎上執行以下程式碼

```python
list(parent_graph.get_subgraphs())
```

**結果如下**

```python
[('call_subgraph',
  <langgraph.graph.state.CompiledStateGraph at 0x19bd9e84ec0>)]
```

### 12.1.2. 子圖直接作為父圖的節點

#### 12.1.2.1. 用法

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 定義全域共享狀態
class OverAllState(TypedDict):
    raw_text: str # 未清洗文字
    cleaned_text: str # 清洗後的文字

# 構建子圖
def subgraph_strip_node(state: OverAllState) -> OverAllState:
    raw_text = state["raw_text"]
    stripped_text = raw_text.strip()

    return {
        "cleaned_text": stripped_text
    }

def subgraph_punctuate_node(state: OverAllState) -> OverAllState:
    cleaned_text = state["cleaned_text"]
    punctuated_text = cleaned_text + "。"

    return {
        "cleaned_text": punctuated_text
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("subgraph_strip_node", subgraph_strip_node)
builder.add_node("subgraph_punctuate_node", subgraph_punctuate_node)

builder.add_edge(START, "subgraph_strip_node")
builder.add_edge("subgraph_strip_node", "subgraph_punctuate_node")
builder.add_edge("subgraph_punctuate_node", END)

subgraph = builder.compile()

# 構建父圖
builder = StateGraph(state_schema=OverAllState)
builder.add_node("subgraph_node", subgraph)

builder.add_edge(START, "subgraph_node")
builder.add_edge("subgraph_node", END)

parent_graph = builder.compile()

raw_text = "   LangGraph 真有意思        "
res = parent_graph.invoke({"raw_text": raw_text})
cleaned_text = res["cleaned_text"]
print("=" * 30, "->   原始文字   <-", "=" * 30)
print(raw_text)
print("=" * 30, "-> 清洗後的文字 <-", "=" * 30)
print(cleaned_text)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```json
============================== ->   原始文字   <- ==============================
   LangGraph 真有意思        
============================== -> 清洗後的文字 <- ==============================
LangGraph 真有意思。
```

![image-20260625085408914](images/image-20260625085408914.png)

#### 12.1.2.2. 檢視子圖

**示例如下**

```python
list(parent_graph.get_subgraphs())
```

**執行結果如下**

```python
[('subgraph_node',
  <langgraph.graph.state.CompiledStateGraph at 0x297c50a2520>)]
```

## 12.2. 子圖持久化

### 12.2.1. 檢視子圖檢查點快照

本節測試都依賴於以下示例

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

# 構建子圖
class SubgraphState(TypedDict):
    raw_text: str # 未清洗文字
    stripped_text: str # 去除收尾空格的文字
    punctuated_text: str # 句尾新增句號的文字

def subgraph_strip_node(state: SubgraphState) -> SubgraphState:
    raw_text = state["raw_text"]
    stripped_text = raw_text.strip()

    return {
        "stripped_text": stripped_text
    }

def subgraph_punctuate_node(state: SubgraphState) -> SubgraphState:
    stripped_text = state["stripped_text"]
    punctuated_text = stripped_text + "。"

    return {
        "punctuated_text": punctuated_text
    }

builder = StateGraph(state_schema=SubgraphState)
builder.add_node("subgraph_strip_node", subgraph_strip_node)
builder.add_node("subgraph_punctuate_node", subgraph_punctuate_node)

builder.add_edge(START, "subgraph_strip_node")
builder.add_edge("subgraph_strip_node", "subgraph_punctuate_node")
builder.add_edge("subgraph_punctuate_node", END)

subgraph = builder.compile()

# 構建父圖
class ParentState(TypedDict):
    input_text: str # 輸入的未清洗的文字
    cleaned_text: str # 清洗後的文字

def call_subgraph(state: ParentState) -> ParentState:
    input_text = state["input_text"]

    res = subgraph.invoke({"raw_text": input_text})
    cleaned_text = res["punctuated_text"]
    return {
        "cleaned_text": cleaned_text
    }

builder = StateGraph(state_schema=ParentState)
builder.add_node("call_subgraph", call_subgraph)

builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer=InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

input_text = "   LangGraph 真有意思        "
config={"configurable": {"thread_id": "observe_checkpoint_1"}}
res = parent_graph.invoke(
    {"input_text": input_text},
    config=config
)
cleaned_text = res["cleaned_text"]
print("=" * 30, "->   原始文字   <-", "=" * 30)
print(input_text)
print("=" * 30, "-> 清洗後的文字 <-", "=" * 30)
print(cleaned_text)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
============================== ->   原始文字   <- ==============================
   LangGraph 真有意思        
============================== -> 清洗後的文字 <- ==============================
LangGraph 真有意思。
```

![image-20260625085620495](images/image-20260625085620495.png)

#### 12.2.1.1. 在父圖檢查點快照中檢視子圖資訊

**獲取父圖歷史檢查點列表**

```python
histories = list(parent_graph.get_state_history(config=config))
histories
```

**結果如下**

```python
[
    StateSnapshot(
        values={
            'input_text': '   LangGraph 真有意思        ',
            'cleaned_text': 'LangGraph 真有意思。'
        },
        next=(),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16fd86-3406-6072-8001-1e8b9691a9cf'
            }
        },
        metadata={
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        created_at='2026-06-24T14:24:19.397838+00:00',
        parent_config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16fd86-33fb-6847-8000-8914ff1be716'
            }
        },
        tasks=(),
        interrupts=()
    ),
    StateSnapshot(
        values={
            'input_text': '   LangGraph 真有意思        '
        },
        next=(
            'call_subgraph',
        ),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16fd86-33fb-6847-8000-8914ff1be716'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-24T14:24:19.393533+00:00',
        parent_config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16fd86-33fa-61a4-bfff-538c9fb00687'
            }
        },
        tasks=(
            PregelTask(
                id='9923d4be-9845-576d-785f-5b1d6da9a94f',
                name='call_subgraph',
                path=(
                    '__pregel_pull',
                    'call_subgraph'
                ),
                error=None,
                interrupts=(),
                state={
                    'configurable': {
                        'thread_id': 'observe_checkpoint_1',
                        'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f'
                    }
                },
                result={
                    'cleaned_text': 'LangGraph 真有意思。'
                }
            ),
        ),
        interrupts=()
    ),
    StateSnapshot(
        values={},
        next=(
            '__start__',
        ),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': '',
                'checkpoint_id': '1f16fd86-33fa-61a4-bfff-538c9fb00687'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-24T14:24:19.392958+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='1b333b41-1e2d-1770-8dab-a09a47002aef',
                name='__start__',
                path=(
                    '__pregel_pull',
                    '__start__'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'input_text': '   LangGraph 真有意思        '
                }
            ),
        ),
        interrupts=()
    )
]
```

可以看到，超步為 **`0`** 的快照下的 **`tasks`** 欄位下只有一個任務例項，該任務例項在編號為 **`1`** 的超步執行，其中的 **`state`** 欄位記錄了子圖檢查點的 **`thread_id`** 和 **`checkpoint_ns`**，如下所示：

```python
state={
    'configurable': {
        'thread_id': 'observe_checkpoint_1',
        'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f'
    }
}
```

- **`thread_id`**：整個執行緒的唯一 **`ID`**，和父圖一致

- **`checkpoint_ns`**：子圖名稱空間，格式為

  ```python
  <子圖所屬父圖節點名稱>:<子圖所屬父圖任務ID>
  ```

  我們在介紹 **`LangGraph`** 中提到，父圖的 **`checkpoint_ns`** 通常為空字串，在子圖巢狀系統中該欄位排上了用場：

  - 父圖的 **`checkpoint_ns`** 仍未空字串
  - 子圖的 **`checkpoint_ns`** 遵循以上格式

  當巢狀層級不止一層時，名稱空間將會透過 **`|`** 拼接，具體來說，假設拓撲結構如下：

  ```python
  父圖
  └── call_subgraph          # 呼叫子圖 A
      └── call_inner_graph   # 子圖 A 呼叫子圖 B
  ```

  那麼名稱空間為

  ```python
  父圖：
  ""
  
  子圖 A：
  call_subgraph:<task_id_1>
  
  子圖 B：
  call_subgraph:<task_id_1>|call_inner_graph:<task_id_2>
  ```

  依次類推。

#### 12.2.1.2. 在父圖檢查點快照中展開子圖最新快照

我們可以在父圖的 **`state`** 欄位中展開子圖快照，也就是將 **`state`** 欄位的值替換為子圖的最新檢查點快照

##### 12.2.1.2.1. 獲取父圖檢查點配置

超步為 **`0`** 的檢查點記錄了子圖的配置，所以我們要獲取這個快照的父圖配置，觀察檢查點快照列表可知：快照列表按照超步編號降序排列，且最小超步為 **`-1`**，取列表的倒數第二個元素即可拿到超步編號為 **`0`** 的檢查點快照。

**程式碼如下**

```python
parent_config = histories[-2].config
parent_config
```

**結果如下**

```python
{
  'configurable': {
    'thread_id': 'observe_checkpoint_1',
    'checkpoint_ns': '',
    'checkpoint_id': '1f16fd86-33fb-6847-8000-8914ff1be716'
  }
}
```

##### 12.2.1.2.2. 展開子圖快照

在呼叫 **`get_state()`** 時傳遞帶有 **`checkpoint_id`** 的父圖配置，並傳遞 **`subgraphs=True`** 即可展開子圖快照。

**示例如下**

```python
parent_graph.get_state(config=parent_config, subgraphs=True)
```

**執行結果如下**

```python
StateSnapshot(
  values={
    'input_text': '   LangGraph 真有意思        '
  },
  next=(
    'call_subgraph',
  ),
  config={
    'configurable': {
      'thread_id': 'observe_checkpoint_1',
      'checkpoint_ns': '',
      'checkpoint_id': '1f16fd86-33fb-6847-8000-8914ff1be716'
    }
  },
  metadata={
    'source': 'loop',
    'step': 0,
    'parents': {}
  },
  created_at='2026-06-24T14:24:19.393533+00:00',
  parent_config={
    'configurable': {
      'thread_id': 'observe_checkpoint_1',
      'checkpoint_ns': '',
      'checkpoint_id': '1f16fd86-33fa-61a4-bfff-538c9fb00687'
    }
  },
  tasks=(
    PregelTask(
      id='9923d4be-9845-576d-785f-5b1d6da9a94f',
      name='call_subgraph',
      path=(
        '__pregel_pull',
        'call_subgraph'
      ),
      error=None,
      interrupts=(),
      state=StateSnapshot(
        values={
          'raw_text': '   LangGraph 真有意思        ',
          'stripped_text': 'LangGraph 真有意思',
          'punctuated_text': 'LangGraph 真有意思。'
        },
        next=(),
        config={
          'configurable': {
            'thread_id': 'observe_checkpoint_1',
            'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
            'checkpoint_id': '1f16fd86-3404-640e-8002-84e2d98a88dc',
            'checkpoint_map': {
              '': '1f16fd86-33fb-6847-8000-8914ff1be716',
              'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-3404-640e-8002-84e2d98a88dc'
            }
          }
        },
        metadata={
          'source': 'loop',
          'step': 2,
          'parents': {
            '': '1f16fd86-33fb-6847-8000-8914ff1be716'
          }
        },
        created_at='2026-06-24T14:24:19.397114+00:00',
        parent_config={
          'configurable': {
            'thread_id': 'observe_checkpoint_1',
            'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
            'checkpoint_id': '1f16fd86-3401-694f-8001-2c6a2666b501',
            'checkpoint_map': {
              '': '1f16fd86-33fb-6847-8000-8914ff1be716',
              'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-3401-694f-8001-2c6a2666b501'
            }
          }
        },
        tasks=(),
        interrupts=()
      ),
      result={
        'cleaned_text': 'LangGraph 真有意思。'
      }
    ),
  ),
  interrupts=()
)
```

可以看到，**`state`** 欄位已展開為子圖的最新檢查點快照。

#### 12.2.1.3. 獲取子圖配置，檢視完整子圖檢查點列表

某些場景下，我們希望檢視完整的子圖檢查點快照列表，此時只需要將包含 **`thread_id`** 和子圖名稱空間 **`checkpoint_ns`** 的配置資訊傳遞給 **`get_state_history()`** 即可實現。

##### 12.2.1.3.1. 獲取子圖檢查點配置

**示例如下**

```python
subgraph_config = histories[-2].tasks[0].state
subgraph_config
```

**結果如下**

```python
{
  'configurable': {
    'thread_id': 'observe_checkpoint_1',
    'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f'
  }
}
```

##### 12.2.1.3.2. 檢視完整子圖檢查點快照列表

**示例如下**

```python
list(parent_graph.get_state_history(config=subgraph_config))
```

**結果如下**

```python
[
    StateSnapshot(
        values={
            'raw_text': '   LangGraph 真有意思        ',
            'stripped_text': 'LangGraph 真有意思',
            'punctuated_text': 'LangGraph 真有意思。'
        },
        next=(),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-3404-640e-8002-84e2d98a88dc',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-3404-640e-8002-84e2d98a88dc'
                }
            }
        },
        metadata={
            'source': 'loop',
            'step': 2,
            'parents': {
                '': '1f16fd86-33fb-6847-8000-8914ff1be716'
            }
        },
        created_at='2026-06-24T14:24:19.397114+00:00',
        parent_config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-3401-694f-8001-2c6a2666b501',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-3401-694f-8001-2c6a2666b501'
                }
            }
        },
        tasks=(),
        interrupts=()
    ),
    StateSnapshot(
        values={
            'raw_text': '   LangGraph 真有意思        ',
            'stripped_text': 'LangGraph 真有意思'
        },
        next=(
            'subgraph_punctuate_node',
        ),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-3401-694f-8001-2c6a2666b501',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-3401-694f-8001-2c6a2666b501'
                }
            }
        },
        metadata={
            'source': 'loop',
            'step': 1,
            'parents': {
                '': '1f16fd86-33fb-6847-8000-8914ff1be716'
            }
        },
        created_at='2026-06-24T14:24:19.396020+00:00',
        parent_config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-33ff-6ad9-8000-0fb11208046d',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-33ff-6ad9-8000-0fb11208046d'
                }
            }
        },
        tasks=(
            PregelTask(
                id='d37272d8-d167-4fb9-6e31-466a58bf91cc',
                name='subgraph_punctuate_node',
                path=(
                    '__pregel_pull',
                    'subgraph_punctuate_node'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'punctuated_text': 'LangGraph 真有意思。'
                }
            ),
        ),
        interrupts=()
    ),
    StateSnapshot(
        values={
            'raw_text': '   LangGraph 真有意思        '
        },
        next=(
            'subgraph_strip_node',
        ),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-33ff-6ad9-8000-0fb11208046d',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-33ff-6ad9-8000-0fb11208046d'
                }
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {
                '': '1f16fd86-33fb-6847-8000-8914ff1be716'
            }
        },
        created_at='2026-06-24T14:24:19.395239+00:00',
        parent_config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-33fe-685b-bfff-d0a73977e807',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-33fe-685b-bfff-d0a73977e807'
                }
            }
        },
        tasks=(
            PregelTask(
                id='9d9a1009-3212-b789-f40a-3d8f213ce4fb',
                name='subgraph_strip_node',
                path=(
                    '__pregel_pull',
                    'subgraph_strip_node'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'stripped_text': 'LangGraph 真有意思'
                }
            ),
        ),
        interrupts=()
    ),
    StateSnapshot(
        values={},
        next=(
            '__start__',
        ),
        config={
            'configurable': {
                'thread_id': 'observe_checkpoint_1',
                'checkpoint_ns': 'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f',
                'checkpoint_id': '1f16fd86-33fe-685b-bfff-d0a73977e807',
                'checkpoint_map': {
                    '': '1f16fd86-33fb-6847-8000-8914ff1be716',
                    'call_subgraph:9923d4be-9845-576d-785f-5b1d6da9a94f': '1f16fd86-33fe-685b-bfff-d0a73977e807'
                }
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {
                '': '1f16fd86-33fb-6847-8000-8914ff1be716'
            }
        },
        created_at='2026-06-24T14:24:19.394769+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='5516615f-62ca-2dc4-d41e-6a8f20a981bb',
                name='__start__',
                path=(
                    '__pregel_pull',
                    '__start__'
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'raw_text': '   LangGraph 真有意思        '
                }
            ),
        ),
        interrupts=()
    )
]
```

- 上述快照的名稱空間都不是空字串，且保持一致，全部屬於同一個子圖

- **`metadata['parents']`** 記錄了父檢查點的資訊，格式為

  **`<父檢查點名稱空間>:<父檢查點ID>`**

- **`config['configurable']['checkpoint_map']`** 記錄了父圖和當前子圖檢查點名稱空間和 **`ID`** 的對映關係，包含兩個條目，格式如下

  ```python
  <父圖檢查點名稱空間>:<父圖檢查點ID>,
  <當前子圖檢查點名稱空間>:<當前子圖檢查點ID>
  ```

### 12.2.2. 持久化策略

本節討論的持久化策略以**父圖啟用檢查點儲存器**為前提。子圖支援三種策略：

| 策略 | 編譯引數 | 檢查點儲存 | 中斷恢復 | 多輪記憶 |
|:---|:---|:---|:---|:---|
| **`Per-invocation`**（預設） | `checkpointer=None` 或省略 | ✓ | ✓ | ✗（同 thread_id 再次呼叫不載入歷史） |
| **`Per-thread`** | `checkpointer=True` | ✓ | ✓ | ✓（同 thread_id 呼叫載入歷史） |
| **`Stateless`** | `checkpointer=False` | ✗ | ✗ | ✗ |

#### 12.2.2.1. Per-invocation（default）

##### 12.2.2.1.1. 中斷

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

from loguru import logger

# 定義全域共享狀態
class OverAllState(TypedDict):
    raw_text: str # 未清洗文字
    cleaned_text: str # 清洗後的文字

# 構建子圖
def subgraph_strip_node(state: OverAllState) -> OverAllState:
    logger.info("子圖 subgraph_strip_node 節點執行了")
    raw_text = state["raw_text"]
    stripped_text = raw_text.strip()

    return {
        "cleaned_text": stripped_text
    }

def subgraph_punctuate_node(state: OverAllState) -> OverAllState:
    logger.info("子圖 subgraph_punctuate_node 節點執行了")
    cleaned_text = state["cleaned_text"]
    punctuation = interrupt("您希望在句尾新增的標點符號是？[。/，/！/？/；]")
    punctuated_text = cleaned_text + punctuation

    return {
        "cleaned_text": punctuated_text
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("subgraph_strip_node", subgraph_strip_node)
builder.add_node("subgraph_punctuate_node", subgraph_punctuate_node)

builder.add_edge(START, "subgraph_strip_node")
builder.add_edge("subgraph_strip_node", "subgraph_punctuate_node")
builder.add_edge("subgraph_punctuate_node", END)

subgraph = builder.compile()

# 構建父圖
builder = StateGraph(state_schema=OverAllState)
builder.add_node("subgraph_node", subgraph)

builder.add_edge(START, "subgraph_node")
builder.add_edge("subgraph_node", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

raw_text = "   LangGraph 真有意思        "
config = {"configurable": {"thread_id": "Per-invocation-interrupts"}}
# 首次呼叫
interrupted_res = parent_graph.invoke(
    {"raw_text": raw_text},
    config=config
)
print("=" * 30, "->   中斷資訊   <-", "=" * 30)
print(interrupted_res)

# 恢復呼叫
res = parent_graph.invoke(
    Command(resume="！"),
    config=config
)

cleaned_text = res["cleaned_text"]
print("=" * 30, "->   原始文字   <-", "=" * 30)
print(raw_text)
print("=" * 30, "-> 清洗後的文字 <-", "=" * 30)
print(cleaned_text)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 09:41:40.629 | INFO     | __main__:subgraph_strip_node:15 - 子圖 subgraph_strip_node 節點執行了
2026-06-25 09:41:40.630 | INFO     | __main__:subgraph_punctuate_node:24 - 子圖 subgraph_punctuate_node 節點執行了
============================== ->   中斷資訊   <- ==============================
{'raw_text': '   LangGraph 真有意思        ', '__interrupt__': [Interrupt(value='您希望在句尾新增的標點符號是？[。/，/！/？/；]', id='a4c6479870430be1a857af43cc7eff99')]}
2026-06-25 09:41:40.633 | INFO     | __main__:subgraph_punctuate_node:24 - 子圖 subgraph_punctuate_node 節點執行了
============================== ->   原始文字   <- ==============================
   LangGraph 真有意思        
============================== -> 清洗後的文字 <- ==============================
LangGraph 真有意思！
```

![image-20260625094209973](images/image-20260625094209973.png)

當前模式下，中斷機制可以正常工作。

##### 12.2.2.1.2. 多輪對話

當前場景下子圖中多輪對話無記憶，每次呼叫都基於新的子圖狀態。

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

import sys
from loguru import logger
# 刪除 Loguru 預設的 stderr sink
logger.remove()
# 重新新增支援顏色的 sink
logger.add(sys.stdout, colorize=True)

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

# 構建子圖
def llm_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫子圖的 llm_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)

    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

subgraph = builder.compile()

# 構建父圖
class OverAllState(TypedDict):
    user_input: str # 使用者提問
    assistant_response: str # 助手回答

def call_subgraph(state: OverAllState) -> OverAllState:
    user_input = state["user_input"]

    messages = [
        SystemMessage("儘可能用簡短的語言回答"),
        HumanMessage(user_input)
    ]
    subgraph_response = subgraph.invoke(
        {"messages": messages}
    )

    assistant_response = subgraph_response["messages"][-1].content

    return {
        "assistant_response": assistant_response
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "Per-invocation-Multi_turn"}}

first_invoke = parent_graph.invoke(
    {"user_input": "我是老王，從現在開始，你是小王"},
    config = config
)
print("=" * 30, "-> 第一次呼叫 <-", "=" * 30)
print(first_invoke)

second_invoke = parent_graph.invoke(
    {"user_input": "我是誰？你是誰？"},
    config = config
)
print("=" * 30, "-> 第二次呼叫 <-", "=" * 30)
print(second_invoke)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 09:43:14.012 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 09:43:14.013 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 09:43:14.014 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：儘可能用簡短的語言回答
2026-06-25 09:43:14.014 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：我是老王，從現在開始，你是小王
2026-06-25 09:43:14.015 | INFO     | __main__:llm_node:42 - ==============================
============================== -> 第一次呼叫 <- ==============================
{'user_input': '我是老王，從現在開始，你是小王', 'assistant_response': '好的，老王。我是小王，您有什麼吩咐？'}
2026-06-25 09:43:14.814 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 09:43:14.815 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 09:43:14.815 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：儘可能用簡短的語言回答
2026-06-25 09:43:14.816 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：我是誰？你是誰？
2026-06-25 09:43:14.816 | INFO     | __main__:llm_node:42 - ==============================
============================== -> 第二次呼叫 <- ==============================
{'user_input': '我是誰？你是誰？', 'assistant_response': '你是使用者，我是DeepSeek，一個由深度求索公司開發的AI助手。'}
```

![image-20260625094339255](images/image-20260625094339255.png)

顯然，第二次呼叫時的子圖 **`messages`** 被重置，無法獲知第一次呼叫時傳遞的資訊。

當前模式無法在子圖中進行多輪對話。

##### 12.2.2.1.3. 多次子圖呼叫

###### 12.2.2.1.3.1. 示例

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

import sys
from loguru import logger
# 刪除 Loguru 預設的 stderr sink
logger.remove()
# 重新新增支援顏色的 sink
logger.add(sys.stdout, colorize=True)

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

# 構建子圖
def llm_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫子圖的 llm_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

subgraph = builder.compile()

# 構建父圖
class OverAllState(TypedDict):
    user_inputs: list[str] # 使用者提問
    assistant_responses: str # 助手回答

def call_subgraph(state: OverAllState) -> OverAllState:
    user_inputs = state["user_inputs"]

    assistant_responses = []
    for user_input in user_inputs:
        subgraph_response = subgraph.invoke(
            {
                "messages": [
                    SystemMessage("用最簡短的話回答使用者的提問"),
                    HumanMessage(user_input)
                ]
            }
        )
        assistant_response = subgraph_response["messages"][-1].content
        assistant_responses.append(assistant_response)

    return {
        "assistant_responses": assistant_responses
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "Per-invocation-Multi_call_same_subgraph"}}

first_response = parent_graph.invoke(
    {
        "user_inputs": [
            "為什麼海水是藍色的？",
            "花兒為什麼這樣紅？"
        ]
    },
    config = config
)
print("=" * 30, "-> 第一次執行結果 <-", "=" * 30)
print(first_response)

second_response = parent_graph.invoke(
    {
        "user_inputs": [
            "黃色的花又是什麼原因？",
            "那深海為什麼更藍？"
        ]
    },
    config = config
)
print("=" * 30, "-> 第二次執行結果 <-", "=" * 30)
print(second_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 09:45:23.232 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 09:45:23.233 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 09:45:23.233 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 09:45:23.234 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：為什麼海水是藍色的？
2026-06-25 09:45:23.234 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 09:45:24.530 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 09:45:24.530 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 09:45:24.531 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 09:45:24.531 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：花兒為什麼這樣紅？
2026-06-25 09:45:24.532 | INFO     | __main__:llm_node:42 - ==============================
============================== -> 第一次執行結果 <- ==============================
{'user_inputs': ['為什麼海水是藍色的？', '花兒為什麼這樣紅？'], 'assistant_responses': ['海水呈現藍色主要是因為太陽光中的紅色、橙色等波長較長的光更容易被海水吸收，而藍色光波長較短，不易被吸收，容易被水分子和懸浮物散射並反射回人眼，所以我們看到海水是藍色的。', '因為花兒含有花青素，在酸性條件下呈紅色。']}
2026-06-25 09:45:25.655 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 09:45:25.655 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 09:45:25.656 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 09:45:25.656 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：黃色的花又是什麼原因？
2026-06-25 09:45:25.657 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 09:45:27.046 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 09:45:27.047 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 09:45:27.047 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 09:45:27.048 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：那深海為什麼更藍？
2026-06-25 09:45:27.048 | INFO     | __main__:llm_node:42 - ==============================
============================== -> 第二次執行結果 <- ==============================
{'user_inputs': ['黃色的花又是什麼原因？', '那深海為什麼更藍？'], 'assistant_responses': ['黃色花通常由花瓣細胞中的類胡蘿蔔素（如葉黃素、胡蘿蔔素）主導顯色，也可能與黃酮類化合物（如花黃素）有關，具體因植物種類而異。', '深海看起來更藍，是因為海水吸收了紅光、橙光等波長較長的光線，而藍光波長較短，更容易穿透並散射回我們的眼睛。水深越大，這種效應越明顯，所以深海顯得更藍。']}
```

![image-20260625094551009](images/image-20260625094551009.png)

我們對父圖進行了兩輪呼叫，每次呼叫 **`call_subgraph`** 節點都會呼叫兩次子圖，一共產生了四次子圖呼叫，由日誌可知，每次呼叫子圖時，其 **`messages`** 狀態都是獨立的。

顯然，**`Per-invocation`** 可以用於父圖中多次呼叫同一子圖的場景，每次呼叫子圖時的狀態相互隔離，不會產生干擾。

同理，父圖中多次呼叫不同子圖時，每次呼叫也是相互隔離的，互不干擾。

如果不要求狀態連續，**`Per-invocation`** 適用於多次子圖呼叫的場景。

###### 12.2.2.1.3.2. 檢視子圖檢查點快照列表

1. 獲取父圖檢查點列表

   **示例如下**

   ```python
   histories = list(parent_graph.get_state_history(config=config))
   histories
   ```

   **結果如下**

   ```python
   [
       StateSnapshot(
           values={
               'user_inputs': [
                   '黃色的花又是什麼原因？',
                   '那深海為什麼更藍？'
               ],
               'assistant_responses': [
                   '黃色的花通常是因為花瓣中含有**類胡蘿蔔素**（如葉黃素、胡蘿蔔素）或**黃酮類色素**（如花黃素），這些色素吸收特定波長的光，反射出黃色。',
                   '深海看起來更藍，是因為海水會吸收其他顏色的光（如紅色、橙色），而藍色光波長較短，不易被吸收，被反射和散射回來，所以深海看起來更藍。'
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-864b-6d5f-8004-15611fcb38b5'
               }
           },
           metadata={
               'source': 'loop',
               'step': 4,
               'parents': {}
           },
           created_at='2026-06-25T01:54:20.772068+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-6e95-68be-8003-fcbaede86766'
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '黃色的花又是什麼原因？',
                   '那深海為什麼更藍？'
               ],
               'assistant_responses': [
                   '海水呈藍色是因為太陽光中的藍光波長較短，容易被水分子散射，而其他顏色的光被吸收更多，所以我們看到海水呈現藍色。',
                   '因為含有花青素，隨酸鹼度變化而呈現紅色。'
               ]
           },
           next=(
               'call_subgraph',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-6e95-68be-8003-fcbaede86766'
               }
           },
           metadata={
               'source': 'loop',
               'step': 3,
               'parents': {}
           },
           created_at='2026-06-25T01:54:18.285677+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-6e93-6f85-8002-15d7b013ce19'
               }
           },
           tasks=(
               PregelTask(
                   id='c16c0c02-711b-f3dc-9efe-f8ea4dd86570',
                   name='call_subgraph',
                   path=(
                       '__pregel_pull',
                       'call_subgraph'
                   ),
                   error=None,
                   interrupts=(),
                   state={
                       'configurable': {
                           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570'
                       }
                   },
                   result={
                       'assistant_responses': [
                           '黃色的花通常是因為花瓣中含有**類胡蘿蔔素**（如葉黃素、胡蘿蔔素）或**黃酮類色素**（如花黃素），這些色素吸收特定波長的光，反射出黃色。',
                           '深海看起來更藍，是因為海水會吸收其他顏色的光（如紅色、橙色），而藍色光波長較短，不易被吸收，被反射和散射回來，所以深海看起來更藍。'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '為什麼海水是藍色的？',
                   '花兒為什麼這樣紅？'
               ],
               'assistant_responses': [
                   '海水呈藍色是因為太陽光中的藍光波長較短，容易被水分子散射，而其他顏色的光被吸收更多，所以我們看到海水呈現藍色。',
                   '因為含有花青素，隨酸鹼度變化而呈現紅色。'
               ]
           },
           next=(
               '__start__',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-6e93-6f85-8002-15d7b013ce19'
               }
           },
           metadata={
               'source': 'input',
               'step': 2,
               'parents': {}
           },
           created_at='2026-06-25T01:54:18.285031+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-6e90-6e3e-8001-788e4a23d865'
               }
           },
           tasks=(
               PregelTask(
                   id='c571d431-8991-95f4-dbec-fa0dc7a40719',
                   name='__start__',
                   path=(
                       '__pregel_pull',
                       '__start__'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'user_inputs': [
                           '黃色的花又是什麼原因？',
                           '那深海為什麼更藍？'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '為什麼海水是藍色的？',
                   '花兒為什麼這樣紅？'
               ],
               'assistant_responses': [
                   '海水呈藍色是因為太陽光中的藍光波長較短，容易被水分子散射，而其他顏色的光被吸收更多，所以我們看到海水呈現藍色。',
                   '因為含有花青素，隨酸鹼度變化而呈現紅色。'
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-6e90-6e3e-8001-788e4a23d865'
               }
           },
           metadata={
               'source': 'loop',
               'step': 1,
               'parents': {}
           },
           created_at='2026-06-25T01:54:18.283767+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '為什麼海水是藍色的？',
                   '花兒為什麼這樣紅？'
               ]
           },
           next=(
               'call_subgraph',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           metadata={
               'source': 'loop',
               'step': 0,
               'parents': {}
           },
           created_at='2026-06-25T01:54:16.642886+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-5ee8-6cdd-bfff-1eb556d45ea4'
               }
           },
           tasks=(
               PregelTask(
                   id='674a760c-f328-da9e-966a-ad7022883738',
                   name='call_subgraph',
                   path=(
                       '__pregel_pull',
                       'call_subgraph'
                   ),
                   error=None,
                   interrupts=(),
                   state={
                       'configurable': {
                           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                           'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738'
                       }
                   },
                   result={
                       'assistant_responses': [
                           '海水呈藍色是因為太陽光中的藍光波長較短，容易被水分子散射，而其他顏色的光被吸收更多，所以我們看到海水呈現藍色。',
                           '因為含有花青素，隨酸鹼度變化而呈現紅色。'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={},
           next=(
               '__start__',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f17038c-5ee8-6cdd-bfff-1eb556d45ea4'
               }
           },
           metadata={
               'source': 'input',
               'step': -1,
               'parents': {}
           },
           created_at='2026-06-25T01:54:16.642065+00:00',
           parent_config=None,
           tasks=(
               PregelTask(
                   id='1d5dee52-f3de-ca82-d5f4-611b471a98af',
                   name='__start__',
                   path=(
                       '__pregel_pull',
                       '__start__'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'user_inputs': [
                           '為什麼海水是藍色的？',
                           '花兒為什麼這樣紅？'
                       ]
                   }
               ),
           ),
           interrupts=()
       )
   ]
   ```

   可以看到，每輪呼叫都有三個超步，第一次呼叫的超步為 **`-1, 0, 1`**，第二次呼叫的超步在第一次的基礎上增長，分別為 **`2, 3, 4`**，父圖狀態是連續的。

   第一輪和第二輪的子圖配置分別記錄在超步為 **`0` 和 `3`** 的快照中。

   我們知道，子圖 **`checkpoint_ns`** 的格式為

   ```python
   <節點名稱>:<任務名稱>
   ```

   如果是在不同的節點中分別呼叫子圖，則節點名稱和任務名稱天然可以區分這些子圖的名稱空間，而如果在同一節點中多次呼叫子圖（無論是同一子圖還是不同子圖），其規律都是：

   在 **`<節點名稱>:<任務名稱>`** 的基礎上新增字尾，按照呼叫的先後順序，第一次呼叫的子圖檢查點名稱空間為 **`<節點名稱>:<任務名稱>`**，第二次是 **`<節點名稱>:<任務名稱>|1`**，第三次是 **`<節點名稱>:<任務名稱>|2`**，依次類推，如下

   ```python
   <節點名稱>:<任務名稱>
   <節點名稱>:<任務名稱>|1
   <節點名稱>:<任務名稱>|2
   ...
   ```

   按照這樣的規律，我們可以獲取同一次呼叫、同一個節點中產生的多次子圖呼叫的配置資訊，進而獲取其檢查點列表。

2. 第一次呼叫的第一次子圖呼叫

   **獲取配置**

   從超步為 **`0`** 的檢查點快照中獲取第一次呼叫的子圖配置

   ```python
   subgraph_config=histories[-2].tasks[0].state
   subgraph_config
   ```

   **如下**

   ```python
   {
     'configurable': {
       'thread_id': 'Per-invocation-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738'
     }
   }
   ```

   **獲取子圖檢查點快照列表**

   ```python
   list(parent_graph.get_state_history(config=subgraph_config))
   ```

   **如下**

   ```python
   [
       StateSnapshot(
           values={
               'messages': [
                   SystemMessage(
                       content='用最簡短的話回答使用者的提問',
                       additional_kwargs={},
                       response_metadata={},
                       id='7213a54d-9c4d-4b8b-92ea-40b259db8c6d'
                   ),
                   HumanMessage(
                       content='為什麼海水是藍色的？',
                       additional_kwargs={},
                       response_metadata={},
                       id='bea32ea1-9cf3-4cea-a65b-1710466da3af'
                   ),
                   AIMessage(
                       content='海水呈藍色是因為太陽光中的藍光波長較短，容易被水分子散射，而其他顏色的光被吸收更多，所以我們看到海水呈現藍色。',
                       additional_kwargs={},
                       response_metadata={},
                       id='ce680f69-afcb-4c11-92c2-27c79266de1e',
                       tool_calls=[],
                       invalid_tool_calls=[]
                   )
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738',
                   'checkpoint_id': '1f17038c-67e6-60fe-8001-3a8641cb5104',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738': '1f17038c-67e6-60fe-8001-3a8641cb5104'
                   }
               }
           },
           metadata={
               'source': 'loop',
               'step': 1,
               'parents': {
                   '': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           created_at='2026-06-25T01:54:17.584653+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738',
                   'checkpoint_id': '1f17038c-5eed-6e60-8000-00c02b0504f6',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738': '1f17038c-5eed-6e60-8000-00c02b0504f6'
                   }
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'messages': [
                   SystemMessage(
                       content='用最簡短的話回答使用者的提問',
                       additional_kwargs={},
                       response_metadata={},
                       id='7213a54d-9c4d-4b8b-92ea-40b259db8c6d'
                   ),
                   HumanMessage(
                       content='為什麼海水是藍色的？',
                       additional_kwargs={},
                       response_metadata={},
                       id='bea32ea1-9cf3-4cea-a65b-1710466da3af'
                   )
               ]
           },
           next=('llm_node',),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738',
                   'checkpoint_id': '1f17038c-5eed-6e60-8000-00c02b0504f6',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738': '1f17038c-5eed-6e60-8000-00c02b0504f6'
                   }
               }
           },
           metadata={
               'source': 'loop',
               'step': 0,
               'parents': {
                   '': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           created_at='2026-06-25T01:54:16.644149+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738',
                   'checkpoint_id': '1f17038c-5eec-691e-bfff-8dc539ac4f4e',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738': '1f17038c-5eec-691e-bfff-8dc539ac4f4e'
                   }
               }
           },
           tasks=(
               PregelTask(
                   id='2ce583a4-8318-d123-99e3-7fca8bdf90aa',
                   name='llm_node',
                   path=('__pregel_pull', 'llm_node'),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'messages': [
                           AIMessage(
                               content='海水呈藍色是因為太陽光中的藍光波長較短，容易被水分子散射，而其他顏色的光被吸收更多，所以我們看到海水呈現藍色。',
                               additional_kwargs={},
                               response_metadata={},
                               id='ce680f69-afcb-4c11-92c2-27c79266de1e',
                               tool_calls=[],
                               invalid_tool_calls=[]
                           )
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'messages': []
           },
           next=('__start__',),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738',
                   'checkpoint_id': '1f17038c-5eec-691e-bfff-8dc539ac4f4e',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738': '1f17038c-5eec-691e-bfff-8dc539ac4f4e'
                   }
               }
           },
           metadata={
               'source': 'input',
               'step': -1,
               'parents': {
                   '': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           created_at='2026-06-25T01:54:16.643608+00:00',
           parent_config=None,
           tasks=(
               PregelTask(
                   id='f99cb55d-3b9e-faa0-110c-2f5c4dc4786f',
                   name='__start__',
                   path=('__pregel_pull', '__start__'),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'messages': [
                           SystemMessage(
                               content='用最簡短的話回答使用者的提問',
                               additional_kwargs={},
                               response_metadata={},
                               id='7213a54d-9c4d-4b8b-92ea-40b259db8c6d'
                           ),
                           HumanMessage(
                               content='為什麼海水是藍色的？',
                               additional_kwargs={},
                               response_metadata={},
                               id='bea32ea1-9cf3-4cea-a65b-1710466da3af'
                           )
                       ]
                   }
               ),
           ),
           interrupts=()
       )
   ]
   ```

3. 第一次呼叫的第二次子圖呼叫

   **獲取配置**

   ```python
   from copy import deepcopy
   subgraph_config1 = deepcopy(subgraph_config)
   subgraph_config1["configurable"]["checkpoint_ns"] += "|1"
   subgraph_config1
   ```

   **如下**

   ```python
   {
     'configurable': {
       'thread_id': 'Per-invocation-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1'
     }
   }
   ```

   **獲取子圖檢查點快照列表**

   ```python
   list(parent_graph.get_state_history(config=subgraph_config1))
   ```

   **如下**

   ```python
   [
       StateSnapshot(
           values={
               'messages': [
                   SystemMessage(
                       content='用最簡短的話回答使用者的提問',
                       additional_kwargs={},
                       response_metadata={},
                       id='3c99a4e8-3274-480a-9304-9b6412203036'
                   ),
                   HumanMessage(
                       content='花兒為什麼這樣紅？',
                       additional_kwargs={},
                       response_metadata={},
                       id='1b5b0baf-c4e7-491d-99af-fa910c447604'
                   ),
                   AIMessage(
                       content='因為含有花青素，隨酸鹼度變化而呈現紅色。',
                       additional_kwargs={},
                       response_metadata={},
                       id='57c2ab03-9a5c-4160-a605-04622ee185fd',
                       tool_calls=[],
                       invalid_tool_calls=[]
                   )
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1',
                   'checkpoint_id': '1f17038c-6e8e-678d-8001-a0ac0ab58a49',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1': '1f17038c-6e8e-678d-8001-a0ac0ab58a49'
                   }
               }
           },
           metadata={
               'source': 'loop',
               'step': 1,
               'parents': {
                   '': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           created_at='2026-06-25T01:54:18.282775+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1',
                   'checkpoint_id': '1f17038c-67ea-69bf-8000-cc8bc6c00dc4',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1': '1f17038c-67ea-69bf-8000-cc8bc6c00dc4'
                   }
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'messages': [
                   SystemMessage(
                       content='用最簡短的話回答使用者的提問',
                       additional_kwargs={},
                       response_metadata={},
                       id='3c99a4e8-3274-480a-9304-9b6412203036'
                   ),
                   HumanMessage(
                       content='花兒為什麼這樣紅？',
                       additional_kwargs={},
                       response_metadata={},
                       id='1b5b0baf-c4e7-491d-99af-fa910c447604'
                   )
               ]
           },
           next=(
               'llm_node',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1',
                   'checkpoint_id': '1f17038c-67ea-69bf-8000-cc8bc6c00dc4',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1': '1f17038c-67ea-69bf-8000-cc8bc6c00dc4'
                   }
               }
           },
           metadata={
               'source': 'loop',
               'step': 0,
               'parents': {
                   '': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           created_at='2026-06-25T01:54:17.586521+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1',
                   'checkpoint_id': '1f17038c-67e8-6ef2-bfff-7b103ef0d83c',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1': '1f17038c-67e8-6ef2-bfff-7b103ef0d83c'
                   }
               }
           },
           tasks=(
               PregelTask(
                   id='48eb6eab-7053-ee99-2186-93878347d6dd',
                   name='llm_node',
                   path=(
                       '__pregel_pull',
                       'llm_node'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'messages': [
                           AIMessage(
                               content='因為含有花青素，隨酸鹼度變化而呈現紅色。',
                               additional_kwargs={},
                               response_metadata={},
                               id='57c2ab03-9a5c-4160-a605-04622ee185fd',
                               tool_calls=[],
                               invalid_tool_calls=[]
                           )
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'messages': []
           },
           next=(
               '__start__',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-invocation-Multi_call_same_subgraph',
                   'checkpoint_ns': 'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1',
                   'checkpoint_id': '1f17038c-67e8-6ef2-bfff-7b103ef0d83c',
                   'checkpoint_map': {
                       '': '1f17038c-5eea-6d13-8000-4a6ed57d4073',
                       'call_subgraph:674a760c-f328-da9e-966a-ad7022883738|1': '1f17038c-67e8-6ef2-bfff-7b103ef0d83c'
                   }
               }
           },
           metadata={
               'source': 'input',
               'step': -1,
               'parents': {
                   '': '1f17038c-5eea-6d13-8000-4a6ed57d4073'
               }
           },
           created_at='2026-06-25T01:54:17.585834+00:00',
           parent_config=None,
           tasks=(
               PregelTask(
                   id='e453caf2-8ff7-6a70-c451-46ac6ce8d67c',
                   name='__start__',
                   path=(
                       '__pregel_pull',
                       '__start__'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'messages': [
                           SystemMessage(
                               content='用最簡短的話回答使用者的提問',
                               additional_kwargs={},
                               response_metadata={},
                               id='3c99a4e8-3274-480a-9304-9b6412203036'
                           ),
                           HumanMessage(
                               content='花兒為什麼這樣紅？',
                               additional_kwargs={},
                               response_metadata={},
                               id='1b5b0baf-c4e7-491d-99af-fa910c447604'
                           )
                       ]
                   }
               ),
           ),
           interrupts=()
       )
   ]
   ```

4. 第二次呼叫的第一次子圖呼叫

   **獲取配置**

   超步編號為 **`3`** 的檢查點快照包含了第二次呼叫的子圖配置資訊

   ```python
   second_subgraph_config=histories[1].tasks[0].state
   second_subgraph_config
   ```

   **如下**

   ```python
   {
     'configurable': {
       'thread_id': 'Per-invocation-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570'
     }
   }
   ```

   **獲取子圖檢查點快照列表**

   ```python
   list(parent_graph.get_state_history(config=second_subgraph_config))
   ```

   **如下**

   ```python
   [
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='e00a9e7a-85a8-48db-9619-758868498084'
           ),
           HumanMessage(
             content='黃色的花又是什麼原因？',
             additional_kwargs={},
             response_metadata={},
             id='ec81a449-b6df-4464-a53b-b5424d414c47'
           ),
           AIMessage(
             content='黃色的花通常是因為花瓣中含有**類胡蘿蔔素**（如葉黃素、胡蘿蔔素）或**黃酮類色素**（如花黃素），這些色素吸收特定波長的光，反射出黃色。',
             additional_kwargs={},
             response_metadata={},
             id='3e2e63f1-4ecc-4236-97ee-c240b6ca2d05',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570',
           'checkpoint_id': '1f17038c-7bc4-6689-8001-08564347d4e1',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570': '1f17038c-7bc4-6689-8001-08564347d4e1'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 1,
         'parents': {
           '': '1f17038c-6e95-68be-8003-fcbaede86766'
         }
       },
       created_at='2026-06-25T01:54:19.668016+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570',
           'checkpoint_id': '1f17038c-6e99-601a-8000-9e9e9dba4ba4',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570': '1f17038c-6e99-601a-8000-9e9e9dba4ba4'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='e00a9e7a-85a8-48db-9619-758868498084'
           ),
           HumanMessage(
             content='黃色的花又是什麼原因？',
             additional_kwargs={},
             response_metadata={},
             id='ec81a449-b6df-4464-a53b-b5424d414c47'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570',
           'checkpoint_id': '1f17038c-6e99-601a-8000-9e9e9dba4ba4',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570': '1f17038c-6e99-601a-8000-9e9e9dba4ba4'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 0,
         'parents': {
           '': '1f17038c-6e95-68be-8003-fcbaede86766'
         }
       },
       created_at='2026-06-25T01:54:18.287098+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570',
           'checkpoint_id': '1f17038c-6e97-66f6-bfff-f56a76493766',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570': '1f17038c-6e97-66f6-bfff-f56a76493766'
           }
         }
       },
       tasks=(
         PregelTask(
           id='5b3c4c60-76e8-8fdf-c01c-157ef724171b',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='黃色的花通常是因為花瓣中含有**類胡蘿蔔素**（如葉黃素、胡蘿蔔素）或**黃酮類色素**（如花黃素），這些色素吸收特定波長的光，反射出黃色。',
                 additional_kwargs={},
                 response_metadata={},
                 id='3e2e63f1-4ecc-4236-97ee-c240b6ca2d05',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': []
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570',
           'checkpoint_id': '1f17038c-6e97-66f6-bfff-f56a76493766',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570': '1f17038c-6e97-66f6-bfff-f56a76493766'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': -1,
         'parents': {
           '': '1f17038c-6e95-68be-8003-fcbaede86766'
         }
       },
       created_at='2026-06-25T01:54:18.286455+00:00',
       parent_config=None,
       tasks=(
         PregelTask(
           id='701a13a6-0e03-633a-26a8-9dc382a91ec4',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='e00a9e7a-85a8-48db-9619-758868498084'
               ),
               HumanMessage(
                 content='黃色的花又是什麼原因？',
                 additional_kwargs={},
                 response_metadata={},
                 id='ec81a449-b6df-4464-a53b-b5424d414c47'
               )
             ]
           }
         ),
       ),
       interrupts=()
     )
   ]
   ```

5. 第二次呼叫的第二次子圖呼叫

   **獲取配置**

   ```python
   from copy import deepcopy
   second_subgraph_config1 = deepcopy(second_subgraph_config)
   second_subgraph_config1["configurable"]["checkpoint_ns"] += "|1"
   second_subgraph_config1
   ```

   **如下**

   ```python
   {
     'configurable': {
       'thread_id': 'Per-invocation-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1'
     }
   }
   ```

   **獲取子圖檢查點快照列表**

   ```python
   list(parent_graph.get_state_history(config=second_subgraph_config1))
   ```

   **如下**

   ```python
   [
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='d06d73c2-31e3-4bdf-b90f-9b586115e411'
           ),
           HumanMessage(
             content='那深海為什麼更藍？',
             additional_kwargs={},
             response_metadata={},
             id='f6772b89-47ed-4c7c-93ac-b227aac51ef6'
           ),
           AIMessage(
             content='深海看起來更藍，是因為海水會吸收其他顏色的光（如紅色、橙色），而藍色光波長較短，不易被吸收，被反射和散射回來，所以深海看起來更藍。',
             additional_kwargs={},
             response_metadata={},
             id='f511e60d-01fc-4b56-a705-d970631a52ea',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1',
           'checkpoint_id': '1f17038c-8649-6889-8001-bc4e9c049319',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1': '1f17038c-8649-6889-8001-bc4e9c049319'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 1,
         'parents': {
           '': '1f17038c-6e95-68be-8003-fcbaede86766'
         }
       },
       created_at='2026-06-25T01:54:20.771120+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1',
           'checkpoint_id': '1f17038c-7bc8-6b8f-8000-195ee1f71fa0',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1': '1f17038c-7bc8-6b8f-8000-195ee1f71fa0'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='d06d73c2-31e3-4bdf-b90f-9b586115e411'
           ),
           HumanMessage(
             content='那深海為什麼更藍？',
             additional_kwargs={},
             response_metadata={},
             id='f6772b89-47ed-4c7c-93ac-b227aac51ef6'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1',
           'checkpoint_id': '1f17038c-7bc8-6b8f-8000-195ee1f71fa0',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1': '1f17038c-7bc8-6b8f-8000-195ee1f71fa0'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 0,
         'parents': {
           '': '1f17038c-6e95-68be-8003-fcbaede86766'
         }
       },
       created_at='2026-06-25T01:54:19.669787+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1',
           'checkpoint_id': '1f17038c-7bc6-6fe6-bfff-a17fc195dfde',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1': '1f17038c-7bc6-6fe6-bfff-a17fc195dfde'
           }
         }
       },
       tasks=(
         PregelTask(
           id='790d8472-543d-c1b3-76b7-d70767aad32b',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='深海看起來更藍，是因為海水會吸收其他顏色的光（如紅色、橙色），而藍色光波長較短，不易被吸收，被反射和散射回來，所以深海看起來更藍。',
                 additional_kwargs={},
                 response_metadata={},
                 id='f511e60d-01fc-4b56-a705-d970631a52ea',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': []
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-invocation-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1',
           'checkpoint_id': '1f17038c-7bc6-6fe6-bfff-a17fc195dfde',
           'checkpoint_map': {
             '': '1f17038c-6e95-68be-8003-fcbaede86766',
             'call_subgraph:c16c0c02-711b-f3dc-9efe-f8ea4dd86570|1': '1f17038c-7bc6-6fe6-bfff-a17fc195dfde'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': -1,
         'parents': {
           '': '1f17038c-6e95-68be-8003-fcbaede86766'
         }
       },
       created_at='2026-06-25T01:54:19.669083+00:00',
       parent_config=None,
       tasks=(
         PregelTask(
           id='7f1fcd20-508c-792b-a6ed-24119c0dc975',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='d06d73c2-31e3-4bdf-b90f-9b586115e411'
               ),
               HumanMessage(
                 content='那深海為什麼更藍？',
                 additional_kwargs={},
                 response_metadata={},
                 id='f6772b89-47ed-4c7c-93ac-b227aac51ef6'
               )
             ]
           }
         ),
       ),
       interrupts=()
     )
   ]
   ```

**總結**

1. 每次子圖呼叫的檢查點快照列表都是隔離的
2. 同一節點的多次呼叫，檢查點名稱空間透過新增字尾的方式區分

#### 12.2.2.2. Per-thread

##### 12.2.2.2.1. 中斷

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

from loguru import logger

# 定義全域共享狀態
class OverAllState(TypedDict):
    raw_text: str # 未清洗文字
    cleaned_text: str # 清洗後的文字

# 構建子圖
def subgraph_strip_node(state: OverAllState) -> OverAllState:
    logger.info("子圖 subgraph_strip_node 節點執行了")
    raw_text = state["raw_text"]
    stripped_text = raw_text.strip()

    return {
        "cleaned_text": stripped_text
    }

def subgraph_punctuate_node(state: OverAllState) -> OverAllState:
    logger.info("子圖 subgraph_punctuate_node 節點執行了")
    cleaned_text = state["cleaned_text"]
    punctuation = interrupt("您希望在句尾新增的標點符號是？[。/，/！/？/；]")
    punctuated_text = cleaned_text + punctuation

    return {
        "cleaned_text": punctuated_text
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("subgraph_strip_node", subgraph_strip_node)
builder.add_node("subgraph_punctuate_node", subgraph_punctuate_node)

builder.add_edge(START, "subgraph_strip_node")
builder.add_edge("subgraph_strip_node", "subgraph_punctuate_node")
builder.add_edge("subgraph_punctuate_node", END)

subgraph = builder.compile(checkpointer=True)

# 構建父圖
builder = StateGraph(state_schema=OverAllState)
builder.add_node("subgraph_node", subgraph)

builder.add_edge(START, "subgraph_node")
builder.add_edge("subgraph_node", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

raw_text = "   LangGraph 真有意思        "
config = {"configurable": {"thread_id": "Per-thread-interrupts"}}
# 首次呼叫
interrupted_res = parent_graph.invoke(
    {"raw_text": raw_text},
    config=config
)
print("=" * 30, "->   中斷資訊   <-", "=" * 30)
print(interrupted_res)

# 恢復呼叫
res = parent_graph.invoke(
    Command(resume="！"),
    config=config
)

cleaned_text = res["cleaned_text"]
print("=" * 30, "->   原始文字   <-", "=" * 30)
print(raw_text)
print("=" * 30, "-> 清洗後的文字 <-", "=" * 30)
print(cleaned_text)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 10:41:37.374 | INFO     | __main__:subgraph_strip_node:15 - 子圖 subgraph_strip_node 節點執行了
2026-06-25 10:41:37.374 | INFO     | __main__:subgraph_punctuate_node:24 - 子圖 subgraph_punctuate_node 節點執行了
============================== ->   中斷資訊   <- ==============================
{'raw_text': '   LangGraph 真有意思        ', '__interrupt__': [Interrupt(value='您希望在句尾新增的標點符號是？[。/，/！/？/；]', id='6366c120f2090f3167f1023508e00e46')]}
2026-06-25 10:41:37.378 | INFO     | __main__:subgraph_punctuate_node:24 - 子圖 subgraph_punctuate_node 節點執行了
============================== ->   原始文字   <- ==============================
   LangGraph 真有意思        
============================== -> 清洗後的文字 <- ==============================
LangGraph 真有意思！
```

![image-20260625104200379](images/image-20260625104200379.png)

顯然，當前模式適用於啟用中斷機制的場景。

##### 12.2.2.2.2. 多輪對話

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

import sys
from loguru import logger
# 刪除 Loguru 預設的 stderr sink
logger.remove()
# 重新新增支援顏色的 sink
logger.add(sys.stdout, colorize=True)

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

# 構建子圖
def llm_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫子圖的 llm_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

subgraph = builder.compile(checkpointer=True)

# 構建父圖
class OverAllState(TypedDict):
    user_input: str # 使用者提問
    assistant_response: str # 助手回答

def call_subgraph(state: OverAllState) -> OverAllState:
    user_input = state["user_input"]

    messages = [
        SystemMessage("儘可能用簡短的語言回答"),
        HumanMessage(user_input)
    ]
    subgraph_response = subgraph.invoke(
        {"messages": messages}
    )

    assistant_response = subgraph_response["messages"][-1].content


    return {
        "assistant_response": assistant_response
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "Per-thread-Multi_turn"}}

first_invoke = parent_graph.invoke(
    {"user_input": "我是老王，從現在開始，你是小王"},
    config = config
)
print("=" * 30, "-> 第一次呼叫 <-", "=" * 30)
print(first_invoke)

second_invoke = parent_graph.invoke(
    {"user_input": "我是誰？你是誰？"},
    config = config
)
print("=" * 30, "-> 第二次呼叫 <-", "=" * 30)
print(second_invoke)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 10:42:37.121 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:42:37.122 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:42:37.123 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：儘可能用簡短的語言回答
2026-06-25 10:42:37.124 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：我是老王，從現在開始，你是小王
2026-06-25 10:42:37.124 | INFO     | __main__:llm_node:42 - ==============================
============================== -> 第一次呼叫 <- ==============================
{'user_input': '我是老王，從現在開始，你是小王', 'assistant_response': '（嚴肅點頭）好，老王，有啥指示？'}
2026-06-25 10:42:37.940 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:42:37.941 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:42:37.942 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：儘可能用簡短的語言回答
2026-06-25 10:42:37.943 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：我是老王，從現在開始，你是小王
2026-06-25 10:42:37.944 | INFO     | __main__:llm_node:34 - 
[訊息 3]
型別：ai
內容：（嚴肅點頭）好，老王，有啥指示？
2026-06-25 10:42:37.945 | INFO     | __main__:llm_node:34 - 
[訊息 4]
型別：system
內容：儘可能用簡短的語言回答
2026-06-25 10:42:37.945 | INFO     | __main__:llm_node:34 - 
[訊息 5]
型別：human
內容：我是誰？你是誰？
2026-06-25 10:42:37.946 | INFO     | __main__:llm_node:42 - ==============================
============================== -> 第二次呼叫 <- ==============================
{'user_input': '我是誰？你是誰？', 'assistant_response': '老王。小王。'}
```

![image-20260625104256756](images/image-20260625104256756.png)

顯然，多次呼叫時，歷史訊息被記錄，上下文是連續的，當前模式適用於子圖多輪對話場景。

##### 12.2.2.2.3. 多次子圖呼叫-同一子圖

###### 12.2.2.2.3.1. 示例

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

import sys
from loguru import logger
# 刪除 Loguru 預設的 stderr sink
logger.remove()
# 重新新增支援顏色的 sink
logger.add(sys.stdout, colorize=True)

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

# 構建子圖
def llm_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫子圖的 llm_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)

    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

subgraph = builder.compile(checkpointer=True)

# 構建父圖
class OverAllState(TypedDict):
    user_inputs: list[str] # 使用者提問
    assistant_responses: str # 助手回答

def call_subgraph(state: OverAllState) -> OverAllState:
    user_inputs = state["user_inputs"]

    assistant_responses = []
    for user_input in user_inputs:
        subgraph_response = subgraph.invoke(
            {
                "messages": [
                    SystemMessage("用最簡短的話回答使用者的提問"),
                    HumanMessage(user_input)
                ]
            }
        )
        assistant_response = subgraph_response["messages"][-1].content
        assistant_responses.append(assistant_response)

    return {
        "assistant_responses": assistant_responses
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "Per-thread-Multi_call_same_subgraph"}}

first_response = parent_graph.invoke(
    {
        "user_inputs": [
            "從現在開始，你是小黃",
            "從現在開始，我是老黃"
        ]
    },
    config = config
)
logger.info("{}-> 第一次執行結果 <-{}", "=" * 10, "=" * 10)
logger.info(first_response)

second_response = parent_graph.invoke(
    {
        "user_inputs": [
            "你是誰？",
            "我是誰？"
        ]
    },
    config = config
)
logger.info("{}-> 第二次執行結果 <-{}", "=" * 10, "=" * 10)
logger.info(second_response)

third_response = parent_graph.invoke(
    {
        "user_inputs": [
            "我是誰？",
            "你是誰？"
        ]
    },
    config = config
)
logger.info("{}-> 第三次執行結果 <-{}", "=" * 10, "=" * 10)
logger.info(third_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 10:44:58.546 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:44:58.547 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:44:58.547 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:44:58.548 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：從現在開始，你是小黃
2026-06-25 10:44:58.548 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 10:44:59.322 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:44:59.323 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:44:59.323 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:44:59.324 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：從現在開始，我是老黃
2026-06-25 10:44:59.325 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 10:45:00.009 | INFO     | __main__:<module>:102 - ==========-> 第一次執行結果 <-==========
2026-06-25 10:45:00.010 | INFO     | __main__:<module>:103 - {'user_inputs': ['從現在開始，你是小黃', '從現在開始，我是老黃'], 'assistant_responses': ['好的！我是小黃，請問有什麼可以幫你？', '好的，老黃。有什麼需要幫忙的？']}
2026-06-25 10:45:00.014 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:45:00.015 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:45:00.015 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:00.016 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：從現在開始，你是小黃
2026-06-25 10:45:00.016 | INFO     | __main__:llm_node:34 - 
[訊息 3]
型別：ai
內容：好的！我是小黃，請問有什麼可以幫你？
2026-06-25 10:45:00.017 | INFO     | __main__:llm_node:34 - 
[訊息 4]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:00.017 | INFO     | __main__:llm_node:34 - 
[訊息 5]
型別：human
內容：你是誰？
2026-06-25 10:45:00.018 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 10:45:00.588 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:45:00.589 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:45:00.589 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:00.589 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：從現在開始，我是老黃
2026-06-25 10:45:00.590 | INFO     | __main__:llm_node:34 - 
[訊息 3]
型別：ai
內容：好的，老黃。有什麼需要幫忙的？
2026-06-25 10:45:00.590 | INFO     | __main__:llm_node:34 - 
[訊息 4]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:00.591 | INFO     | __main__:llm_node:34 - 
[訊息 5]
型別：human
內容：我是誰？
2026-06-25 10:45:00.591 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 10:45:01.193 | INFO     | __main__:<module>:114 - ==========-> 第二次執行結果 <-==========
2026-06-25 10:45:01.193 | INFO     | __main__:<module>:115 - {'user_inputs': ['你是誰？', '我是誰？'], 'assistant_responses': ['小黃。', '你是老黃。']}
2026-06-25 10:45:01.197 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:45:01.198 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:45:01.198 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:01.199 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：從現在開始，你是小黃
2026-06-25 10:45:01.199 | INFO     | __main__:llm_node:34 - 
[訊息 3]
型別：ai
內容：好的！我是小黃，請問有什麼可以幫你？
2026-06-25 10:45:01.200 | INFO     | __main__:llm_node:34 - 
[訊息 4]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:01.201 | INFO     | __main__:llm_node:34 - 
[訊息 5]
型別：human
內容：你是誰？
2026-06-25 10:45:01.201 | INFO     | __main__:llm_node:34 - 
[訊息 6]
型別：ai
內容：小黃。
2026-06-25 10:45:01.202 | INFO     | __main__:llm_node:34 - 
[訊息 7]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:01.202 | INFO     | __main__:llm_node:34 - 
[訊息 8]
型別：human
內容：我是誰？
2026-06-25 10:45:01.203 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 10:45:02.094 | INFO     | __main__:llm_node:31 - ==============================
2026-06-25 10:45:02.094 | INFO     | __main__:llm_node:32 - 呼叫子圖的 llm_node 節點，當前的 messages: 
2026-06-25 10:45:02.095 | INFO     | __main__:llm_node:34 - 
[訊息 1]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:02.095 | INFO     | __main__:llm_node:34 - 
[訊息 2]
型別：human
內容：從現在開始，我是老黃
2026-06-25 10:45:02.096 | INFO     | __main__:llm_node:34 - 
[訊息 3]
型別：ai
內容：好的，老黃。有什麼需要幫忙的？
2026-06-25 10:45:02.097 | INFO     | __main__:llm_node:34 - 
[訊息 4]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:02.097 | INFO     | __main__:llm_node:34 - 
[訊息 5]
型別：human
內容：我是誰？
2026-06-25 10:45:02.098 | INFO     | __main__:llm_node:34 - 
[訊息 6]
型別：ai
內容：你是老黃。
2026-06-25 10:45:02.098 | INFO     | __main__:llm_node:34 - 
[訊息 7]
型別：system
內容：用最簡短的話回答使用者的提問
2026-06-25 10:45:02.099 | INFO     | __main__:llm_node:34 - 
[訊息 8]
型別：human
內容：你是誰？
2026-06-25 10:45:02.099 | INFO     | __main__:llm_node:42 - ==============================
2026-06-25 10:45:02.804 | INFO     | __main__:<module>:126 - ==========-> 第三次執行結果 <-==========
2026-06-25 10:45:02.804 | INFO     | __main__:<module>:127 - {'user_inputs': ['我是誰？', '你是誰？'], 'assistant_responses': ['使用者。', '我是DeepSeek，你的智慧助手。']}
```

1. 我們在同一節點中兩次呼叫了同一個子圖，觀察結果可知，這兩次子圖呼叫的會話歷史是相互獨立的

2. 然而，呼叫了三次父圖，他們的子圖呼叫歷史訊息列表並不獨立，具體來說，這三次父圖呼叫的第一次子圖呼叫的歷史訊息列表是連續的，第二次子圖呼叫的歷史訊息列表是連續的，而這兩次子圖的歷史訊息列表是獨立的

3. 在 **`Per-thread`** 模式下，為了保持在多次父圖呼叫之間共享相同的子圖歷史，將 **節點名稱** 直接作為子圖的名稱空間

   具體來說，**`Per-invocation`** 模式下的子圖名稱空間是

   ```python
   <節點名稱>:<任務ID>
   ```

   而當前模式下幹掉了 **`:<任務ID>`**，**`<節點名稱>`** 直接作為名稱空間

4. 此外，同一節點的多次呼叫會按照呼叫位置在名稱空間後新增字尾，示例如下

   ```python
   <節點名稱>
   <節點名稱>|1
   <節點名稱>|2
   ...
   ```

###### 12.2.2.2.3.2. 檢視子圖檢查點

1. 父圖檢查點列表

   ```python
   histories = list(parent_graph.get_state_history(config=config))
   histories
   ```

   **結果如下**

   ```python
   [
       StateSnapshot(
           values={
               'user_inputs': [
                   '我是誰？',
                   '你是誰？'
               ],
               'assistant_responses': [
                   '使用者。',
                   '我是DeepSeek，你的智慧助手。'
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-d95e-6bd2-8007-724b1a61509b'
               }
           },
           metadata={
               'source': 'loop',
               'step': 7,
               'parents': {}
           },
           created_at='2026-06-25T02:45:02.803646+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '我是誰？',
                   '你是誰？'
               ],
               'assistant_responses': [
                   '小黃。',
                   '你是老黃。'
               ]
           },
           next=(
               'call_subgraph',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
               }
           },
           metadata={
               'source': 'loop',
               'step': 6,
               'parents': {}
           },
           created_at='2026-06-25T02:45:01.195640+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-ca06-684f-8005-6c4d62ba45a0'
               }
           },
           tasks=(
               PregelTask(
                   id='51c2a1e8-2a19-85b4-b8df-c5652a103de7',
                   name='call_subgraph',
                   path=(
                       '__pregel_pull',
                       'call_subgraph'
                   ),
                   error=None,
                   interrupts=(),
                   state={
                       'configurable': {
                           'thread_id': 'Per-thread-Multi_call_same_subgraph',
                           'checkpoint_ns': 'call_subgraph:51c2a1e8-2a19-85b4-b8df-c5652a103de7'
                       }
                   },
                   result={
                       'assistant_responses': [
                           '使用者。',
                           '我是DeepSeek，你的智慧助手。'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '你是誰？',
                   '我是誰？'
               ],
               'assistant_responses': [
                   '小黃。',
                   '你是老黃。'
               ]
           },
           next=(
               '__start__',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-ca06-684f-8005-6c4d62ba45a0'
               }
           },
           metadata={
               'source': 'input',
               'step': 5,
               'parents': {}
           },
           created_at='2026-06-25T02:45:01.194643+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-ca01-6177-8004-55e64ad780b1'
               }
           },
           tasks=(
               PregelTask(
                   id='2ba0aa77-0001-0631-da86-ddd5d39634b1',
                   name='__start__',
                   path=(
                       '__pregel_pull',
                       '__start__'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'user_inputs': [
                           '我是誰？',
                           '你是誰？'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '你是誰？',
                   '我是誰？'
               ],
               'assistant_responses': [
                   '小黃。',
                   '你是老黃。'
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-ca01-6177-8004-55e64ad780b1'
               }
           },
           metadata={
               'source': 'loop',
               'step': 4,
               'parents': {}
           },
           created_at='2026-06-25T02:45:01.192425+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '你是誰？',
                   '我是誰？'
               ],
               'assistant_responses': [
                   '好的！我是小黃，請問有什麼可以幫你？',
                   '好的，老黃。有什麼需要幫忙的？'
               ]
           },
           next=(
               'call_subgraph',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
               }
           },
           metadata={
               'source': 'loop',
               'step': 3,
               'parents': {}
           },
           created_at='2026-06-25T02:45:00.012218+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-bebd-6b69-8002-eabe73554026'
               }
           },
           tasks=(
               PregelTask(
                   id='f5bcb6a2-6b4f-6b7b-e744-7c826211a540',
                   name='call_subgraph',
                   path=(
                       '__pregel_pull',
                       'call_subgraph'
                   ),
                   error=None,
                   interrupts=(),
                   state={
                       'configurable': {
                           'thread_id': 'Per-thread-Multi_call_same_subgraph',
                           'checkpoint_ns': 'call_subgraph:f5bcb6a2-6b4f-6b7b-e744-7c826211a540'
                       }
                   },
                   result={
                       'assistant_responses': [
                           '小黃。',
                           '你是老黃。'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '從現在開始，你是小黃',
                   '從現在開始，我是老黃'
               ],
               'assistant_responses': [
                   '好的！我是小黃，請問有什麼可以幫你？',
                   '好的，老黃。有什麼需要幫忙的？'
               ]
           },
           next=(
               '__start__',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-bebd-6b69-8002-eabe73554026'
               }
           },
           metadata={
               'source': 'input',
               'step': 2,
               'parents': {}
           },
           created_at='2026-06-25T02:45:00.011390+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-beb9-6211-8001-2b79525a00db'
               }
           },
           tasks=(
               PregelTask(
                   id='8efc4f4e-e8a6-8da6-5841-a0bb25ca25ab',
                   name='__start__',
                   path=(
                       '__pregel_pull',
                       '__start__'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'user_inputs': [
                           '你是誰？',
                           '我是誰？'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '從現在開始，你是小黃',
                   '從現在開始，我是老黃'
               ],
               'assistant_responses': [
                   '好的！我是小黃，請問有什麼可以幫你？',
                   '好的，老黃。有什麼需要幫忙的？'
               ]
           },
           next=(),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-beb9-6211-8001-2b79525a00db'
               }
           },
           metadata={
               'source': 'loop',
               'step': 1,
               'parents': {}
           },
           created_at='2026-06-25T02:45:00.009516+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
               }
           },
           tasks=(),
           interrupts=()
       ),
       StateSnapshot(
           values={
               'user_inputs': [
                   '從現在開始，你是小黃',
                   '從現在開始，我是老黃'
               ]
           },
           next=(
               'call_subgraph',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
               }
           },
           metadata={
               'source': 'loop',
               'step': 0,
               'parents': {}
           },
           created_at='2026-06-25T02:44:58.545008+00:00',
           parent_config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-b0be-6d2a-bfff-386cd598393b'
               }
           },
           tasks=(
               PregelTask(
                   id='1abd66b4-97a8-1e93-7569-d36ec5981f26',
                   name='call_subgraph',
                   path=(
                       '__pregel_pull',
                       'call_subgraph'
                   ),
                   error=None,
                   interrupts=(),
                   state={
                       'configurable': {
                           'thread_id': 'Per-thread-Multi_call_same_subgraph',
                           'checkpoint_ns': 'call_subgraph:1abd66b4-97a8-1e93-7569-d36ec5981f26'
                       }
                   },
                   result={
                       'assistant_responses': [
                           '好的！我是小黃，請問有什麼可以幫你？',
                           '好的，老黃。有什麼需要幫忙的？'
                       ]
                   }
               ),
           ),
           interrupts=()
       ),
       StateSnapshot(
           values={},
           next=(
               '__start__',
           ),
           config={
               'configurable': {
                   'thread_id': 'Per-thread-Multi_call_same_subgraph',
                   'checkpoint_ns': '',
                   'checkpoint_id': '1f1703fd-b0be-6d2a-bfff-386cd598393b'
               }
           },
           metadata={
               'source': 'input',
               'step': -1,
               'parents': {}
           },
           created_at='2026-06-25T02:44:58.543845+00:00',
           parent_config=None,
           tasks=(
               PregelTask(
                   id='7a19d819-3391-d299-79a8-0842627acf83',
                   name='__start__',
                   path=(
                       '__pregel_pull',
                       '__start__'
                   ),
                   error=None,
                   interrupts=(),
                   state=None,
                   result={
                       'user_inputs': [
                           '從現在開始，你是小黃',
                           '從現在開始，我是老黃'
                       ]
                   }
               ),
           ),
           interrupts=()
       )
   ]
   ```

   可以看到，父圖快照中記錄的子圖配置中，**`checkpoint_ns`** 格式仍然是

   ```python
   <父圖節點名稱>:<父圖任務ID>
   ```

   這是 **`get_state_history()`** 查詢歷史檢查點快照時的 **`BUG`**，它沒有把名稱空間處理為底層真正生效的形式，如果直接用這樣的子圖配置去檢視子圖快照，查詢結果為空，見下文。

2. 按照錯誤的配置檢視子圖快照

   **獲取配置**

   ```python
   subgraph_config = histories[-2].tasks[0].state
   subgraph_config
   ```

   **如下**

   ```python
   {
     'configurable': {
       'thread_id': 'Per-thread-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph:1abd66b4-97a8-1e93-7569-d36ec5981f26'
     }
   }
   ```

   **獲取快照**

   ```python
   list(parent_graph.get_state_history(config=subgraph_config))
   ```

   **結果如下**

   ```python
   []
   ```

   為空。

3. 按照正確的子圖配置獲取快照列表

   **處理配置**

   ```python
   checkpoint_ns = subgraph_config['configurable']['checkpoint_ns']
   subgraph_config['configurable']['checkpoint_ns'] = checkpoint_ns.split(":", 1)[0]
   subgraph_config
   ```

   如下

   ```python
   {
     'configurable': {
       'thread_id': 'Per-thread-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph'
     }
   }
   ```

   **檢視快照列表**

   ```python
   list(parent_graph.get_state_history(config=subgraph_config))
   ```

   **結果如下**

   ```python
   [
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='1a58ec00-eec1-46e9-a862-ec5c57441d93'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='fef570e1-7307-4a22-b5bc-99f86d007cc9'
           ),
           AIMessage(
             content='小黃。',
             additional_kwargs={},
             response_metadata={},
             id='da11582d-0a40-4b50-ad58-a9582a2c3577',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='cd29e80a-68e4-4d01-8fb7-99fe5c80e30c'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='d9d0e8a1-34c7-43c1-9ce7-2efd68863dec'
           ),
           AIMessage(
             content='使用者。',
             additional_kwargs={},
             response_metadata={},
             id='70c2db93-c301-4b2a-b47a-b8a809b04fbb',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-d293-659e-8007-e4a3256cc5ef',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph': '1f1703fd-d293-659e-8007-e4a3256cc5ef'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 7,
         'parents': {
           '': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
         }
       },
       created_at='2026-06-25T02:45:02.091188+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-ca0d-6621-8006-396defeb8f26',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph': '1f1703fd-ca0d-6621-8006-396defeb8f26'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='1a58ec00-eec1-46e9-a862-ec5c57441d93'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='fef570e1-7307-4a22-b5bc-99f86d007cc9'
           ),
           AIMessage(
             content='小黃。',
             additional_kwargs={},
             response_metadata={},
             id='da11582d-0a40-4b50-ad58-a9582a2c3577',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='cd29e80a-68e4-4d01-8fb7-99fe5c80e30c'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='d9d0e8a1-34c7-43c1-9ce7-2efd68863dec'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-ca0d-6621-8006-396defeb8f26',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph': '1f1703fd-ca0d-6621-8006-396defeb8f26'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 6,
         'parents': {
           '': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
         }
       },
       created_at='2026-06-25T02:45:01.197460+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-ca0b-6bcb-8005-a55afcaf3796',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph': '1f1703fd-ca0b-6bcb-8005-a55afcaf3796'
           }
         }
       },
       tasks=(
         PregelTask(
           id='58551c0a-fb31-b3fc-1843-76b7a94945ab',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='使用者。',
                 additional_kwargs={},
                 response_metadata={},
                 id='70c2db93-c301-4b2a-b47a-b8a809b04fbb',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='1a58ec00-eec1-46e9-a862-ec5c57441d93'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='fef570e1-7307-4a22-b5bc-99f86d007cc9'
           ),
           AIMessage(
             content='小黃。',
             additional_kwargs={},
             response_metadata={},
             id='da11582d-0a40-4b50-ad58-a9582a2c3577',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-ca0b-6bcb-8005-a55afcaf3796',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph': '1f1703fd-ca0b-6bcb-8005-a55afcaf3796'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': 5,
         'parents': {
           '': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
         }
       },
       created_at='2026-06-25T02:45:01.196784+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-c43b-64a2-8004-e3b9cf64ea6a',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph': '1f1703fd-c43b-64a2-8004-e3b9cf64ea6a'
           }
         }
       },
       tasks=(
         PregelTask(
           id='32540e62-6ec3-085e-2c96-e4c0dbb945f9',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='cd29e80a-68e4-4d01-8fb7-99fe5c80e30c'
               ),
               HumanMessage(
                 content='我是誰？',
                 additional_kwargs={},
                 response_metadata={},
                 id='d9d0e8a1-34c7-43c1-9ce7-2efd68863dec'
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='1a58ec00-eec1-46e9-a862-ec5c57441d93'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='fef570e1-7307-4a22-b5bc-99f86d007cc9'
           ),
           AIMessage(
             content='小黃。',
             additional_kwargs={},
             response_metadata={},
             id='da11582d-0a40-4b50-ad58-a9582a2c3577',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-c43b-64a2-8004-e3b9cf64ea6a',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph': '1f1703fd-c43b-64a2-8004-e3b9cf64ea6a'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 4,
         'parents': {
           '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
         }
       },
       created_at='2026-06-25T02:45:00.587114+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-bec3-6eac-8003-0c920ff4f85a',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph': '1f1703fd-bec3-6eac-8003-0c920ff4f85a'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='1a58ec00-eec1-46e9-a862-ec5c57441d93'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='fef570e1-7307-4a22-b5bc-99f86d007cc9'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-bec3-6eac-8003-0c920ff4f85a',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph': '1f1703fd-bec3-6eac-8003-0c920ff4f85a'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 3,
         'parents': {
           '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
         }
       },
       created_at='2026-06-25T02:45:00.013928+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-bec1-6fd0-8002-10ab4a1ed580',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph': '1f1703fd-bec1-6fd0-8002-10ab4a1ed580'
           }
         }
       },
       tasks=(
         PregelTask(
           id='7c43ba5a-2ddc-7c01-0635-ed40be4084dd',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='小黃。',
                 additional_kwargs={},
                 response_metadata={},
                 id='da11582d-0a40-4b50-ad58-a9582a2c3577',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-bec1-6fd0-8002-10ab4a1ed580',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph': '1f1703fd-bec1-6fd0-8002-10ab4a1ed580'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': 2,
         'parents': {
           '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
         }
       },
       created_at='2026-06-25T02:45:00.013137+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-b827-6904-8001-398e29a97672',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph': '1f1703fd-b827-6904-8001-398e29a97672'
           }
         }
       },
       tasks=(
         PregelTask(
           id='adbfcb95-94d3-a3f3-d388-6ec0dbb0a87e',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='1a58ec00-eec1-46e9-a862-ec5c57441d93'
               ),
               HumanMessage(
                 content='你是誰？',
                 additional_kwargs={},
                 response_metadata={},
                 id='fef570e1-7307-4a22-b5bc-99f86d007cc9'
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           ),
           AIMessage(
             content='好的！我是小黃，請問有什麼可以幫你？',
             additional_kwargs={},
             response_metadata={},
             id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-b827-6904-8001-398e29a97672',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph': '1f1703fd-b827-6904-8001-398e29a97672'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 1,
         'parents': {
           '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
         }
       },
       created_at='2026-06-25T02:44:59.320735+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-b0c5-63b5-8000-1d9fdcc855ca',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph': '1f1703fd-b0c5-63b5-8000-1d9fdcc855ca'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
           ),
           HumanMessage(
             content='從現在開始，你是小黃',
             additional_kwargs={},
             response_metadata={},
             id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-b0c5-63b5-8000-1d9fdcc855ca',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph': '1f1703fd-b0c5-63b5-8000-1d9fdcc855ca'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 0,
         'parents': {
           '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
         }
       },
       created_at='2026-06-25T02:44:58.546468+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-b0c3-69e6-bfff-317859f172f6',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph': '1f1703fd-b0c3-69e6-bfff-317859f172f6'
           }
         }
       },
       tasks=(
         PregelTask(
           id='67979af8-a378-e028-b65f-ddc62e73759b',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='好的！我是小黃，請問有什麼可以幫你？',
                 additional_kwargs={},
                 response_metadata={},
                 id='dbbb7039-a66b-4e5c-a32a-c97dedaebbae',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': []
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph',
           'checkpoint_id': '1f1703fd-b0c3-69e6-bfff-317859f172f6',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph': '1f1703fd-b0c3-69e6-bfff-317859f172f6'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': -1,
         'parents': {
           '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
         }
       },
       created_at='2026-06-25T02:44:58.545810+00:00',
       parent_config=None,
       tasks=(
         PregelTask(
           id='6a229b2a-fa48-26f2-63f6-d982f893b899',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='9fec7aa3-30ea-4712-920d-2e5bbf52428f'
               ),
               HumanMessage(
                 content='從現在開始，你是小黃',
                 additional_kwargs={},
                 response_metadata={},
                 id='2851c1b3-ff83-4550-b76d-ee5fafa4a336'
               )
             ]
           }
         ),
       ),
       interrupts=()
     )
   ]
   ```

   可以看到，這個快照列錶的歷史包括了三次父圖呼叫中，第一次子圖呼叫的完整歷史。

4. 檢視第二次子圖呼叫的歷史

   **獲取配置**

   ```python
   from copy import deepcopy
   subgraph_config1 = deepcopy(subgraph_config)
   subgraph_config1['configurable']['checkpoint_ns'] += '|1'
   subgraph_config1
   ```

   **如下**

   ```python
   {
     'configurable': {
       'thread_id': 'Per-thread-Multi_call_same_subgraph',
       'checkpoint_ns': 'call_subgraph|1'
     }
   }
   ```

   **獲取快照列表**

   ```python
   list(parent_graph.get_state_history(config=subgraph_config1))
   ```

   **結果如下**

   ```python
   [
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='854e3427-c269-4a82-b6cf-1b40e08bc633'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='48e970cc-405a-4c0a-85cf-c197e86193fa'
           ),
           AIMessage(
             content='你是老黃。',
             additional_kwargs={},
             response_metadata={},
             id='5d29a77e-9df1-42d8-8bee-a63ad2d33b2b',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='6e2c84e8-7e87-49d6-931f-3a2cdf81d5f0'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='aacd2f44-2343-4ef6-abfe-3ae3104a05a8'
           ),
           AIMessage(
             content='我是DeepSeek，你的智慧助手。',
             additional_kwargs={},
             response_metadata={},
             id='a4ca04f0-b774-43dd-aa71-ca1ee5845ec4',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-d95b-6bfd-8007-c8ffb74b83f5',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph|1': '1f1703fd-d95b-6bfd-8007-c8ffb74b83f5'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 7,
         'parents': {
           '': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
         }
       },
       created_at='2026-06-25T02:45:02.802419+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-d299-614f-8006-0160dbcf9285',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph|1': '1f1703fd-d299-614f-8006-0160dbcf9285'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='854e3427-c269-4a82-b6cf-1b40e08bc633'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='48e970cc-405a-4c0a-85cf-c197e86193fa'
           ),
           AIMessage(
             content='你是老黃。',
             additional_kwargs={},
             response_metadata={},
             id='5d29a77e-9df1-42d8-8bee-a63ad2d33b2b',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='6e2c84e8-7e87-49d6-931f-3a2cdf81d5f0'
           ),
           HumanMessage(
             content='你是誰？',
             additional_kwargs={},
             response_metadata={},
             id='aacd2f44-2343-4ef6-abfe-3ae3104a05a8'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-d299-614f-8006-0160dbcf9285',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph|1': '1f1703fd-d299-614f-8006-0160dbcf9285'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 6,
         'parents': {
           '': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
         }
       },
       created_at='2026-06-25T02:45:02.093538+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-d297-6149-8005-ae15568797ba',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph|1': '1f1703fd-d297-6149-8005-ae15568797ba'
           }
         }
       },
       tasks=(
         PregelTask(
           id='e122b093-7743-a580-00b5-05c8617a9d53',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='我是DeepSeek，你的智慧助手。',
                 additional_kwargs={},
                 response_metadata={},
                 id='a4ca04f0-b774-43dd-aa71-ca1ee5845ec4',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='854e3427-c269-4a82-b6cf-1b40e08bc633'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='48e970cc-405a-4c0a-85cf-c197e86193fa'
           ),
           AIMessage(
             content='你是老黃。',
             additional_kwargs={},
             response_metadata={},
             id='5d29a77e-9df1-42d8-8bee-a63ad2d33b2b',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-d297-6149-8005-ae15568797ba',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph|1': '1f1703fd-d297-6149-8005-ae15568797ba'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': 5,
         'parents': {
           '': '1f1703fd-ca08-6f47-8006-7088892a7b6e'
         }
       },
       created_at='2026-06-25T02:45:02.092715+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-c9ff-613b-8004-dfa74f1e8909',
           'checkpoint_map': {
             '': '1f1703fd-ca08-6f47-8006-7088892a7b6e',
             'call_subgraph|1': '1f1703fd-c9ff-613b-8004-dfa74f1e8909'
           }
         }
       },
       tasks=(
         PregelTask(
           id='3ee852f0-de58-5504-bad9-9d76351cc81c',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='6e2c84e8-7e87-49d6-931f-3a2cdf81d5f0'
               ),
               HumanMessage(
                 content='你是誰？',
                 additional_kwargs={},
                 response_metadata={},
                 id='aacd2f44-2343-4ef6-abfe-3ae3104a05a8'
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='854e3427-c269-4a82-b6cf-1b40e08bc633'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='48e970cc-405a-4c0a-85cf-c197e86193fa'
           ),
           AIMessage(
             content='你是老黃。',
             additional_kwargs={},
             response_metadata={},
             id='5d29a77e-9df1-42d8-8bee-a63ad2d33b2b',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-c9ff-613b-8004-dfa74f1e8909',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph|1': '1f1703fd-c9ff-613b-8004-dfa74f1e8909'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 4,
         'parents': {
           '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
         }
       },
       created_at='2026-06-25T02:45:01.191593+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-c43e-6c14-8003-03e9d69311c2',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph|1': '1f1703fd-c43e-6c14-8003-03e9d69311c2'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           ),
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='854e3427-c269-4a82-b6cf-1b40e08bc633'
           ),
           HumanMessage(
             content='我是誰？',
             additional_kwargs={},
             response_metadata={},
             id='48e970cc-405a-4c0a-85cf-c197e86193fa'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-c43e-6c14-8003-03e9d69311c2',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph|1': '1f1703fd-c43e-6c14-8003-03e9d69311c2'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 3,
         'parents': {
           '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
         }
       },
       created_at='2026-06-25T02:45:00.588537+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-c43d-6744-8002-1cfe10d70952',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph|1': '1f1703fd-c43d-6744-8002-1cfe10d70952'
           }
         }
       },
       tasks=(
         PregelTask(
           id='9beac61a-d4ac-8a8c-ad8e-24e40f83bde4',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='你是老黃。',
                 additional_kwargs={},
                 response_metadata={},
                 id='5d29a77e-9df1-42d8-8bee-a63ad2d33b2b',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-c43d-6744-8002-1cfe10d70952',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph|1': '1f1703fd-c43d-6744-8002-1cfe10d70952'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': 2,
         'parents': {
           '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952'
         }
       },
       created_at='2026-06-25T02:45:00.588004+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-beb7-6336-8001-494efd8bf92c',
           'checkpoint_map': {
             '': '1f1703fd-bebf-6bc4-8003-9c97c4bff952',
             'call_subgraph|1': '1f1703fd-beb7-6336-8001-494efd8bf92c'
           }
         }
       },
       tasks=(
         PregelTask(
           id='7fa1294e-cb76-4c64-cd14-e1cc1438c6ad',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='854e3427-c269-4a82-b6cf-1b40e08bc633'
               ),
               HumanMessage(
                 content='我是誰？',
                 additional_kwargs={},
                 response_metadata={},
                 id='48e970cc-405a-4c0a-85cf-c197e86193fa'
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           ),
           AIMessage(
             content='好的，老黃。有什麼需要幫忙的？',
             additional_kwargs={},
             response_metadata={},
             id='6c73755e-c1b8-45af-8643-d091d950dc91',
             tool_calls=[],
             invalid_tool_calls=[]
           )
         ]
       },
       next=(),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-beb7-6336-8001-494efd8bf92c',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph|1': '1f1703fd-beb7-6336-8001-494efd8bf92c'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 1,
         'parents': {
           '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
         }
       },
       created_at='2026-06-25T02:45:00.008723+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-b82b-6e66-8000-9a6c5cf2a8e2',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph|1': '1f1703fd-b82b-6e66-8000-9a6c5cf2a8e2'
           }
         }
       },
       tasks=(),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': [
           SystemMessage(
             content='用最簡短的話回答使用者的提問',
             additional_kwargs={},
             response_metadata={},
             id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
           ),
           HumanMessage(
             content='從現在開始，我是老黃',
             additional_kwargs={},
             response_metadata={},
             id='af749967-87cb-469c-accd-ae8072f614fa'
           )
         ]
       },
       next=(
         'llm_node',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-b82b-6e66-8000-9a6c5cf2a8e2',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph|1': '1f1703fd-b82b-6e66-8000-9a6c5cf2a8e2'
           }
         }
       },
       metadata={
         'source': 'loop',
         'step': 0,
         'parents': {
           '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
         }
       },
       created_at='2026-06-25T02:44:59.322523+00:00',
       parent_config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-b82a-63e2-bfff-228dfdd428de',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph|1': '1f1703fd-b82a-63e2-bfff-228dfdd428de'
           }
         }
       },
       tasks=(
         PregelTask(
           id='9a9ad2db-f9cd-00cb-5ee1-ccb80367e891',
           name='llm_node',
           path=(
             '__pregel_pull',
             'llm_node'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               AIMessage(
                 content='好的，老黃。有什麼需要幫忙的？',
                 additional_kwargs={},
                 response_metadata={},
                 id='6c73755e-c1b8-45af-8643-d091d950dc91',
                 tool_calls=[],
                 invalid_tool_calls=[]
               )
             ]
           }
         ),
       ),
       interrupts=()
     ),
     StateSnapshot(
       values={
         'messages': []
       },
       next=(
         '__start__',
       ),
       config={
         'configurable': {
           'thread_id': 'Per-thread-Multi_call_same_subgraph',
           'checkpoint_ns': 'call_subgraph|1',
           'checkpoint_id': '1f1703fd-b82a-63e2-bfff-228dfdd428de',
           'checkpoint_map': {
             '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0',
             'call_subgraph|1': '1f1703fd-b82a-63e2-bfff-228dfdd428de'
           }
         }
       },
       metadata={
         'source': 'input',
         'step': -1,
         'parents': {
           '': '1f1703fd-b0c1-6ad3-8000-673dd04c24b0'
         }
       },
       created_at='2026-06-25T02:44:59.321837+00:00',
       parent_config=None,
       tasks=(
         PregelTask(
           id='c64293c6-0706-2a50-ee0d-5611439542e7',
           name='__start__',
           path=(
             '__pregel_pull',
             '__start__'
           ),
           error=None,
           interrupts=(),
           state=None,
           result={
             'messages': [
               SystemMessage(
                 content='用最簡短的話回答使用者的提問',
                 additional_kwargs={},
                 response_metadata={},
                 id='7c0324fc-79ab-447e-89d9-f72dfd4df8d8'
               ),
               HumanMessage(
                 content='從現在開始，我是老黃',
                 additional_kwargs={},
                 response_metadata={},
                 id='af749967-87cb-469c-accd-ae8072f614fa'
               )
             ]
           }
         ),
       ),
       interrupts=()
     )
   ]
   ```

5. 問題分析

   當前模式下，如果在同一個節點中多次呼叫子圖，則會按照子圖呼叫的順序維護上下文。

   關鍵問題在於：子圖的名稱空間完全依賴於呼叫順序，如果父圖呼叫時傳遞的資訊順序發生了變化，就會導致呼叫了錯誤的對話歷史。

   在上面的案例中，我們在第一次子圖呼叫中依次輸入了這樣的內容

   ```python
   "從現在開始，你是小黃"
   "你是誰？"
   "我是誰？"
   ```

   第二次子圖呼叫輸入的內容如下

   ```python
   "從現在開始，我是老黃"
   "我是誰？"
   "你是誰？"
   ```

   顯然，第一次子圖呼叫獲取的資訊是：“助手是小黃”，而第二次子圖呼叫獲取的資訊是：“使用者是老黃”，第三次父圖呼叫時傳遞給兩個子圖的問題應該對調。錯誤的順序導致未能載入正確的歷史，出現了語義混亂。

   所以，官方禁止在 **`Per-thread`** 模式下在同一個節點中多次呼叫同一個子圖。

##### 12.2.2.2.4. 多次子圖呼叫-不同子圖

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

import sys
from loguru import logger
# 刪除 Loguru 預設的 stderr sink
logger.remove()
# 重新新增支援顏色的 sink
logger.add(sys.stdout, colorize=True)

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

# 構建子圖
# 構建水果子圖
def fruit_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫水果子圖的 fruit_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("fruit_node", fruit_node)
builder.add_edge(START, "fruit_node")
builder.add_edge("fruit_node", END)

fruit_subgraph = builder.compile(checkpointer=True)

# 構建蔬菜子圖
def vegetable_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("vegetable_node", vegetable_node)
builder.add_edge(START, "vegetable_node")
builder.add_edge("vegetable_node", END)

vegetable_subgraph = builder.compile(checkpointer=True)

# 構建父圖
class OverAllState(TypedDict):
    fruit: str # 水果
    vegetable: str # 蔬菜

    fruit_introduction: str # 水果介紹
    vegetable_introduction: str # 蔬菜介紹

def call_subgraph(state: OverAllState) -> OverAllState:
    fruit = state["fruit"]
    vegetable = state["vegetable"]

    fruit_messages = [
        SystemMessage("用最簡短的話介紹使用者輸入的水果"),
        HumanMessage(fruit)
    ]

    vegetable_messages = [
        SystemMessage("用最簡短的話介紹使用者輸入的蔬菜"),
        HumanMessage(vegetable)
    ]

    fruit_response = fruit_subgraph.invoke({"messages": fruit_messages})
    vegetable_response = vegetable_subgraph.invoke({"messages": vegetable_messages})

    fruit_introduction = fruit_response["messages"][-1].content
    vegetable_introduction = vegetable_response["messages"][-1].content

    return {
        "fruit_introduction": fruit_introduction,
        "vegetable_introduction": vegetable_introduction
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "Per-thread-Multi_call_diff_subgraphs"}}

first_response = parent_graph.invoke(
    {
        "fruit": "桑葚",
        "vegetable": "西蘭苔"
    },
    config = config
)
print("=" * 30, "-> 第一次執行結果 <-", "=" * 30)
print(first_response)

second_response = parent_graph.invoke(
    {
        "fruit": "香蕉",
        "vegetable": "西蘭花"
    },
    config = config
)
print("=" * 30, "-> 第二次執行結果 <-", "=" * 30)
print(second_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**結果如下**

```python
2026-06-25 11:37:49.176 | INFO     | __main__:fruit_node:32 - ==============================
2026-06-25 11:37:49.176 | INFO     | __main__:fruit_node:33 - 呼叫水果子圖的 fruit_node 節點，當前的 messages: 
2026-06-25 11:37:49.177 | INFO     | __main__:fruit_node:35 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的水果
2026-06-25 11:37:49.178 | INFO     | __main__:fruit_node:35 - 
[訊息 2]
型別：human
內容：桑葚
2026-06-25 11:37:49.178 | INFO     | __main__:fruit_node:43 - ==============================
2026-06-25 11:37:49.872 | INFO     | __main__:vegetable_node:61 - ==============================
2026-06-25 11:37:49.873 | INFO     | __main__:vegetable_node:62 - 呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: 
2026-06-25 11:37:49.873 | INFO     | __main__:vegetable_node:64 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的蔬菜
2026-06-25 11:37:49.874 | INFO     | __main__:vegetable_node:64 - 
[訊息 2]
型別：human
內容：西蘭苔
2026-06-25 11:37:49.874 | INFO     | __main__:vegetable_node:72 - ==============================
============================== -> 第一次執行結果 <- ==============================
{'fruit': '桑葚', 'vegetable': '西蘭苔', 'fruit_introduction': '紫黑多汁的漿果，味酸甜。', 'vegetable_introduction': '西蘭苔是西蘭花與芥藍雜交的蔬菜，以鮮嫩花莖和球花為食。'}
2026-06-25 11:37:50.912 | INFO     | __main__:fruit_node:32 - ==============================
2026-06-25 11:37:50.913 | INFO     | __main__:fruit_node:33 - 呼叫水果子圖的 fruit_node 節點，當前的 messages: 
2026-06-25 11:37:50.913 | INFO     | __main__:fruit_node:35 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的水果
2026-06-25 11:37:50.914 | INFO     | __main__:fruit_node:35 - 
[訊息 2]
型別：human
內容：桑葚
2026-06-25 11:37:50.914 | INFO     | __main__:fruit_node:35 - 
[訊息 3]
型別：ai
內容：紫黑多汁的漿果，味酸甜。
2026-06-25 11:37:50.915 | INFO     | __main__:fruit_node:35 - 
[訊息 4]
型別：system
內容：用最簡短的話介紹使用者輸入的水果
2026-06-25 11:37:50.916 | INFO     | __main__:fruit_node:35 - 
[訊息 5]
型別：human
內容：香蕉
2026-06-25 11:37:50.916 | INFO     | __main__:fruit_node:43 - ==============================
2026-06-25 11:37:51.655 | INFO     | __main__:vegetable_node:61 - ==============================
2026-06-25 11:37:51.656 | INFO     | __main__:vegetable_node:62 - 呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: 
2026-06-25 11:37:51.656 | INFO     | __main__:vegetable_node:64 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的蔬菜
2026-06-25 11:37:51.657 | INFO     | __main__:vegetable_node:64 - 
[訊息 2]
型別：human
內容：西蘭苔
2026-06-25 11:37:51.657 | INFO     | __main__:vegetable_node:64 - 
[訊息 3]
型別：ai
內容：西蘭苔是西蘭花與芥藍雜交的蔬菜，以鮮嫩花莖和球花為食。
2026-06-25 11:37:51.658 | INFO     | __main__:vegetable_node:64 - 
[訊息 4]
型別：system
內容：用最簡短的話介紹使用者輸入的蔬菜
2026-06-25 11:37:51.658 | INFO     | __main__:vegetable_node:64 - 
[訊息 5]
型別：human
內容：西蘭花
2026-06-25 11:37:51.659 | INFO     | __main__:vegetable_node:72 - ==============================
============================== -> 第二次執行結果 <- ==============================
{'fruit': '香蕉', 'vegetable': '西蘭花', 'fruit_introduction': '黃色彎月形水果，軟糯香甜。', 'vegetable_introduction': '西蘭花，綠色花球狀蔬菜，營養豐富。'}
```

![image-20260625113908367](images/image-20260625113908367.png)

本例在同一個節點中多次呼叫不同子圖，雖然仍然是按照位置區分子圖檢查點歷史，但透過專有狀態保證了 **水果一定傳送給第一個呼叫的 `fruit_subgraph`**，**蔬菜一定傳送給第二個呼叫的 `vegetable_subgraph`**，一定程度上可以確保不同子圖的檢查點歷史不相互干擾。

##### 12.2.2.2.5. 多次子圖呼叫-不同子圖-獨立節點

上一節的方式可以在一定程度上隔離當前模式下的子圖檢查點歷史，但官方更推薦為每個子圖準備獨立的父圖節點，這樣它們的名稱空間是各自的節點名，完全獨立。

**示例如下**

```python
from typing import TypedDict, Literal
from collections.abc import Sequence
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

import sys
from loguru import logger
# 刪除 Loguru 預設的 stderr sink
logger.remove()
# 重新新增支援顏色的 sink
logger.add(sys.stdout, colorize=True)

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

# 構建子圖
# 構建水果子圖
def fruit_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫水果子圖的 fruit_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("fruit_node", fruit_node)
builder.add_edge(START, "fruit_node")
builder.add_edge("fruit_node", END)

fruit_subgraph = builder.compile(checkpointer=True)

# 構建蔬菜子圖
def vegetable_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=MessagesState)
builder.add_node("vegetable_node", vegetable_node)
builder.add_edge(START, "vegetable_node")
builder.add_edge("vegetable_node", END)

vegetable_subgraph = builder.compile(checkpointer=True)

# 構建父圖
class OverAllState(TypedDict):
    fruit: str # 水果
    vegetable: str # 蔬菜

    fruit_introduction: str # 水果介紹
    vegetable_introduction: str # 蔬菜介紹

def call_fruit_subgraph(state: OverAllState) -> OverAllState:
    fruit = state["fruit"]

    fruit_messages = [
        SystemMessage("用最簡短的話介紹使用者輸入的水果"),
        HumanMessage(fruit)
    ]

    fruit_response = fruit_subgraph.invoke({"messages": fruit_messages})
    fruit_introduction = fruit_response["messages"][-1].content

    return {
        "fruit_introduction": fruit_introduction
    }

def call_vegetable_subgraph(state: OverAllState) -> OverAllState:
    vegetable = state["vegetable"]

    vegetable_messages = [
        SystemMessage("用最簡短的話介紹使用者輸入的蔬菜"),
        HumanMessage(vegetable)
    ]

    vegetable_response = vegetable_subgraph.invoke({"messages": vegetable_messages})
    vegetable_introduction = vegetable_response["messages"][-1].content

    return {
        "vegetable_introduction": vegetable_introduction
    }

def router(state: OverAllState) -> Sequence[Literal["call_fruit_subgraph", "call_vegetable_subgraph", END]]:
    next_nodes = []
    if state.get("fruit"):
        next_nodes.append("call_fruit_subgraph")
    if state.get("vegetable"):
        next_nodes.append("call_vegetable_subgraph")
    if not next_nodes:
        next_nodes.append(END)
    return next_nodes

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_fruit_subgraph", call_fruit_subgraph)
builder.add_node("call_vegetable_subgraph", call_vegetable_subgraph)

builder.add_conditional_edges(START, router, path_map=["call_fruit_subgraph", "call_vegetable_subgraph", END])
builder.add_edge("call_fruit_subgraph", END)
builder.add_edge("call_vegetable_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "Per-thread-Multi_call_diff_subgraphs_independent_node"}}

first_response = parent_graph.invoke(
    {
        "fruit": "桑葚",
        "vegetable": "西蘭苔"
    },
    config = config
)
print("=" * 30, "-> 第一次執行結果 <-", "=" * 30)
print(first_response)

second_response = parent_graph.invoke(
    {
        "fruit": "香蕉",
        "vegetable": "西蘭花"
    },
    config = config
)
print("=" * 30, "-> 第二次執行結果 <-", "=" * 30)
print(second_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 11:59:10.331 | INFO     | __main__:fruit_node:33 - ==============================
2026-06-25 11:59:10.334 | INFO     | __main__:fruit_node:34 - 呼叫水果子圖的 fruit_node 節點，當前的 messages: 
2026-06-25 11:59:10.335 | INFO     | __main__:fruit_node:36 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的水果
2026-06-25 11:59:10.334 | INFO     | __main__:vegetable_node:62 - ==============================
2026-06-25 11:59:10.335 | INFO     | __main__:fruit_node:36 - 
[訊息 2]
型別：human
內容：桑葚
2026-06-25 11:59:10.337 | INFO     | __main__:fruit_node:44 - ==============================
2026-06-25 11:59:10.337 | INFO     | __main__:vegetable_node:63 - 呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: 
2026-06-25 11:59:10.341 | INFO     | __main__:vegetable_node:65 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的蔬菜
2026-06-25 11:59:10.341 | INFO     | __main__:vegetable_node:65 - 
[訊息 2]
型別：human
內容：西蘭苔
2026-06-25 11:59:10.342 | INFO     | __main__:vegetable_node:73 - ==============================
============================== -> 第一次執行結果 <- ==============================
{'fruit': '桑葚', 'vegetable': '西蘭苔', 'fruit_introduction': '桑葚是桑樹的果實，味甜可食，常被用於制醬或入藥。', 'vegetable_introduction': '西蘭苔是西蘭花和芥藍的雜交品種。'}
2026-06-25 11:59:11.243 | INFO     | __main__:fruit_node:33 - ==============================
2026-06-25 11:59:11.246 | INFO     | __main__:fruit_node:34 - 呼叫水果子圖的 fruit_node 節點，當前的 messages: 
2026-06-25 11:59:11.247 | INFO     | __main__:fruit_node:36 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的水果
2026-06-25 11:59:11.247 | INFO     | __main__:fruit_node:36 - 
[訊息 2]
型別：human
內容：桑葚
2026-06-25 11:59:11.246 | INFO     | __main__:vegetable_node:62 - ==============================
2026-06-25 11:59:11.248 | INFO     | __main__:fruit_node:36 - 
[訊息 3]
型別：ai
內容：桑葚是桑樹的果實，味甜可食，常被用於制醬或入藥。
2026-06-25 11:59:11.251 | INFO     | __main__:fruit_node:36 - 
[訊息 4]
型別：system
內容：用最簡短的話介紹使用者輸入的水果
2026-06-25 11:59:11.251 | INFO     | __main__:vegetable_node:63 - 呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: 
2026-06-25 11:59:11.252 | INFO     | __main__:vegetable_node:65 - 
[訊息 1]
型別：system
內容：用最簡短的話介紹使用者輸入的蔬菜
2026-06-25 11:59:11.252 | INFO     | __main__:fruit_node:36 - 
[訊息 5]
型別：human
內容：香蕉
2026-06-25 11:59:11.254 | INFO     | __main__:fruit_node:44 - ==============================
2026-06-25 11:59:11.253 | INFO     | __main__:vegetable_node:65 - 
[訊息 2]
型別：human
內容：西蘭苔
2026-06-25 11:59:11.258 | INFO     | __main__:vegetable_node:65 - 
[訊息 3]
型別：ai
內容：西蘭苔是西蘭花和芥藍的雜交品種。
2026-06-25 11:59:11.258 | INFO     | __main__:vegetable_node:65 - 
[訊息 4]
型別：system
內容：用最簡短的話介紹使用者輸入的蔬菜
2026-06-25 11:59:11.258 | INFO     | __main__:vegetable_node:65 - 
[訊息 5]
型別：human
內容：西蘭花
2026-06-25 11:59:11.259 | INFO     | __main__:vegetable_node:73 - ==============================
============================== -> 第二次執行結果 <- ==============================
{'fruit': '香蕉', 'vegetable': '西蘭花', 'fruit_introduction': '香蕉是軟甜水果，富含鉀，能緩解便秘。', 'vegetable_introduction': '一種綠色花狀蔬菜，營養豐富。'}
```

![image-20260625115935316](images/image-20260625115935316.png)

本例用獨立的節點呼叫不同的子圖，確保其檢查點歷史完全獨立。

#### 12.2.2.3. Stateless

當期那模式下，子圖完全無狀態，檢查點和多輪對話都不適用。

##### 12.2.2.3.1. Stateless案例

**示例如下**

```python
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

# 構建子圖
class SubgraphState(TypedDict):
    raw_text: str
    clean_texts: Annotated[list[str], add]

def strip_node(state: SubgraphState) -> SubgraphState:
    raw_text = state["raw_text"]
    clean_text = raw_text.strip()

    return {
        "clean_texts": [clean_text]
    }

builder = StateGraph(state_schema=SubgraphState)
builder.add_node("strip_node", strip_node)
builder.add_edge(START, "strip_node")
builder.add_edge("strip_node", END)

subgraph = builder.compile(checkpointer=False)

# 構建父圖
class ParentState(TypedDict):
    input_texts: list[str]
    output_texts: Annotated[list[str], add]

def call_subgraph(state: ParentState) -> ParentState:
    input_texts = state["input_texts"]

    output_texts = []
    for input_text in input_texts:
        res = subgraph.invoke({"raw_text": input_text})
        output_texts += res["clean_texts"]

    return {
        "output_texts": output_texts
    }

builder = StateGraph(state_schema=ParentState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "stateless_test"}}

first_response = parent_graph.invoke(
    {
        "input_texts": ["  LangGraph 真有意思 ", "  我喜歡 LangChain "]
    },
    config = config
)
print("=" * 30, "-> 第一次執行結果 <-", "=" * 30)
print(first_response)

second_response = parent_graph.invoke(
    {
        "input_texts": ["  Hello, LangGraph  ", "  Hello, LangChain "]
    },
    config = config
)
print("=" * 30, "-> 第二次執行結果 <-", "=" * 30)
print(second_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**結果如下**

```python
============================== -> 第一次執行結果 <- ==============================
{'input_texts': ['  LangGraph 真有意思 ', '  我喜歡 LangChain '], 'output_texts': ['LangGraph 真有意思', '我喜歡 LangChain']}
============================== -> 第二次執行結果 <- ==============================
{'input_texts': ['  Hello, LangGraph  ', '  Hello, LangChain '], 'output_texts': ['LangGraph 真有意思', '我喜歡 LangChain', 'Hello, LangGraph', 'Hello, LangChain']}
```

![image-20260625121810977](images/image-20260625121810977.png)

觀察到，渲染的圖結構中，呼叫子圖的節點內部沒有展開子圖拓撲結構。這一點很好理解，無狀態模式的子圖內部狀態是不可訪問的，沒有展開的必要。

當前場景下，子圖的 **`clean_text`** 可以記錄歷史呼叫的處理結果，如果是有狀態的，多次呼叫父圖時，最終結果會重複，而當前無狀態，不會重複。

作為對比，檢視下一節的有狀態案例。

##### 12.2.2.3.2. 作為對比的有狀態案例

本節案例為 **`Per-thread`** 模式，和上一節唯一的區別在於子圖編譯時的 **`checkpointer`** 取值由原先的 **`False`** 替換為 **`True`**

**示例如下**

```python
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

# 構建子圖
class SubgraphState(TypedDict):
    raw_text: str
    clean_texts: Annotated[list[str], add]

def strip_node(state: SubgraphState) -> SubgraphState:
    raw_text = state["raw_text"]
    clean_text = raw_text.strip()

    return {
        "clean_texts": [clean_text]
    }

builder = StateGraph(state_schema=SubgraphState)
builder.add_node("strip_node", strip_node)
builder.add_edge(START, "strip_node")
builder.add_edge("strip_node", END)

subgraph = builder.compile(checkpointer=True)

# 構建父圖
class ParentState(TypedDict):
    input_texts: list[str]
    output_texts: Annotated[list[str], add]

def call_subgraph(state: ParentState) -> ParentState:
    input_texts = state["input_texts"]

    output_texts = []
    for input_text in input_texts:
        res = subgraph.invoke({"raw_text": input_text})
        output_texts += res["clean_texts"]

    return {
        "output_texts": output_texts
    }

builder = StateGraph(state_schema=ParentState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "stateless_test"}}

first_response = parent_graph.invoke(
    {
        "input_texts": ["  LangGraph 真有意思 ", "  我喜歡 LangChain "]
    },
    config = config
)
print("=" * 30, "-> 第一次執行結果 <-", "=" * 30)
print(first_response)

second_response = parent_graph.invoke(
    {
        "input_texts": ["  Hello, LangGraph  ", "  Hello, LangChain "]
    },
    config = config
)
print("=" * 30, "-> 第二次執行結果 <-", "=" * 30)
print(second_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
============================== -> 第一次執行結果 <- ==============================
{'input_texts': ['  LangGraph 真有意思 ', '  我喜歡 LangChain '], 'output_texts': ['LangGraph 真有意思', '我喜歡 LangChain']}
============================== -> 第二次執行結果 <- ==============================
{'input_texts': ['  Hello, LangGraph  ', '  Hello, LangChain '], 'output_texts': ['LangGraph 真有意思', '我喜歡 LangChain', 'LangGraph 真有意思', 'Hello, LangGraph', '我喜歡 LangChain', 'Hello, LangChain']}
```

![image-20260625122230644](images/image-20260625122230644.png)

拓撲結構中的 **`call_subgraph`** 節點內部展開了子圖的拓撲結構

並且，父圖第二次呼叫結果的 **`output_texts`** 元素出現了重複。

#### 12.2.2.4. `Per-invocation`和`Per-thread`的設計哲學

預設子圖檢查點名稱空間為 `<節點名稱>:<任務ID>`。兩種模式的核心差異在於對 `<任務ID>` 的處理：

| 維度 | **`Per-invocation`** | **`Per-thread`** |
|:---|:---|:---|
| 名稱空間 | `<節點名稱>:<任務ID>` | `<節點名稱>`（去掉 `:<任務ID>`） |
| 設計意圖 | `<任務ID>` 每次不同 → 每次呼叫狀態獨立 | `<節點名稱>` 不變 → 跨多次呼叫狀態連續 |
| 同節點多次呼叫 | `:<任務ID>\|1`, `:<任務ID>\|2` … | `\|1`, `\|2` … |
| 注意事項 | — | 呼叫順序變化會導致檢查點歷史相互干擾；`get_state_history()` 存在 Bug，父圖檢查點仍記錄 `:<任務ID>` 格式，需額外處理 |

#### 12.2.2.5. 總結

| 特性                | **`Per-invocation (default)`** | **`Per-thread`**  | **`Stateless`** |
| :------------------ | :----------------------------- | :---------------- | :-------------- |
| **`checkpointer=`** | **`None`**                     | **`True`**        | **`False`**     |
| 中斷                | ✅                              | ✅                 | ❌               |
| 多輪對話            | ❌                              | ✅                 | ❌               |
| 多次呼叫不同子圖    | ✅                              | ⚠️最好透過節點隔離 | ✅               |
| 多次呼叫相同子圖    | ✅                              | ❌子圖歷史相互干擾 | ✅               |
| 觀測子圖檢查點快照  | ⚠️可以觀測，但每次呼叫獨立      | ✅                 | ❌               |

## 12.3. 子圖流式執行

只需要在父圖呼叫 **`stream`** 時傳遞 **`subgraphs=True`** 即可，這樣父圖和子圖的流資料都會匯入同一個流佇列，再透過名稱空間區分來源。

**需要注意的是**：**`subgraphs=True`** 是在原有父圖流資料的基礎上，**額外加入子圖內部產生的流資料**，並不會用子圖資料替代父圖資料。它會同時流式返回父圖和所有子圖的輸出。

### 12.3.1. 分析`chunk`格式

**`chunk`** 格式為

```python
(namespace, stream_mode, data)
```

此處的名稱空間不同於檢查點名稱空間，是流處理內部專門用於區分父圖和子圖流資料的欄位。

我們透過模式為 **`updates`** 的簡單案例檢視資料格式

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 構建子圖
class SubgraphState(TypedDict):
    raw_text: str # 未清洗文字
    stripped_text: str # 去除收尾空格的文字
    punctuated_text: str # 句尾新增句號的文字

def subgraph_strip_node(state: SubgraphState) -> SubgraphState:
    raw_text = state["raw_text"]
    stripped_text = raw_text.strip()

    return {
        "stripped_text": stripped_text
    }

def subgraph_punctuate_node(state: SubgraphState) -> SubgraphState:
    stripped_text = state["stripped_text"]
    punctuated_text = stripped_text + "。"

    return {
        "punctuated_text": punctuated_text
    }

builder = StateGraph(state_schema=SubgraphState)
builder.add_node("subgraph_strip_node", subgraph_strip_node)
builder.add_node("subgraph_punctuate_node", subgraph_punctuate_node)

builder.add_edge(START, "subgraph_strip_node")
builder.add_edge("subgraph_strip_node", "subgraph_punctuate_node")
builder.add_edge("subgraph_punctuate_node", END)

subgraph = builder.compile()

# 構建父圖
class ParentState(TypedDict):
    input_text: str # 輸入的未清洗的文字
    cleaned_text: str # 清洗後的文字

def call_subgraph(state: ParentState) -> ParentState:
    input_text = state["input_text"]

    res = subgraph.invoke({"raw_text": input_text})
    cleaned_text = res["punctuated_text"]
    return {
        "cleaned_text": cleaned_text
    }

builder = StateGraph(state_schema=ParentState)
builder.add_node("call_subgraph", call_subgraph)

builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

parent_graph = builder.compile()

input_text = "   LangGraph 真有意思        "
for chunk in parent_graph.stream(
    {"input_text": input_text},
    subgraphs=True,
    stream_mode=["updates"]
):
    print(chunk)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
(
    (
        'call_subgraph:4daa7290-d5c9-ae96-849e-d2f1dafadd17',
    ),
    'updates',
    {
        'subgraph_strip_node': {
            'stripped_text': 'LangGraph 真有意思'
        }
    }
)
(
    (
        'call_subgraph:4daa7290-d5c9-ae96-849e-d2f1dafadd17',
    ),
    'updates',
    {
        'subgraph_punctuate_node': {
            'punctuated_text': 'LangGraph 真有意思。'
        }
    }
)
(
    (),
    'updates',
    {
        'call_subgraph': {
            'cleaned_text': 'LangGraph 真有意思。'
        }
    }
)
```

![image-20260625143710651](images/image-20260625143710651.png)

**流資料名稱空間規則**：

| 來源 | 名稱空間 | 備註 |
|:---|:---|:---|
| 父圖 | `()`（空元組） | |
| 子圖（常規） | `(<父圖節點名>:<父圖任務ID>,)` | |
| 子圖（Per-thread） | `(<父圖節點名>,)` | 與檢查點名稱空間一致 |

### 12.3.2. 多輪對話訊息流處理

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek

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

# 構建子圖
class SubgraphState(MessagesState):
    system_prompt: SystemMessage

def llm_mode(state: SubgraphState) -> SubgraphState:
    system_prompt = state["system_prompt"]
    messages = state["messages"]

    response = model.invoke([system_prompt] + messages)
    return {
        "messages": [response]
    }

builder = StateGraph(state_schema=SubgraphState)
builder.add_node("llm_mode", llm_mode)
builder.add_edge(START, "llm_mode")
builder.add_edge("llm_mode", END)

subgraph = builder.compile(checkpointer=True)

# 構建父圖
class ParentState(TypedDict):
    user_input: str
    assistant_response: str

def call_subgraph(state: ParentState) -> ParentState:
    user_input = state["user_input"]

    response = subgraph.invoke(
        {
            "system_prompt": SystemMessage("你是個善解人意的助手"),
            "messages": [HumanMessage(user_input)]
        }
    )

    assistant_response = response["messages"][-1].content

    return {
        "assistant_response": assistant_response
    }

builder = StateGraph(state_schema=ParentState)
builder.add_node("call_subgraph", call_subgraph)
builder.add_edge(START, "call_subgraph")
builder.add_edge("call_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "subgraph_stream_test"}}

print("\n", "=" * 30, "-> 第一次執行結果 <-", "=" * 30)
# chunk 形如
# (('call_subgraph',), 'messages', (AIMessageChunk(content='', additional_kwargs={}, response_metadata={'model_provider': 'deepseek'}, id='lc_run--019efd65-c54e-7012-912e-29ff4f84328e', tool_calls=[], invalid_tool_calls=[], tool_call_chunks=[]), {'thread_id': 'subgraph_stream_test', 'langgraph_step': 1, 'langgraph_node': 'llm_mode', 'langgraph_triggers': ('branch:to:llm_mode',), 'langgraph_path': ('__pregel_pull', 'llm_mode'), 'langgraph_checkpoint_ns': 'call_subgraph|llm_mode:55577c3e-22da-877a-c77b-f16bdbcd2c6c', 'checkpoint_ns': 'call_subgraph:9c469391-f094-1c1b-c5d7-6578f1603151', 'ls_provider': 'deepseek', 'ls_model_name': 'deepseek-v4-flash', 'ls_model_type': 'chat', 'ls_temperature': None}))
for chunk in parent_graph.stream(
    {
        "user_input": "花兒為什麼這樣紅？"
    },
    config=config,
    subgraphs=True,
    stream_mode=["messages"]
):
    print(chunk[2][0].content, end="", flush=True)

print("\n", "=" * 30, "-> 第二次執行結果 <-", "=" * 30)
for chunk in parent_graph.stream(
    {
        "user_input": "剛才我們聊了什麼？"
    },
    config=config,
    subgraphs=True,
    stream_mode=["messages"]
):
    print(chunk[2][0].content, end="", flush=True)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python

 ============================== -> 第一次執行結果 <- ==============================
“花兒為什麼這樣紅”是一個經典的問題，可以從不同角度來理解：

1. **自然科學的視角**：花朵的顏色主要由花瓣中的色素決定，尤其是**花青素**（anthocyanins）。花青素在酸性環境下呈現紅色，在鹼性環境下偏向藍色。某些花朵（如玫瑰、山茶花）細胞液偏酸性，因此吸收陽光中的藍綠光，反射紅光，讓我們看到鮮豔的紅色。此外，紅色也能吸引蜂鳥等傳粉動物，幫助植物繁殖。

2. **文化藝術的視角**：這是一首傳唱已久的中國民歌（《花兒為什麼這樣紅》），由雷振邦作曲，是電影《冰山上的來客》的插曲。歌詞用“花兒”比喻純潔、熱烈的情感，紅色象徵著愛情、勇氣或革命的赤誠。

3. **詩意隱喻**：就像“花兒為什麼這樣紅”可以指代生命的熱情、青春的綻放，或者經風雨後更加絢爛的堅韌。紅色的花朵也常被賦予“美好而短暫”的哲學意味。

如果你指的是特定語境（比如學生物的朋友、教孩子、寫賞析），我可以把回答調整得更具體。🌹
 ============================== -> 第二次執行結果 <- ==============================
我們剛才聊了“花兒為什麼這樣紅”這個話題。我分別從自然科學（花青素與酸鹼性）、文化藝術（經典民歌《花兒為什麼這樣紅》）以及詩意隱喻三個角度做了解答。如果你有更多想深入的方向，隨時告訴我～
```

實際測試可以看到模型返回的訊息是 **逐`token`** 返回的。

![image-20260625143740875](images/image-20260625143740875.png)

## 12.4. 子圖動態路由

在子圖中可以透過 **`Command`** 動態路由到父圖節點，只要將引數 **`graph`** 的值設定為 **`Command.PARENT`** 即可，如下所示

```python
return Command(
    update={
        "fruits": fruits,
        "vegetables": vegetables
    },
    goto="router_node",
    graph=Command.PARENT
)
```

 **示例如下**

```python
from operator import add
from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver

from langchain.messages import HumanMessage, SystemMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

from loguru import logger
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

class StructuredType(TypedDict):
    fruits: Annotated[
        list[str],
        "水果名稱序列"
    ]
    vegetables: Annotated[
        list[str],
        "蔬菜名稱序列"
    ]

model_with_structure = model.with_structured_output(schema=StructuredType)

# 構建子圖
# 構建結構化抽取子圖
class ExtractState(TypedDict):
    user_input: str
    fruits: list[str]
    vegetables: list[str]

def extract_node(state: ExtractState) -> Command:
    user_input = state["user_input"]
    messages = [
        SystemMessage("你是個結構化資訊提取器，根據使用者輸入抽取結構化資訊"),
        HumanMessage(user_input)
    ]

    response = model_with_structure.invoke(messages)
    logger.info("結構化子圖給出的 response: {}", response)

    fruits = response.get("fruits") or []
    vegetables = response.get("vegetables") or []

    return Command(
        update={
            "fruits": fruits,
            "vegetables": vegetables
        },
        goto="router_node",
        graph=Command.PARENT
    )

builder = StateGraph(state_schema=ExtractState)
builder.add_node("extract_node", extract_node)
builder.add_edge(START, "extract_node")

extract_subgraph = builder.compile(checkpointer=False)

# 構建水果子圖
class FruitState(MessagesState):
    system_prompt: SystemMessage

def fruit_node(state: FruitState) -> FruitState:
    system_prompt = state["system_prompt"]
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫水果子圖的 fruit_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=[system_prompt] + messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=FruitState)
builder.add_node("fruit_node", fruit_node)
builder.add_edge(START, "fruit_node")
builder.add_edge("fruit_node", END)

fruit_subgraph = builder.compile(checkpointer=True)

# 構建蔬菜子圖
class VegetableState(MessagesState):
    system_prompt: SystemMessage

def vegetable_node(state: VegetableState) -> VegetableState:
    system_prompt = state["system_prompt"]
    messages = state["messages"]
    logger.info("=" * 30)
    logger.info("呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: ")
    for index, message in enumerate(messages, start=1):
        logger.opt(colors=True).info(
            "\n<cyan><bold>[訊息 {}]</bold></cyan>\n"
            "<yellow>型別：</yellow><magenta>{}</magenta>\n"
            "<yellow>內容：</yellow><green>{}</green>",
            index,
            message.type,
            message.content
        )
    logger.info("=" * 30)
    response = model.invoke(input=[system_prompt] + messages)
    ai_msg = AIMessage(content=response.content)

    return {
        "messages": [ai_msg]
    }

builder = StateGraph(state_schema=VegetableState)
builder.add_node("vegetable_node", vegetable_node)
builder.add_edge(START, "vegetable_node")
builder.add_edge("vegetable_node", END)

vegetable_subgraph = builder.compile(checkpointer=True)

# 構建父圖
class OverAllState(TypedDict):
    user_input: str
    fruits: list[str]
    vegetables: list[str]
    fruit_introduction: Annotated[list[str], add]
    vegetable_introduction: Annotated[list[str], add]

def call_fruit_subgraph(state: OverAllState) -> OverAllState:
    system_prompt = SystemMessage("用最簡短的話介紹使用者給出的水果")
    fruits = state["fruits"]
    human_message = HumanMessage(str(fruits))

    fruit_response = fruit_subgraph.invoke(
        {
            "system_prompt": system_prompt,
            "messages": [human_message]
        }
    )
    fruit_introduction = fruit_response["messages"][-1].content

    return {
        "fruit_introduction": [fruit_introduction]
    }

def call_vegetable_subgraph(state: OverAllState) -> OverAllState:
    system_prompt = SystemMessage("用最簡短的話介紹使用者給出的蔬菜")
    vegetables = state["vegetables"]
    human_message = HumanMessage(str(vegetables))

    vegetable_response = vegetable_subgraph.invoke(
        {
            "system_prompt": system_prompt,
            "messages": [human_message]
        }
    )
    vegetable_introduction = vegetable_response["messages"][-1].content

    return {
        "vegetable_introduction": [vegetable_introduction]
    }

def router_node(
    state: OverAllState
) -> Command[
    Literal[
        "call_fruit_subgraph",
        "call_vegetable_subgraph",
        END
    ]
]:
    target_nodes = []
    fruits = state["fruits"]
    vegetables = state["vegetables"]

    if fruits:
        target_nodes.append("call_fruit_subgraph")

    if vegetables:
        target_nodes.append("call_vegetable_subgraph")

    if not target_nodes:
        target_nodes.append(END)

    return Command(
        goto=target_nodes
    )

builder = StateGraph(state_schema=OverAllState)
builder.add_node("call_fruit_subgraph", call_fruit_subgraph)
builder.add_node("call_vegetable_subgraph", call_vegetable_subgraph)
builder.add_node(
    "extract_subgraph",
    extract_subgraph,
    destinations=("router_node", )
)
builder.add_node("router_node", router_node)

builder.add_edge(START, "extract_subgraph")
builder.add_edge("call_fruit_subgraph", END)
builder.add_edge("call_vegetable_subgraph", END)

checkpointer = InMemorySaver()
parent_graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "dynamic_router_test"}}

first_response = parent_graph.invoke(
    {
        "user_input": "介紹一下蘋果"
    },
    config = config
)
print("=" * 30, "-> 第一次執行結果 <-", "=" * 30)
print(first_response)

second_response = parent_graph.invoke(
    {
        "user_input": "介紹一下西蘭苔和榴蓮"
    },
    config = config
)
print("=" * 30, "-> 第二次執行結果 <-", "=" * 30)
print(second_response)

from IPython.display import display, Image
display(
    Image(
        parent_graph
        .get_graph(xray=True)
        .draw_mermaid_png()
    )
)
```

**執行結果如下**

```python
2026-06-25 16:20:26.770 | INFO     | __main__:extract_node:50 - 結構化子圖給出的 response: {'fruits': ['蘋果']}
2026-06-25 16:20:26.773 | INFO     | __main__:fruit_node:77 - ==============================
2026-06-25 16:20:26.773 | INFO     | __main__:fruit_node:78 - 呼叫水果子圖的 fruit_node 節點，當前的 messages: 
2026-06-25 16:20:26.774 | INFO     | __main__:fruit_node:80 - 
[訊息 1]
型別：human
內容：['蘋果']
2026-06-25 16:20:26.774 | INFO     | __main__:fruit_node:88 - ==============================
============================== -> 第一次執行結果 <- ==============================
{'user_input': '介紹一下蘋果', 'fruits': ['蘋果'], 'vegetables': [], 'fruit_introduction': ['蘋果，是一種常見且營養豐富的水果，口感脆甜。'], 'vegetable_introduction': []}
2026-06-25 16:20:29.216 | INFO     | __main__:extract_node:50 - 結構化子圖給出的 response: {'fruits': ['榴蓮'], 'vegetables': ['西蘭苔']}
2026-06-25 16:20:29.221 | INFO     | __main__:vegetable_node:110 - ==============================
2026-06-25 16:20:29.223 | INFO     | __main__:vegetable_node:111 - 呼叫蔬菜子圖的 vegetable_node 節點，當前的 messages: 
2026-06-25 16:20:29.224 | INFO     | __main__:vegetable_node:113 - 
[訊息 1]
型別：human
內容：['西蘭苔']
2026-06-25 16:20:29.225 | INFO     | __main__:vegetable_node:121 - ==============================
2026-06-25 16:20:29.225 | INFO     | __main__:fruit_node:77 - ==============================
2026-06-25 16:20:29.229 | INFO     | __main__:fruit_node:78 - 呼叫水果子圖的 fruit_node 節點，當前的 messages: 
2026-06-25 16:20:29.229 | INFO     | __main__:fruit_node:80 - 
[訊息 1]
型別：human
內容：['蘋果']
2026-06-25 16:20:29.230 | INFO     | __main__:fruit_node:80 - 
[訊息 2]
型別：ai
內容：蘋果，是一種常見且營養豐富的水果，口感脆甜。
2026-06-25 16:20:29.230 | INFO     | __main__:fruit_node:80 - 
[訊息 3]
型別：human
內容：['榴蓮']
2026-06-25 16:20:29.230 | INFO     | __main__:fruit_node:88 - ==============================
============================== -> 第二次執行結果 <- ==============================
{'user_input': '介紹一下西蘭苔和榴蓮', 'fruits': ['榴蓮'], 'vegetables': ['西蘭苔'], 'fruit_introduction': ['蘋果，是一種常見且營養豐富的水果，口感脆甜。', '榴蓮，一種氣味濃郁的熱帶水果，外有硬刺，果肉軟糯香甜。'], 'vegetable_introduction': ['西蘭苔是西蘭花和芥蘭的雜交蔬菜，口感脆嫩，營養豐富。']}
```

![image-20260625162222754](images/image-20260625162222754.png)

**要點**：

1. 子圖的返回值型別註解 **`Command`** 不能用 **`Command[Literal["router_node"]]`** 這樣的形式，因為子圖並不知道 **`router_node`** 節點，無法透過靜態型別校驗，將報錯

   ```python
   ValueError: Found edge ending at unknown node `router_node`
   ```

2. 為了在渲染圖結構時能正確識別節點之間的關係，在新增子圖節點時透過 **`destinations`** 宣告下游節點，如下

   ```python
   builder.add_node(
       "extract_subgraph",
       extract_subgraph,
       destinations=("router_node", )
   )
   ```

   不加 **`destinations`** 不會影響動態路由，只是會導致渲染的圖結構不能正確描繪拓撲結構。

3. 定義了三個子圖

   1. **`extract_subgraph`**：負責從使用者輸入抽取結構化資訊，應該是無狀態的
   2. **`fruit_subgraph`**：水果專家，狀態累積，用 **`Per-thread`** 模式
   3. **`vegetable_subgraph`**：蔬菜專家，狀態累積，用 **`Per-thread`** 模式

4. 父圖直接將 **`extract_subgraph`** 作為節點，透過共享的 **`user_input`**、**`fruits`**、**`vegetables`** 實現父子圖通訊

   - **`user_input`**：使用者輸入，每次重置，**`Reducer`** 採取預設的覆蓋策略
   - **`fruits`**：抽取的水果資訊，只和本次輸入有關，每次重置，**`Reducer`** 採取預設的覆蓋策略
   - **`vegetables`**：抽取的蔬菜資訊，只和本次輸入有關，每次重置，**`Reducer`** 採取預設的覆蓋策略

5. 父圖狀態

   - **`fruit_introduction`**：歷史的所有水果介紹，採用 **`add`** 聚合，隨著呼叫次數的增加不斷累加
   - **`vegetable_introduction`**：歷史的所有蔬菜介紹，採用 **`add`** 聚合，隨著呼叫次數的增加不斷累加

## 12.5. `LangChain Agent`和`LangGraph`圖的關係

1. **`LangChain Agent`** 本質上就是 **`LangGraph`** 狀態圖
2. **`LangChain Agent`** 的多 **`Agent`** 模式本質上就是 **`LangGraph`** 的父子圖巢狀結構，所以我們在本章介紹的 **`LangGraph`** 的巢狀圖的各種特性都適用於 **`LangChain`** 的多 **`Agent`** 模式
3. **`DeepAgents`** 對 **`LangChain`** 和 **`LangGraph`** 進行了更高層的封裝，它提供了便捷的多 **`Agent`** 介面，關於多 **`Agent`** 的內容請參考相關教程，本課程不再贅述。

# 13. 執行圖設計模式

## 13.1. 概述

**`LangGraph`** 官方總結了常用的狀態圖設計模式，如下

| 模式                      | 圖結構                    | 執行時動態性 | 核心 `LangGraph` 能力                         |
| ------------------------- | ------------------------- | ------------ | --------------------------------------------- |
| **`Prompt Chaining`**     | 順序鏈                    | 低           | 靜態邊、條件邊                                |
| **`Parallelization`**     | 固定 **`Fan-out/Fan-in`** | 低           | 並行超步、匯聚                                |
| **`Routing`**             | 條件分支                  | 中           | 結構化輸出、條件邊                            |
| **`Orchestrator-worker`** | 動態 **`Fan-out/Fan-in`** | 高           | **`Send`**、**`WorkerState`**、**`Reducer`**  |
| **`Evaluator-optimizer`** | 反饋迴圈                  | 中           | 條件邊、迴圈、反饋狀態                        |
| **`Agent`**               | 自主決策迴圈              | 最高         | **`MessagesState`**、工具呼叫、**`ToolNode`** |

## 13.2. 實現

### 13.2.1. `Prompt Chaining`：提示詞鏈

#### 13.2.1.1. 核心思想

將一個複雜任務拆分成若干個順序執行的小任務：

```text
輸入
 ↓
任務 A
 ↓
任務 B
 ↓
任務 C
 ↓
輸出
```

後一個節點依賴前一個節點的結果。

適合：

* 翻譯 → 校對 → 潤色
* 生成內容 → 檢查一致性 → 修訂
* 提取資訊 → 分類 → 格式化
* 需求分析 → 生成程式碼 → 程式碼解釋

官方示例是：

```text
生成笑話
   ↓
檢查是否合格
  ├─ 合格 → END
  └─ 不合格 → 改進笑話 → 最終潤色 → END
```

所以 **`Prompt Chaining`** 不一定只是簡單的直線，也可以在中間加入一個 **`Gate`，質量門控節點**。

**`Prompt Chaining`** 的核心是：

> **將複雜任務拆解為可獨立驗證的階段，並把每一階段的結果記錄下來向後傳遞。**

它的優點是執行過程穩定且易於除錯；缺點是流程固定，無法處理未知數量或高度動態的任務。

#### 13.2.1.2. 示例

**示例如下**

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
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

# 圖狀態
class OverAllState(TypedDict):
    topic: str
    joke: str
    improved_joke: str
    final_joke: str

# 節點
def generate_joke(state: OverAllState) -> OverAllState:
    """第一次呼叫大模型，生成初始笑話"""

    msg = model.invoke(
        [HumanMessage(content=f"寫一個關於“{state['topic']}”的簡短笑話")]
    )
    return {"joke": msg.content}

def check_punchline(state: OverAllState) -> Literal["pass", "no_pass"]:
    """判斷笑話中是否包含包袱"""

    # 簡單判斷：笑話中是否包含問號或感嘆號
    if "?" in state["joke"] or "!" in state["joke"]:
        return "pass"
    return "no_pass"

def improve_joke(state: OverAllState) -> OverAllState:
    """第二次呼叫大模型，透過新增雙關語改進笑話"""

    msg = model.invoke(
        [HumanMessage(content=f"透過新增雙關語，讓下面這個笑話變得更有趣：\n{state['joke']}")]
    )
    return {"improved_joke": msg.content}

def polish_joke(state: OverAllState) -> OverAllState:
    """第三次呼叫大模型，對笑話進行最終潤色"""

    msg = model.invoke(
        [HumanMessage(content=f"為下面這個笑話新增一個出人意料的反轉：\n{state['improved_joke']}")]
    )
    return {"final_joke": msg.content}

# 構建工作流
builder = StateGraph(state_schema=OverAllState)

# 新增節點
builder.add_node("generate_joke", generate_joke)
builder.add_node("improve_joke", improve_joke)
builder.add_node("polish_joke", polish_joke)

# 新增邊，連線各個節點
builder.add_edge(START, "generate_joke")
builder.add_conditional_edges(
    "generate_joke",
    check_punchline,
    {
        "no_pass": "improve_joke",
        "pass": END,
    },
)
builder.add_edge("improve_joke", "polish_joke")
builder.add_edge("polish_joke", END)

# 編譯工作流
graph = builder.compile()

# 呼叫工作流
response = graph.invoke({"topic": "貓"})
print(response)

# 繪製拓撲結構
from IPython.display import display
display(graph)
```

**執行結果如下**

```python
{
    'topic': '貓',
    'joke': '一隻貓去面試，面試官問：“你有什麼特長？”  \n貓淡定地回答：“我能用尾巴畫圓。”  \n面試官驚訝：“真的嗎？演示一下。”  \n貓轉身，尾巴甩了幾下，畫出一個完美的圓。  \n面試官鼓掌：“太好了！你被錄取了！”  \n第二天，貓上班了，發現它被送到了數學實驗室——負責畫π。',
    'improved_joke': '加了一點數學梗和雙關後，版本如下：\n\n---\n\n一隻貓去面試，面試官問：“你有什麼特長？”  \n貓淡定地回答：“我能用尾巴畫圓。”  \n面試官驚訝：“真的嗎？演示一下。”  \n貓轉身，尾巴甩了幾下，畫出一個完美的圓。  \n面試官鼓掌：“太好了！你被錄取了！”  \n\n第二天，貓上班了，發現它被送到了數學實驗室——**負責畫π**。  \n\n貓嘆了口氣，說：“**原來我的‘圓’滿人生，終究逃不過π的‘鼠’命。”**  \n\n（雙關解析：  \n1. “π”音同“派”，既指圓周率，也暗示“被派遣”去畫圓。  \n2. “鼠命”諧音“宿命”，同時貓抓老鼠，這裡暗指貓被困在數學“鼠”洞（無限不迴圈小數）裡，永遠畫不完。）',
    'final_joke': '---\n\n**反轉版：**  \n第二天，貓上班了，發現它被送到了數學實驗室——**負責畫π**。  \n\n貓嘆了口氣，說：“原來我的‘圓’滿人生，終究逃不過π的‘鼠’命。”  \n\n話音剛落，實驗室主任推門進來，是個戴眼鏡的倉鼠。倉鼠拍了拍貓的尾巴，微笑道：“別擔心，我們用的是**有理數**——你每天只用畫前100位，剩下的**無限迴圈**，由我們**鼠**類負責演算。”  \n\n貓愣了一下，突然跳起來：“等等！你是說——我畫圓，你們算剩下的尾巴？”  \n\n倉鼠點頭：“對，這叫……**π的‘分工’合作**。”  \n\n貓沉默三秒，忽然掏出手機：“那我得先給抓老鼠的同行打個電話——告訴他們，**‘有理’走遍天下，無理寸步難行**。”  \n\n（雙關補充：  \n1. **“有理數”** 雙關：既指數學上有理數（可終止或迴圈），也暗示“有道理的反轉”——貓的“無限宿命”被倉鼠強行打斷。  \n2. **“剩下的尾巴”** 雙關：貓的尾巴畫圓，但倉鼠們負責“補完”無限小數，字面與數學雙關。  \n3. **“有理走遍天下”** 化用俗語，暗諷“有理數”才是貓的出路，而“無理”的π已變成職場協作梗。）'
}
```

![image-20260625180419653](images/image-20260625180419653.png)

---

### 13.2.2. `Parallelization`：並行化

#### 13.2.2.1. 核心思想

把相互獨立的任務同時執行，最後彙總結果：

```text
                 ┌→ 任務 A ─┐
輸入 → Fan-out ──┼→ 任務 B ─┼→ 聚合 → 輸出
                 └→ 任務 C ─┘
```

官方將並行化分成兩種用途：

1. **任務拆分**
   * 一個節點檢查關鍵詞
   * 一個節點檢查格式
   * 一個節點檢查事實準確性
   
2. **多次獨立判斷**
   * 多個模型或多個提示詞分別評分
   * 最後投票、平均或綜合判斷

前者主要提升速度，後者主要提升置信度。

#### 13.2.2.2. 示例

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek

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

# 圖狀態
class OverAllState(TypedDict):
    topic: str
    joke: str
    story: str
    poem: str
    combined_output: str

# 節點
def call_model_1(state: OverAllState) -> OverAllState:
    """第一次呼叫大模型，生成笑話"""

    msg = model.invoke(
        [HumanMessage(content=f"寫一個關於“{state['topic']}”的簡短的笑話")]
    )
    return {"joke": msg.content}

def call_model_2(state: OverAllState) -> OverAllState:
    """第二次呼叫大模型，生成故事"""

    msg = model.invoke(
        [HumanMessage(content=f"寫一個關於“{state['topic']}”的簡短的故事")]
    )
    return {"story": msg.content}

def call_model_3(state: OverAllState) -> OverAllState:
    """第三次呼叫大模型，生成詩歌"""

    msg = model.invoke(
        [HumanMessage(content=f"寫一首關於“{state['topic']}”的簡短的詩")]
    )
    return {"poem": msg.content}

def aggregator(state: OverAllState) -> OverAllState:
    """將笑話、故事和詩歌合併為單一輸出"""

    combined = f"下面是一個關於“{state['topic']}”的故事、笑話和詩歌！\n\n"
    combined += f"故事：\n{state['story']}\n\n"
    combined += f"笑話：\n{state['joke']}\n\n"
    combined += f"詩歌：\n{state['poem']}"
    return {"combined_output": combined}

# 構建工作流
builder = StateGraph(state_schema=OverAllState)

# 新增節點
builder.add_node("call_model_1", call_model_1)
builder.add_node("call_model_2", call_model_2)
builder.add_node("call_model_3", call_model_3)
builder.add_node("aggregator", aggregator)

# 新增邊，連線各個節點
builder.add_edge(START, "call_model_1")
builder.add_edge(START, "call_model_2")
builder.add_edge(START, "call_model_3")
builder.add_edge(["call_model_1", "call_model_2", "call_model_3"], "aggregator")
builder.add_edge("aggregator", END)

graph = builder.compile()

# 呼叫工作流
response = graph.invoke({"topic": "貓"})
print(response)

from IPython.display import display
display(graph)
```

**執行結果如下**

```python
{
    'topic': '貓',
    'joke': '“為什麼貓總是贏不了電腦遊戲？”\n“因為滑鼠（鼠）一出現，它就光顧著抓屏（螢幕）了……”',
    'story': '# 貓的故事\n\n老張退休那年，在樓下撿到一隻瘦骨嶙峋的橘貓。\n\n他本不愛貓，但看它可憐，便每天在樓道口放一碗剩飯。貓很警惕，非要等他走遠了才肯吃。就這樣餵了三個月，貓終於允許他靠近一臂的距離。\n\n半年後的一天夜裡，老張突發心梗，倒在客廳地板上，手機摔在茶几底下，怎麼也夠不著。意識模糊間，他感到一團溫熱的東西貼上了他的胸口——是那隻橘貓。它不知怎麼鑽進了他家門。\n\n貓用頭蹭他的手，蹭他的臉，見他沒反應，便衝進屋裡的每一個房間，歇斯底里地叫。最後它跳上窗臺，用爪子瘋狂拍打玻璃，叫聲驚動了樓下乘涼的鄰居。\n\n120趕到時，老張已經在地上躺了將近一個小時。醫生說，再晚十分鐘，就懸了。\n\n出院後，橘貓正式住進了老張家。老張給它取名“富貴”，逢人就說：“我家富貴啊，有九條命，分了我一條。”\n\n富貴永遠聽不懂這些話。它只是每天黃昏，準時跳上老張的膝蓋，把一團溫暖塞進他的懷裡，呼嚕呼嚕地睡去。',
    'poem': '## 《貓》\n\n黃昏被毛茸茸地踩碎，\n肚皮起伏如鐘擺，\n眼睫間，星辰墜落。\n當琥珀瞳孔轉動，\n整片夜色都來蜷臥。',
    'combined_output': '下面是一個關於“貓”的故事、笑話和詩歌！\n\n故事：\n# 貓的故事\n\n老張退休那年，在樓下撿到一隻瘦骨嶙峋的橘貓。\n\n他本不愛貓，但看它可憐，便每天在樓道口放一碗剩飯。貓很警惕，非要等他走遠了才肯吃。就這樣餵了三個月，貓終於允許他靠近一臂的距離。\n\n半年後的一天夜裡，老張突發心梗，倒在客廳地板上，手機摔在茶几底下，怎麼也夠不著。意識模糊間，他感到一團溫熱的東西貼上了他的胸口——是那隻橘貓。它不知怎麼鑽進了他家門。\n\n貓用頭蹭他的手，蹭他的臉，見他沒反應，便衝進屋裡的每一個房間，歇斯底里地叫。最後它跳上窗臺，用爪子瘋狂拍打玻璃，叫聲驚動了樓下乘涼的鄰居。\n\n120趕到時，老張已經在地上躺了將近一個小時。醫生說，再晚十分鐘，就懸了。\n\n出院後，橘貓正式住進了老張家。老張給它取名“富貴”，逢人就說：“我家富貴啊，有九條命，分了我一條。”\n\n富貴永遠聽不懂這些話。它只是每天黃昏，準時跳上老張的膝蓋，把一團溫暖塞進他的懷裡，呼嚕呼嚕地睡去。\n\n笑話：\n“為什麼貓總是贏不了電腦遊戲？”\n“因為滑鼠（鼠）一出現，它就光顧著抓屏（螢幕）了……”\n\n詩歌：\n## 《貓》\n\n黃昏被毛茸茸地踩碎，\n肚皮起伏如鐘擺，\n眼睫間，星辰墜落。\n當琥珀瞳孔轉動，\n整片夜色都來蜷臥。'
}
```

![image-20260625180443516](images/image-20260625180443516.png)

---

### 13.2.3. `Routing`：路由

#### 13.2.3.1. 核心思想

先識別輸入型別，再把請求送到專門的處理流程：

```text
                    ┌→ 退款流程
輸入 → 路由判斷節點 ─┼→ 售價諮詢流程
                    └→ 商品推薦流程
```

它適合不同型別請求需要不同處理邏輯的場景，例如：

* 售前、售後、退款分類
* 普通問答、程式碼生成、資料分析
* 文字、圖片、音訊請求分類
* 不同領域知識庫的選擇

#### 13.2.3.2. 設計原則

最佳實踐：

* **`LLM` 節點**負責語義判斷；
* **路由函式**負責把結構化結果對映到節點；
* **業務節點**負責真正處理任務。

不要讓路由 LLM 直接返回任意節點名，否則模型輸出和圖結構會過度耦合，也難以進行型別檢查和異常兜底。

#### 13.2.3.3. 示例

**示例如下**

```python
from pydantic import BaseModel, Field
from typing import Literal
from langchain.messages import HumanMessage, SystemMessage

from langchain_deepseek import ChatDeepSeek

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

# 定義用於結構化輸出的 Schema，作為路由判斷依據
class Route(BaseModel):
    step: Literal["poem", "story", "joke"] = Field(
        None,
        description="路由流程中的下一執行步驟",
    )

# 為大模型新增結構化輸出能力
router = model.with_structured_output(Route)

# 圖狀態
class OverAllState(TypedDict):
    input: str
    decision: str
    output: str

# 節點
def model_call_1(state: OverAllState) -> OverAllState:
    """生成故事"""

    result = model.invoke(
        [HumanMessage(content=state["input"])]
    )
    return {"output": result.content}


def model_call_2(state: OverAllState) -> OverAllState:
    """生成笑話"""

    result = model.invoke(
        [HumanMessage(content=state["input"])]
    )
    return {"output": result.content}


def model_call_3(state: OverAllState) -> OverAllState:
    """生成詩歌"""

    result = model.invoke(
        [HumanMessage(content=state["input"])]
    )
    return {"output": result.content}


def model_call_router(state: OverAllState) -> OverAllState:
    """將使用者輸入路由到合適的節點"""

    # 呼叫具有結構化輸出能力的大模型，完成路由判斷
    decision = router.invoke(
        [
            SystemMessage(
                content=(
                    "根據使用者的請求，將其路由到 story、joke 或 poem。"
                    "請求編寫故事時返回 story，請求編寫笑話時返回 joke，"
                    "請求編寫詩歌時返回 poem。"
                )
            ),
            HumanMessage(content=state["input"]),
        ]
    )

    return {"decision": decision.step}


# 條件邊函式：根據路由決策選擇下一個節點
def route_decision(
        state: OverAllState
) -> Literal[
    "model_call_1",
    "model_call_2",
    "model_call_3",
    END
]:
    # 返回接下來要執行的節點名稱
    if state["decision"] == "story":
        return "model_call_1"
    elif state["decision"] == "joke":
        return "model_call_2"
    elif state["decision"] == "poem":
        return "model_call_3"
    return END


# 構建工作流
builder = StateGraph(OverAllState)

# 新增節點
builder.add_node("model_call_1", model_call_1)
builder.add_node("model_call_2", model_call_2)
builder.add_node("model_call_3", model_call_3)
builder.add_node("model_call_router", model_call_router)

# 新增邊，連線各個節點
builder.add_edge(START, "model_call_router")
builder.add_conditional_edges(
    "model_call_router",
    route_decision,
    {
        # route_decision 返回的名稱：接下來要執行的節點名稱
        "model_call_1": "model_call_1",
        "model_call_2": "model_call_2",
        "model_call_3": "model_call_3",
    },
)
builder.add_edge("model_call_1", END)
builder.add_edge("model_call_2", END)
builder.add_edge("model_call_3", END)

# 編譯工作流
graph = builder.compile()

# 呼叫工作流
state = graph.invoke({"input": "寫一個關於貓的笑話"})
print(state["output"])

# 顯示工作流圖
from IPython.display import display
display(graph)
```

**執行結果如下**

```python
這是一個關於貓的冷笑話，希望你喜歡：

**貓為什麼不喜歡洗澡？**

**因為它不想變成“落湯包”（肉包）。**

（笑點解析：諧音梗，把“落湯貓”說成“落湯包”，而貓胖胖的確實有點像包子。）
```

![image-20260625180521496](images/image-20260625180521496.png)

---

### 13.2.4. `Orchestrator-worker`：編排器—工作節點

#### 13.2.4.1. 核心思想

編排器先分析任務，動態生成若干子任務，再建立對應數量的 Worker：

```text
                         ┌→ Worker 1 ─┐
輸入 → Orchestrator ─────┼→ Worker 2 ─┼→ Synthesizer → 輸出
                         ├→ Worker 3 ─┤
                         └→ Worker N ─┘
```

它通常包含三個元件：

| 元件 | 職責 |
|:---|:---|
| **`Orchestrator`**（編排器） | 分析任務、制定計劃、生成子任務列表 |
| **`Workers`**（工作節點） | 分別處理各子任務，通常並行執行 |
| **`Synthesizer`**（聚合節點） | 彙總所有 Worker 結果，生成最終答案 |

適合任務數量無法預先確定的場景，例如：

* 根據主題動態生成報告章節
* 修改未知數量的程式碼檔案
* 為多個資料來源分別執行分析
* 將長文件動態拆分為若干部分處理

#### 13.2.4.2. 和`Parallelization`的區別

| 模式 | 任務數量 |
|:---|:---|
| **`Parallelization`** | 編譯圖時已確定（靜態） |
| **`Orchestrator-worker`** | 執行時動態計算 |

#### 13.2.4.3. 本質

**`Orchestrator-worker`** 本質上就是 **`Map-Reduce`**，我們在前面的課程中已經實現過了

```text
Orchestrator：生成 Map 任務
Send：動態分發
Worker：執行 Map
Reducer：合併中間結果
Synthesizer：執行 Reduce
```

#### 13.2.4.4. 示例

**示例如下**

```python
from typing import Annotated, List
from collections.abc import Sequence
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_deepseek import ChatDeepSeek

from operator import add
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

# 結構化輸出的 Schema
class Section(BaseModel):
    name: str = Field(
        description="報告的章節名稱",
    )
    description: str = Field(
        description="本節主題和核心思想的概述",
    )

class Sections(BaseModel):
    sections: List[Section] = Field(
        description="報告的章節列表",
    )

# 編排器
planner = model.with_structured_output(Sections)

# 圖狀態
class OverAllState(TypedDict):
    topic: str  # 報告主題
    sections: list[Section]  # 報告章節列表
    completed_sections: Annotated[
        list, add
    ]  # 所有工作節點並行寫入該欄位
    final_report: str  # 最終報告


# 工作節點狀態
class WorkerState(TypedDict):
    section: Section
    completed_sections: Annotated[list, add]

# 節點
def orchestrator(state: OverAllState) -> OverAllState:
    """編排器：生成報告編寫計劃"""

    # 生成報告章節規劃
    report_sections = planner.invoke(
        [
            SystemMessage(content="為這份報告生成一個章節規劃。"),
            HumanMessage(content=f"報告主題如下：{state['topic']}"),
        ]
    )

    return {"sections": report_sections.sections}

def model_call(state: WorkerState) -> WorkerState:
    """工作節點：編寫報告中的一個章節"""

    # 生成章節內容
    section = model.invoke(
        [
            SystemMessage(
                content=(
                    "根據提供的章節名稱和章節描述編寫報告內容。"
                    "不要在每個章節前新增額外的開場說明。"
                    "使用 Markdown 格式。"
                )
            ),
            HumanMessage(
                content=(
                    f"章節名稱：{state['section'].name}\n"
                    f"章節描述：{state['section'].description}"
                )
            ),
        ]
    )

    # 將生成的章節寫入已完成章節列表
    return {"completed_sections": [section.content]}


def synthesizer(state: OverAllState) -> OverAllState:
    """將所有章節合成為完整報告"""

    # 獲取所有已完成的章節
    completed_sections = state["completed_sections"]

    # 將已完成章節拼接為最終報告
    completed_report_sections = "\n\n---\n\n".join(completed_sections)

    return {"final_report": completed_report_sections}


# 條件邊函式：為規劃中的每個章節建立一個 model_call 工作節點
def assign_workers(state: OverAllState) -> Sequence[Send]:
    """為規劃中的每個章節分配一個工作節點"""

    # 使用 Send API 並行啟動各個章節的編寫任務
    return [Send("model_call", {"section": s}) for s in state["sections"]]


# 構建工作流
builder = StateGraph(state_schema=OverAllState)

# 新增節點
builder.add_node("orchestrator", orchestrator)
builder.add_node("model_call", model_call)
builder.add_node("synthesizer", synthesizer)

# 新增邊，連線各個節點
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges(
    "orchestrator",
    assign_workers,
    ["model_call"],
)
builder.add_edge("model_call", "synthesizer")
builder.add_edge("synthesizer", END)

# 編譯工作流
graph = builder.compile()

# 呼叫工作流
state = graph.invoke(
    {"topic": "撰寫一份關於大語言模型縮放定律的報告"}
)

from IPython.display import Markdown, display

# 顯示工作流圖
display(graph)
# 渲染報告
Markdown(state["final_report"])
```

**執行結果如下**

![image-20260625180543541](images/image-20260625180543541.png)

```markdown
引言
縮放定律是深度學習與人工智慧領域中的核心理論基礎之一。它揭示了模型效能與關鍵資源（如引數量、資料規模、計算算力）之間普遍存在的冪律關係，即當模型規模、訓練資料量或計算預算成比例擴大時，模型的表現能力會呈現出可預測性的提升。這一發現最早源自對語言模型的系統性實證研究，隨後在計算機視覺、多模態學習等眾多工中被廣泛驗證，深刻改變了現代AI研究的正規化。

縮放定律的重要性體現在多個層面。從學術研究角度看，它不僅為“更大的模型、更多的資料”提供了科學依據，還催生了以GPT、PaLM、LLaMA為代表的大規模預訓練模型浪潮。從工程實踐角度看，縮放定律為資源分配提供了量化指導——研究人員可以據此預測模型效能對計算預算的依賴關係，從而制定更高效的訓練策略。此外，在探索模型能力湧現性的前沿領域，縮放定律更是理解大語言模型行為邊界的關鍵工具。因此，深入剖析縮放定律的理論內涵、實驗驗證與侷限性，對於把握AI發展的底層邏輯具有不可替代的價值。

本報告將系統梳理縮放定律的研究脈絡。後續章節首先闡述語言模型縮放的基本原理與核心公式；隨後透過經典實驗案例展示縮放定律的實證表現，並討論其在不同任務與架構中的泛化能力；在此基礎上，分析縮放定律的物理極限與開放挑戰，包括資料效率、規模收益遞減等問題；最後總結縮放定律對AI未來發展的戰略啟示。全文力求在學術嚴謹性與可讀性之間取得平衡，為讀者提供一幅關於縮放定律的全域圖景。

縮放定律的基本概念
縮放定律（Scaling Laws）是深度學習中描述模型效能如何隨模型規模（引數數量）、資料集規模（訓練資料量）以及計算量（訓練使用的計算資源，通常以FLOPs表示）變化的經驗性規律。這些規律揭示了在大規模訓練中，模型效能（例如損失值或下游任務準確率）與上述三個因素之間存在較為平滑且可預測的冪律關係。

具體而言，縮放定律通常由以下關係組成：

模型規模（Model Size）：在給定的資料集和計算預算下，增加模型引數數量（例如從幾億到數千億）能夠顯著提升效能，但收益呈現遞減趨勢。效能提升與模型引數量的冪次方成正比，即 ( L \propto N^{-\alpha} )，其中 ( L ) 為損失， ( N ) 為引數數量， ( \alpha ) 為縮放指數。

資料集規模（Dataset Size）：在固定模型結構和計算資源的情況下，增加訓練資料量同樣可以降低損失。類似地，損失與資料量的關係可表示為 ( L \propto D^{-\beta} )，其中 ( D ) 為資料集規模， ( \beta ) 為對應的縮放指數。這意味著資料量越大，模型過擬合的風險越小，效能提升越穩定。

計算量（Compute）：將模型規模和資料規模同時考慮，總訓練計算量（以FLOPs衡量）與效能的關係可概括為 ( L \propto C^{-\gamma} )，其中 ( C ) 為計算量。研究表明，在最優資源配置下，增加計算量能可靠地提升效能，且存在一個近似固定的計算最優前沿。

這些關係表明，模型效能並非由單一因素決定，而是三者共同作用的結果。縮放定律的核心在於，當預算（計算成本）固定時，存在一組最優的模型規模與資料規模分配，使得效能最大化。例如，若計算預算充足，則應同時擴大模型引數和訓練資料；若某一資源受限，則需根據縮放指數的相對大小調整比例。

縮放定律的一個關鍵結論是：大模型是樣本高效的——即隨著模型規模增大，同樣的資料量能帶來更大的效能提升；反過來，大模型也是計算高效的——即同樣的計算預算，訓練更大的模型（配合適量資料）往往比訓練小模型更優。這些規律為現代大規模語言模型的設計，如GPT系列、LLaMA等，提供了理論基礎：它們正是遵循“同時擴大模型、資料和計算量”的指導原則。

核心發現：損失函式的冪律關係
Kaplan等人的研究揭示了大語言模型的損失函式與模型引數規模（(N)）、訓練資料規模（(D)）以及計算量（(C)，通常以FLOPs衡量）之間存在明確的冪律（Power-Law）關係。這一發現為大規模模型的擴充套件提供了可預測的量化基礎。

1. 損失與引數規模的冪律關係
在固定資料規模（(D)）的情況下，模型測試損失（(L)）與引數規模（(N)）呈現出雙向的冪律行為：

欠引數化區域：當 (N) 較小時，模型容量不足，損失較高。
過引數化區域：當 (N) 持續增大，損失開始隨引數增長以平滑的冪律形式下降，最終收斂於資料規模所限制的最優損失（即“不可約損失”）。
該關係可近似描述為： [ L(N) \approx L_{\infty} + \alpha_N \cdot N^{-\gamma_N} ] 其中 (L_{\infty}) 表示資料質量決定的不可約損失，(\gamma_N) 為冪律指數（通常在0.07-0.10之間），(\alpha_N) 為縮放常數。

2. 損失與資料規模的冪律關係
相似地，在固定引數規模（(N)）時，損失函式與訓練資料規模（(D)）也呈現冪律趨勢。當資料量增加，模型透過攝取更多示例改進泛化能力，損失按如下形式降低： [ L(D) \approx L_{\infty} + \alpha_D \cdot D^{-\gamma_D} ] 實驗表明，(\gamma_D) 的典型值在0.07-0.10範圍內，與 (\gamma_N) 接近，暗示引數和資料對損失的貢獻在結構上是對稱的。

3. 損失與計算量的冪律關係
計算量（(C)）被視為引數規模與資料規模的複合函式：(C \approx 6N \cdot D)（基於Transformer的前向與後向傳播成本）。透過等比例擴充套件引數和資料，損失與計算量之間也遵循冪律規律： [ L(C) \approx L_{\infty} + \alpha_C \cdot C^{-\gamma_C} ] 其中 (\gamma_C) 通常在0.05-0.08左右，略低於前兩個指數，反映了最佳化效率隨規模增大而遞減的邊際效應。

4. 冪律關係的核心含義
可預測的擴充套件：只要維持引數和資料規模的平衡增長，損失減少的速率可被冪律精確預測，從而指導資源分配。
收益遞減法則：冪律指數越小（絕對值），意味著每增加一單位計算量所獲得的損失改善越慢，最終接近不可約損失。
Compute-Optimal極限：結合各項冪律曲線，存在一個最優的引數-資料配比，使得在給定總計算預算下損失最小化，這也是後續Chinchilla法則的理論基礎。
綜上所述，損失函式的冪律關係構成了大模型效能超越的關鍵先驗知識，它強調了在擴充套件過程中引數、資料和計算量必須協同增長，否則因資源浪費（如只增加引數而不增加資料）導致冪律提升停滯。

資料與計算效率
在深度學習中，模型效能的提升往往依賴於增加引數數量與資料規模，但現實中的計算預算（如GPU時長、電力或成本）通常是有限的。如何在給定的計算預算下，最優地分配引數規模與資料規模，以實現最佳的模型效能，是資料與計算效率研究的核心問題。這涉及到縮放定律的深入理解以及訓練策略的最佳化。

1. 縮放定律回顧與計算預算視角
根據經典的神經語言模型縮放定律（如Kaplan等人於2020年提出的研究，以及DeepMind的Chinchilla研究），模型效能（通常用驗證損失衡量）受三個主要因素影響：模型引數數量（N）、訓練資料Token數量（D）和計算預算（C）。縮放定律通常可以近似為冪律關係：損失 L(N,D) ≈ A/N^α + B/D^β + E，其中α和β是縮放指數，E是資料不可壓縮的熵。計算預算與N和D並非獨立，在大規模訓練中，計算量主要來自前向和反向傳播，通常近似為 C ≈ 6 * N * D（對於Transformer結構，忽略通訊和嵌入層開銷）。

給定固定的計算預算C，如果分配過少引數而使用過多資料（N過小，D過大），引數容量不足以捕捉資料中的模式，導致欠擬合；反之，如果引數過多而資料不足（N過大，D過小），模型會過擬合，無法透過足夠的樣本來泛化。最優分配的目標是找到N和D，使得在C固定的條件下，驗證損失L最小化。

2. 計算最優訓練：引數與資料的平衡點
Chinchilla縮放定律的研究指出，對於許多計算預算，最優的引數與資料規模滿足近似關係：N_opt ∝ C^a 且 D_opt ∝ C^b，其中 a 和 b 之和接近1，且 a 通常小於 b。具體地，Chinchilla研究發現，對於使用Adam最佳化器的Transformer語言模型，當預算增加時，最優的引數和資料分配比例大致保持恆定，即 對於每個引數，約應分配20個訓練Token（這一比例因模型架構和任務有所不同，但提供了一個直觀的指導）。

例如，在計算預算為1e20 FLOPs的情況下，最優配置可能是約70B引數配合1.4T訓練Token；而預算增加到2e20 FLOPs時，最優可能變為100B引數配合2T Token。這一發現反駁了早期“僅擴大引數而忽視資料”的做法，強調在固定預算下，同時按比例放大資料和引數比單獨放大其中一個更有效。

3. 計算資源有限時的策略
當計算預算遠小於現代主流規模（如單個GPU或小型叢集）時，最優分配的策略需要更細緻的考量：

預算極小的情況（如單GPU、幾天訓練）：引數規模和資料規模可能都受到硬體限制。此時，優先考慮模型容量，但需避免引數量超出能有效訓練的最小資料量。通常，使用預訓練模型微調比從頭訓練更高效，因為預訓練模型已經在大規模資料上獲得了通用表徵，少量下游資料即可適配，從而將計算預算集中用於微調步驟。

中等預算（如多GPU、數週訓練）：可參考縮放定律的比例關係。假設預算為C，根據N_opt ∝ C^0.5和D_opt ∝ C^0.5（此比例來自某些縮放研究，具體指數需要實驗校準），推算合適的引數和Token數。實踐中，可從公開的縮放曲線（如LLaMA、Chinchilla等）中提取經驗公式，例如對於Transformer-LM，每增加一倍計算預算，同時將引數和Token增加約1.4倍（即C^0.5增長）。

預算極度受限且追求低成本：在邊緣裝置或快速原型開發中，計算效率意味著最小的引數規模實現足夠好的效能。此時，推薦使用知識蒸餾、模型壓縮或稀疏訓練等方法。但這些方法本身需消耗計算資源，需權衡是否優於直接縮放

4. 資料效率的多重維度
除了引數與資料總量的分配，資料本身的特性也影響計算效率：

資料質量 vs. 數量：在有限計算預算下，使用高質量、代表性強的資料（例如經過篩選、去重、平衡類別的資料）往往比盲目增加資料量更有效。資料質量提升可降低所需的資料量，從而減少訓練所需的計算量。

資料複用與課程學習：對資料進行多次訓練（epoch）會引入過擬合風險，但在資料量不足時，適當的重複訓練（如使用資料增強）可以增加有效樣本數。課程學習（先易後難的資料順序）可加速收斂，減少達到特定損失所需的計算步數。

主動學習與資料選擇：在訓練期間動態選擇最具有資訊性的資料子集進行訓練，避免在容易或冗餘樣本上浪費計算資源。例如，基於損失值或不確定性取樣，僅使用部分資料即可達到接近全量資料的效能。

5. 實際分配建議與工具使用
在工程實踐中，最優分配可透過以下步驟實現：

建立小規模縮放曲線：使用計算預算的1%或更少進行小規模實驗，訓練不同（N,D）組合的模型，擬合冪律關係，推斷出當前預算下的最優比例。
利用搜尋或公式：參考已發表的縮放定律常數（如Chinchilla的20 Token/引數法則），但需注意這基於特定架構和資料集，應在目標資料上進行驗證。
考慮資料生成成本：若資料獲取比計算更昂貴（如需要人工標註），則應優先增大引數並使用預訓練模型微調；反之，若計算昂貴而資料豐富（如網際網路文字），則傾向於更多資料。
分階段訓練：若預算允許，可先訓練一個大模型，再用其蒸餾小模型，是一種“先擴大引數，再縮小”的策略，但需要額外計算用於蒸餾。
總之，在有限計算預算下，最優地分配引數與資料規模的核心在於打破“越大越好”的直覺，理解縮放定律的隱含平衡，並透過質量控制和資料效率提升來最大化計算投入的回報。透過系統性實驗和理論指導，可在固定成本下獲得顯著的效能提升。

超越損失：縮放定律對下游任務的影響
縮放定律最初源於對預訓練損失隨模型規模、資料量和計算量變化的觀察，但其意義遠不止於最佳化訓練曲線。隨著模型規模的增長，許多下游任務展現出超越簡單損失改善的質性變化，呈現出湧現能力、上下文學習能力增強等非連續現象。本章將深入分析縮放定律如何預測並影響這些下游任務的表現，揭示規模提升帶來的能力躍遷及其內在機制。

湧現能力：縮放定律的階躍性預測
縮放定律通常描繪損失隨規模平滑下降，但在下游任務上，模型能力並非線性提升，而是在達到特定規模後突然顯現。例如，在算術推理、多步邏輯鏈、程式碼生成等任務中，小模型幾乎無法完成，而大模型在引數跨過某個閾值時，準確率從接近零躍升至顯著水平。這種湧現現象與實際任務效能的S形增長曲線相對應，而縮放定律透過預測模型不同區域的表示質量，揭示了湧現的觸發條件：當模型引數量、資料量和訓練步數滿足特定組合時，隱層表徵的容量與任務複雜度首次匹配。具體而言，縮放定律提供的冪律關係可以粗略估計模型在給定計算預算下的最優規模，當最優規模超過任務所需的最小表示容量時，湧現現象開始出現。因此，縮放定律並非保證所有任務同時湧現，而是定義了不同任務的能力門檻，預期在更大規模下能解鎖更多高階能力。

上下文學習能力的縮放效應
上下文學習——即模型無需梯度更新，僅透過在提示中提供少量示例即可執行新任務——是大規模語言模型最突出的特性之一。研究發現，上下文學習的效能與模型規模存在強正相關：小模型幾乎不具備有效的上下文學習能力，隨著引數規模擴大，模型能從示例中提取的模式更加準確，泛化偏差降低。縮放定律在此表現為：模型在上下文學習任務上的準確率通常符合對數或冪律增長，與預訓練損失下降趨勢並行。其背後的原因在於，隨著規模增大，模型的前饋層和注意力頭數增加，使得它能在前向傳播中並行模擬更多的“推理步驟”，實現了內隱的梯度下降模擬。縮放定律預測，在固定計算預算下，規模更大的模型在上下文學習上的收益將超過同等效率的微調方法，從而引導研究者在提示工程和大規模預訓練之間做出資源分配決策。

任務泛化與分佈外表現
縮放定律對下游任務的影響不僅限於在分佈內示例上的表現，更關鍵的是對分佈外泛化能力的提升。實驗表明，隨著模型規模增長，模型在不同任務類別、不同領域、甚至不同語言之間的遷移效能穩定提升。這源於縮放定律中“資料多樣性”的維度——更大的模型能更充分地利用多源資料中的結構共性，從而在未明確訓練的領域形成魯棒的假設。例如，在數學推理任務上，縮放定律使得模型能將從自然語言中學到的邏輯模式遷移至符號推理，表現出更強的類比和抽象能力。然而，這種遷移並非均勻：某些依賴低頻知識或特殊模式的任務，可能仍需要接近邊界規模才能突破泛化瓶頸。縮放定律因此為任務選擇提供了依據——優先將計算資源分配給那些對規模敏感、且具有明確泛化回報的任務。

任務特定縮放曲線與最佳化經濟性
不同下游任務對模型規模、資料量和計算量的響應曲線各異。有些任務（如簡單分類或QA）在中小規模模型上即飽和，進一步擴充套件規模帶來的收益遞減很快；而另一些任務（如複雜推理、多語言理解）則持續受益於規模擴大。透過構建任務特定的縮放曲線（通常為冪律或指數飽和形式），研究者可以預測在給定計算預算下，投入資源以提升模型規模、增加訓練資料或最佳化資料質量三者中的最優選擇。例如，對於認知密集型任務，在模型規模上的投入回報率往往高於資料增量；而對於知識密集型任務，資料多樣性可能更重要。這種縮放定律的延伸應用，使得模型部署決策更加資料驅動，避免了盲目擴大規模導致的經濟浪費。

湧現能力背後的機制：表示壓縮與結構對齊
進一步分析，縮放定律對湧現能力的積極影響可以理解為：大規模模型透過高維表示實現了對任務本質結構的壓縮與對齊。在小規模模型中，隱層表示空間難以同時編碼多個複雜模式，導致任務相關訊號被噪聲淹沒。而當模型規模超過臨界點，表示空間的各個維度開始分離出可解釋的語義軸（如因果關係、時態關係、空間關係等）。縮放定律預測這些表示維度的“分化臨界點”，在該點之後，模型能夠以更少的衝突編碼多個任務的隱含規則。此外，注意力模式的穩定化——即多頭注意力在大型模型中形成更聚焦的依賴關係——進一步支撐了長程邏輯和上下文結構的捕捉，從而直接提升了下游任務的邏輯一致性和準確性。

縮放極限與下游任務瓶頸
儘管縮放定律整體上樂觀地預測了規模帶來的收益，但對下游任務的影響並非無限。隨著模型引數進一步增大，部分任務（特別是需要外部知識更新或實時推理的任務）會遇到記憶體頻寬瓶頸、指令遵循退化或幻覺加劇等問題。縮放定律在此提示，當模型規模超過資料質量所能支撐的有效容量時，損失的下行趨勢放緩，而下游任務的效能可能進入“平臺期”甚至出現波動。例如，極端大的模型可能對上下文中的干擾資訊更敏感，導致在簡單任務上的表現反常。因此，未來在追求更優下游任務表現時，不僅需要繼續擴充套件規模，還必須結合資料治理、對齊訓練和檢索增強等手段，以跨越縮放定律在應用層面的新瓶頸。

3.3 Chinchilla縮放定律與最優計算分配
在深度學習的規模探索中，DeepMind提出的Chinchilla研究引入了關於模型與資料規模分配的新視角。以往的研究，如Kaplan等人提出的縮放定律，傾向於認為在增加模型引數時，資料規模可以相對緩慢地增長，即模型越大，效能隨計算量提升的邊際收益越顯著。然而，Chinchilla研究對此提出了挑戰。

核心觀點：對於給定的計算預算（即總計算量，通常以FLOPs衡量），模型引數數量與訓練資料規模（Token數量）應當等比例縮放。換言之，當計算預算增加時，為了達到最優效能，必須同時增加模型的引數和訓練資料量，且兩者間存在一個最優的比例關係。

研究方法。Chinchilla團隊透過系統地變化模型大小（引數數量）和訓練資料量（Token數量），在固定計算預算下評估模型效能。他們發現，在以往的研究中，許多大型模型（如GPT-3）實際上是在“計算欠排程”狀態下訓練的——即模型過大而資料不足。這意味著，在同樣的計算預算下，如果一個模型較小但訓練在更多的資料上，它可能會取得更好的效能。

關鍵結論。Chinchilla揭示了最優計算分配的法則：

最優模型引數與訓練Token數應遵循大致相等的縮放率。
具體而言，對於主流Transformer模型，最優的模型引數數量（N）與訓練Token數量（D）之間滿足：N ∝ D。這意味著，當計算預算翻倍時，應同時將模型大小和資料量分別增加約1.4倍（即N ∝ C^0.5, D ∝ C^0.5，其中C為計算量）。
實際影響。基於這一發現，DeepMind訓練了Chinchilla模型：一個擁有70億引數的模型，但使用1.4萬億個Token進行訓練。與當時更大規模的模型（如Gopher，2800億引數，僅3000億Token訓練）相比，在相同的計算預算下，Chinchilla在多種自然語言處理任務中表現更優或相當。這證明了“小而精”的縮放策略的潛力：與其盲目增大模型，不如在模型和資料間取得更平衡的分配。

理論意義。Chinchilla縮放定律重新定義了“縮放”的內涵——它不再是單純的引數擴充套件，而是計算資源在模型複雜度（引數空間）和資料複雜度（經驗分佈覆蓋度）之間的最佳化分配。這一觀點為後續的模型訓練（如LLaMA系列）提供了重要指導，強調了資料質量與規模的重要性不亞於模型架構的複雜性。

縮放定律的侷限性與挑戰
縮放定律的邊界

縮放定律（Scaling Laws）揭示了模型效能與模型引數、資料量、計算量之間的冪律關係，但這一規律並非無限制成立。隨著模型規模的持續增長，效能提升呈現邊際遞減趨勢，最終趨近於一個理論或實際的上限。該邊界的出現源於多重因素：首先，現有訓練資料的質量與多樣性存在天花板，即使增加資料量，新資料提供的資訊增益也會下降；其次，模型容量受限於硬體架構（如記憶體頻寬、計算單元效率），極端規模的模型可能觸發通訊瓶頸或能耗約束；再者，縮放定律本身假設了理想化的訓練條件，未考慮實際訓練中的噪聲、分佈偏移等擾動。因此，簡單地堆疊引數和計算資源已難以突破效能瓶頸，研究者需重新審視縮放定律的適用範圍。

資料稀缺的困境

高質量訓練資料的稀缺性是當前縮放定律面臨的核心挑戰之一。自然語言、影象等領域中，人工標註或精選資料的增長速率遠落後於模型引數規模的擴充套件。無監督資料雖可大規模獲取，但其噪聲、冗餘和不平衡分佈可能導致模型學習到虛假相關性，而非真正有意義的模式。例如，在罕見語言任務或專業領域（如醫學、法律）中，資料稀疏性直接限制了模型泛化能力。此外，基於網際網路爬取的粗篩資料包含偏見、髒標籤和版權問題，進一步加劇了資料質量與規模之間的張力。解決這一困境需要探索資料增強、半監督學習或合成資料生成等替代方案，但現有方法仍難以完全彌補真實資料的缺失。

訓練不穩定性問題

大規模模型訓練固有的不穩定性是縮放定律實際應用的又一障礙。當模型引數增至數百億甚至萬億級別時，最佳化過程中的梯度爆炸、損失振盪、模式坍塌等問題顯著增加。這主要由以下原因引起：深度網路中的梯度傳播路徑過長導致訊號衰減；批次規模（batch size）與學習率之間的協變關係難以維護；分散式訓練中的非同步通訊引入延遲和引數不一致。訓練不穩定性不僅延長了收斂時間，還可能使模型陷入區域性最優或產生災難性遺忘。現有緩解手段（如梯度裁剪、混合精度訓練、最佳化器調參）雖能部分緩解問題，但缺乏理論保證，尤其是當模型規模跨越特定臨界點後，傳統訓練策略可能完全失效。

超越簡單縮放的模型架構創新

面對縮放定律的侷限性，研究者正轉向非簡單縮放的架構創新，以繞過引數擴張的效能瓶頸。例如，混合專家模型（MoE）透過稀疏啟用機制，在增加總引數量的同時保持計算成本接近線性增長；維度擴充套件策略（如線性注意力、長序列建模）嘗試替代傳統transformer中的二次複雜度注意力機制；此外，結構化權重矩陣（如低秩分解、張量分解）能在不顯著增加模型尺寸的前提下提升表達能力。這些創新揭示了更高效的縮放方向：而非盲目提升引數量，最佳化模型內部的資訊流動效率、引數複用率以及計算資源分佈。未來，結合神經架構搜尋（NAS）或自演化設計的方法，可能進一步打破縮放定律的線性束縛，開闢新的效能增長路徑。

結論與展望
本文圍繞縮放定律（Scaling Laws）展開了系統性分析，揭示了大規模模型效能與計算資源、資料規模及引數數量之間存在的冪律關係。核心結論包括：模型效能在相當廣泛的範圍內隨計算預算、資料集大小和引數數量的增加而穩定提升，這一規律為現代深度學習模型的規模化設計提供了理論依據與工程指導。然而，縮放並非無代價，邊際收益遞減、訓練成本激增以及資料質量瓶頸成為進一步擴充套件的主要制約因素。

在未來研究方向上，稀疏模型（Sparse Models）展現出突破現有縮放瓶頸的潛力。透過引入混合專家系統（MoE）、引數高效微調及動態結構剪枝等機制，稀疏模型可在不顯著增加計算開銷的前提下，實現引數規模的有效放大。該方向有望打破密集模型中的線性縮放約束，推動模型容量與效率的協同增長。

多模態縮放（Multimodal Scaling）是另一個值得關注的前沿領域。當前縮放定律多聚焦於單一模態（如文字或影象），而跨模態聯合訓練下效能與資源間的對映關係尚不明確。未來亟需建立針對多模態輸入的統一縮放框架，探索視覺、語言、音訊等異構資料在共同訓練過程中的互動效應與計算效率最佳化策略。

此外，訓練資料質量與來源的多樣性、模型泛化邊界、以及縮放定律在非自監督學習正規化（如強化學習、線上學習）中的適用性，構成後續研究需要深入探討的關鍵議題。隨著實際部署對能耗、推理速度和環境可持續性提出更高要求，縮放定律的應用亦需與資源約束感知模型設計及低碳訓練方法相結合。總之，未來研究需在理解縮放基本規律的基礎上，拓展其邊界，提升其可控性，併為其在更廣泛人工智慧系統中的部署提供理論支援與實踐路徑。
```

---

### 13.2.5. `Evaluator-optimizer`：評估器—最佳化器

#### 13.2.5.1. 核心思想

一個節點生成結果，另一個節點評估結果；不合格就攜帶反饋重新生成：

```text
          ┌──────────────────────┐
          ↓                      │
輸入 → Generator → Evaluator ────┤
                      ├─ 不合格 ─┘
                      └─ 合格 → END
```

適合：

* 翻譯質量迭代
* 程式碼生成與程式碼審查
* 文案生成與合規檢查
* **`SQL`** 生成與語法驗證
* 報告生成與事實檢查
* 人工審批後修改

這種模式適用於存在明確質量標準，但通常需要多輪修改才能滿足標準的任務。評估者既可以是 **`LLM`**，也可以是規則、測試程式或人類。

#### 13.2.5.2. 必要的控制

為了避免無限迴圈，必須引入遞迴限制，可以是

- 優雅退出的主動方法
- 異常中斷的被動方法

我們在介紹迴圈結構時已經系統講解過了。

#### 13.2.5.3. 示例

**示例如下**

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek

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

# 圖狀態
class OverAllState(TypedDict):
    joke: str
    topic: str
    feedback: str
    funny_or_not: str

# 定義用於結構化輸出的 Schema，作為笑話評估依據
class Feedback(BaseModel):
    grade: Literal["好笑", "不好笑"] = Field(
        description="判斷這個笑話是否好笑。",
    )
    feedback: str = Field(
        description="如果笑話不好笑，請給出具體的改進建議。",
    )

# 為大模型新增結構化輸出能力，定義評估器
evaluator = model.with_structured_output(Feedback)

# 節點
def model_call_generator(state: OverAllState) -> OverAllState:
    """大模型生成笑話"""

    if state.get("feedback"):
        msg = model.invoke(
            f"""
            寫一個關於“{state['topic']}”的笑話。

            請參考下面的改進建議：
            {state['feedback']}
            """
        )
    else:
        msg = model.invoke(f"寫一個關於“{state['topic']}”的笑話")

    return {"joke": msg.content}


def model_call_evaluator(state: OverAllState) -> OverAllState:
    """大模型評估笑話"""

    grade = evaluator.invoke(
        f"""
        請評估下面這個笑話是否好笑：

        {state['joke']}
        """
    )

    return {
        "funny_or_not": grade.grade,
        "feedback": grade.feedback,
    }


# 條件邊函式：根據評估結果決定結束流程，或者返回笑話生成節點
def route_joke(state: OverAllState) -> Literal["accept", "reject_and_feedback", END]:
    """根據評估結果決定接受笑話或根據反饋重新生成"""

    if state["funny_or_not"] == "好笑":
        return "accept"
    elif state["funny_or_not"] == "不好笑":
        return "reject_and_feedback"
    return END

# 構建工作流
builder = StateGraph(state_schema=OverAllState)

# 新增節點
builder.add_node("model_call_generator", model_call_generator)
builder.add_node("model_call_evaluator", model_call_evaluator)

# 新增邊，連線各個節點
builder.add_edge(START, "model_call_generator")
builder.add_edge("model_call_generator", "model_call_evaluator")
builder.add_conditional_edges(
    "model_call_evaluator",
    route_joke,
    {
        # route_joke 返回的名稱：接下來要執行的節點
        "accept": END,
        "reject_and_feedback": "model_call_generator",
    },
)

# 編譯工作流
graph = builder.compile()

# 呼叫工作流
state = graph.invoke({"topic": "貓"})
print(state["joke"])

# 顯示工作流圖
from IPython.display import display
display(graph)
```

**執行結果如下**

```python
# 關於貓的笑話

一隻貓去應聘當保安。

面試官問：“你有什麼特長？”

貓說：“我精通‘貓步’，走路悄無聲息，可以抓到任何小偷。”

面試官點頭：“不錯。那面對危險情況，你會怎麼處理？”

貓淡定地說：“我會用‘九條命’精神，即使失敗一次，還有八次機會總結經驗。”

面試官很滿意：“那我們決定錄用你。不過，我們有個夜班崗位，你介意夜間工作嗎？”

貓“喵”了一聲：“正合我意，白天我要曬著太陽睡覺的。”

然後面試官又問：“最後一個問題——你如果發現倉庫裡有老鼠，會怎麼處置？”

貓瞪大了眼睛：“老鼠？那是我請來的線人！沒有老鼠，我怎麼假裝抓到戰績，讓你們給我加罐頭？”

面試官：“……你被開除了。”

貓聳聳肩：“無所謂，反正我還有八條命去找下一份工作。”
```

![image-20260625180812793](images/image-20260625180812793.png)

---

### 13.2.6. `Agent`：智慧體迴圈

#### 13.2.6.1. 核心思想

前面的執行圖設計模式都屬於 **`Workflow`**，**`Agent`** 與 **`Workflow`** 最大的不同是：

> 開發者不再預先確定每一步具體執行什麼，而是讓 **`LLM`** 根據當前訊息和工具結果決定下一步行為。

基本拓撲是：

```text
          ┌─────────────────┐
          ↓                 │
輸入 → LLM 決策 → 是否呼叫工具
                ├─ 是 → Tool ┘
                └─ 否 → END
```

即最基礎的 **`ReAct`** 架構，我們已經不止一次介紹並實現過 **`ReAct`** 架構的 **`Agent`**

**`Agent`** 適合問題求解步驟和工具呼叫順序無法預先確定的場景。開發者仍然負責提供工具集合、系統提示詞、許可權和邊界，但具體執行過程由模型動態決定。

#### 13.2.6.2. 示例

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt.tool_node import ToolNode

from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool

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

@tool(parse_docstring=True)
def get_weather(city: str) -> str:
    """
    根據城市查詢當日天氣

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣不錯"

tools = [get_weather]
model_with_tools = model.bind_tools(tools=tools)

def model_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    response = model_with_tools.invoke(input=messages)

    return {
        "messages": [response]
    }

def router(state: MessagesState) -> Literal["tool_node", END]:
    last_msg = state["messages"][-1]

    if last_msg.tool_calls:
        return "tool_node"
    return END

builder = StateGraph(state_schema=MessagesState)
builder.add_node("model_node", model_node)
builder.add_node("tool_node", ToolNode(tools=tools))

builder.add_edge(START, "model_node")
builder.add_conditional_edges("model_node", router, path_map=["tool_node", END])
builder.add_edge("tool_node", "model_node")

graph = builder.compile()

response = graph.invoke({"messages": [HumanMessage(content="今天北京天氣怎麼樣？")]})
for msg in response["messages"]:
    msg.pretty_print()

from IPython.display import display
display(graph)
```

**執行結果如下**

```python
================================ Human Message =================================

今天北京天氣怎麼樣？
================================== Ai Message ==================================

好的，我來幫你查詢一下今天北京的天氣情況。
Tool Calls:
  get_weather (call_00_3kFtzQHjGl7VJkfBi5280445)
 Call ID: call_00_3kFtzQHjGl7VJkfBi5280445
  Args:
    city: 北京
================================= Tool Message =================================
Name: get_weather

北京 今天天氣不錯
================================== Ai Message ==================================

今天北京的**天氣不錯**哦！☀️

看起來是個適合出門活動的好天氣，不用太擔心下雨或惡劣天氣的問題。如果你有具體的戶外活動計劃，應該會比較順利。

請問還有其他需要幫忙的嗎？😊
```

![image-20260625180832289](images/image-20260625180832289.png)

