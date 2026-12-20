# 1. LangGraph總覽

LangGraph 執行時底層基於自研的 Pregel 執行時，其核心思想借鑑了 Google Pregel 計算模型，用於組織和執行復雜的圖計算流程。

## 1.0. `LangGraph`和`LangChain`的版本迭代及定位

**LangChain 1.x** 的定位發生了明顯變化：舊式 Chain、Retriever、Memory 等元件被遷移至 langchain-classic；LCEL 保留為 langchain-core 的底層組合機制，但不再是主要開發入口。

**LangChain 1.x** 現在聚焦於 Agent 開發，核心入口是 create_agent，圍繞 Agent 提供模型、工具、訊息、結構化輸出、Middleware` 和記憶管理等高層抽象。

**LangGraph** 是更底層的編排框架與 Agent Runtime，負責複雜工作流和有狀態 Agent 的執行，提供持久化、流式輸出、Durable Execution、Human-in-the-loop 等執行時能力。create_agent 底層基於 LangGraph` 實現。

二者的定位對比如下： 

| 對比維度 | LangChain      | LangGraph                    |
| ---- | -------------- | ---------------------------- |
| 定位   | Agent 高層開發框架   | 底層編排框架 & Agent Runtime       |
| 核心入口 | `create_agent` | `StateGraph` / `@entrypoint` |
| 適用場景 | 結構直接的 Agent 應用 | 複雜工作流、持久化狀態、長時間執行、人工介入       |
| 流程控制 | Agent 迴圈自動管理   | 精細控制節點、邊、條件分支                |
| 學習成本 | 較低             | 較高                           |

> `LangChain` 提供易於使用的 Agent 高層抽象，`LangGraph` 提供可靠、可持久化且可精細控制的底層執行能力。

對於大多數 Agent 專案，從 LangChain 的 create_agent 開始即可；需要複雜工作流編排、確定性步驟與 Agent 步驟混合、長時間執行或底層狀態控制時，再引入 LangGraph。

![ChatGPT Image 2026年6月25日 18_25_23](images/ChatGPT Image 2026年6月25日 18_25_23.png)

## 1.1. 構成圖的基本要素

LangGraph 執行時主要由三個基本要素構成：State（狀態）、Node（節點） 和 Edge（邊）

State（狀態）：LangGraph 執行過程中的共享資料結構，用於表示應用在某一時刻的狀態快照。它承載了圖執行所需的上下文資訊、中間結果和後續節點需要讀取的資料，是節點之間傳遞資訊的核心載體。它與我們在學習 LangChain Agent 時使用的 State 是同一概念。

Node（節點）：LangGraph 中的具體執行單元，通常實現為一個函式。節點會讀取當前 State，執行相應的業務邏輯，並返回對 State 的區域性更新。節點本身並不直接修改全域狀態，狀態的合併與提交由執行時統一完成。

Edges（邊）：用於定義節點之間的流轉關係，決定一個節點執行完成後下一步應該進入哪個節點。Edge 可以是固定流轉，也可以根據當前 State 進行條件判斷，從而實現分支、迴圈等複雜控制流程。

下圖展示了一個非常簡單的執行圖，只有兩個計算節點，其拓撲結構為

```
START --> node_1 --> node_2 --> END
```

如下圖所示

![image-20260521155704139](images/image-20260521155704139.png)

## 1.2. 圖執行過程

LangGraph 的圖執行過程基於 Superstep（超步） 來組織和推進。Superstep 可以理解為圖執行過程中的一次”單步迴圈”。一次圖執行過程從開始到結束，就是由一系列連續的 Superstep 串聯而成。

下文以 **node_1執行完畢後的Superstep** 為例說明。

每個 Superstep 通常可以分為三個階段：

1. 計劃/路由階段（Plan / Routing）：根據當前的 State（狀態） 和 Edge（邊） 的邏輯，確定本輪超步中應該被執行的節點。

![image-20260521160436752](images/image-20260521160436752.png)

2. 執行階段（Execution）：執行本輪被選中的節點。如果本輪有多個節點同時被觸發，它們會並行執行。每個節點都會基於本輪開始時的狀態快照進行計算，並輸出各自對狀態的區域性更新。在本階段中，一個節點產生的更新不會立即被其他節點讀取到。

![image-20260521160523119](images/image-20260521160523119.png)

3. 狀態更新/提交階段（Update / Commit）：當本輪所有節點都執行完成後，LangGraph 會將它們的輸出統一合併到 State 中，生成新的狀態快照。這個新狀態會作為下一輪 Superstep 的輸入。

![image-20260521160659113](images/image-20260521160659113.png)

完整的執行流程檢視 [index.html](langgraph-runtime-viz\index.html) ，雙擊在瀏覽器開啟即可。

其中和Checkpoint相關的部分，學習相關內容後再看。

## 1.3. Graph API vs Functional API

LangGraph 提供了兩種不同的 API 來構建執行圖：`Graph API`（圖式 API） 和 `Functional API`（函式式 API）。這兩種 API 共享相同的底層執行時，可以在同一應用程式中協同使用，但它們針對不同的使用場景和開發偏好而設計。

------

### 1.3.1. Graph API

Graph API 採用宣告式方式構建工作流。開發者需要顯式定義 State、Node 和 Edge，將業務流程組織成一個視覺化的圖結構。

當流程中存在較複雜的分支、多個節點之間共享狀態、並行執行、結果匯聚，或者需要透過圖結構幫助除錯和團隊協作時，更適合使用 Graph API。官方文件也明確建議，在需要複雜流程視覺化、顯式狀態管理、多條件分支、並行路徑以及團隊協作時，優先選擇 Graph API。

總之：

> Graph API 更適合構建結構清晰、節點關係複雜、需要長期維護的工作流。

典型場景包括：

| 場景        | 說明                        |
| --------- | ------------------------- |
| 多節點複雜流程   | 流程中存在多個處理節點，需要清晰表達節點之間的關係 |
| 條件分支較多    | 根據 State 中的不同欄位決定後續執行路徑   |
| 並行執行與結果匯聚 | 多個節點並行執行，之後彙總結果           |
| 多元件共享狀態   | 多個節點都需要讀寫同一個全域 State      |
| 需要圖結構展示   | 便於除錯、講解、文件化和團隊協作          |

------

### 1.3.2. Functional API

Functional API 採用命令式方式構建工作流，更接近普通 Python 函式呼叫。開發者可以使用 `@entrypoint` 定義工作流入口，使用 `@task` 定義可被檢查點記錄的任務，然後在函式內部使用普通的 `if/else`、迴圈和函式呼叫來組織流程。官方文件指出，當已有過程式程式碼需要最小改造、流程主要是線性的、分支邏輯較簡單、希望快速原型驗證時，更適合使用 Functional API。

可以這樣理解：

> Functional API 更適合在普通 Python 函式流程中，以較低成本接入 LangGraph 的持久化、中斷恢復和任務記錄能力。

典型場景包括：

| 場景      | 說明                        |
| ------- | ------------------------- |
| 現有程式碼改造  | 原本已有函式式或過程式程式碼，不希望重構成完整圖結構 |
| 線性流程    | 主要是 A → B → C 的順序執行       |
| 簡單分支    | 只有少量 `if/else` 判斷         |
| 快速原型驗證  | 希望減少樣板程式碼，快速驗證業務邏輯         |
| 區域性任務持久化 | 希望某些函式作為獨立 task 被檢查點記錄    |

------

### 1.3.3. 二者的核心區別

| 對比項   | Graph API       | Functional API    |
| ----- | --------------- | ----------------- |
| 程式設計風格  | 宣告式圖結構          | 命令式函式流程           |
| 核心抽象  | State、Node、Edge | entrypoint、task   |
| 狀態管理  | 顯式定義全域 State    | 更多依賴函式引數和返回值      |
| 流程表達  | 透過節點和邊表達        | 透過普通 Python 控制流表達 |
| 視覺化能力 | 強，天然適合畫圖和除錯     | 弱，更像普通程式碼流程        |
| 適合場景  | 複雜工作流、多分支、多節點協作 | 簡單流程、快速原型、已有程式碼改造  |
| 學習成本  | 相對更高            | 相對更低              |

------

### 1.3.4. 選型建議

從零構建或流程結構複雜，用 `Graph API`；現有程式碼改造、快速原型驗證或流程邏輯簡單，用 `Functional API`。

學習 `LangGraph` 建議優先掌握 `Graph API`。因為後者更能體現 `LangGraph` 的核心思想：透過 `State、Node、Edge` 顯式描述一個可執行的計算圖。

本文介紹 `Graph API`，對 `Functional API` 感興趣的同學自行查閱

> https://docs.langchain.com/oss/python/langgraph/functional-api

# 2. 圖的基礎構建與執行

本節將從一個基礎案例入手，掌握圖的基本建立、呼叫和視覺化方法。

圖的構建與執行分為三個階段：定義狀態圖、編譯狀態圖、呼叫狀態圖

## 2.1. 定義狀態圖

狀態圖的定義可以分為以下幾個步驟：

**1. 定義全域狀態**  定義整個執行圖共享的全域狀態（實際上，除了全域狀態，LangGraph還支援其它型別的狀態，下文詳述）

**2. 建立狀態圖**     建立 StateGraph例項，將狀態和狀態圖繫結

**3. 定義圖結構**     定義節點和邊並新增到狀態圖中

### 2.1.1. 定義全域狀態

全域狀態是 LangGraph 執行圖每個節點都可以訪問的公共物件。

```python
class OverAllState(TypedDict):
    logs: Annotated[list[str], add]
    cur_id: str
```

### 2.1.2. 建立狀態圖

```python
builder = StateGraph(state_schema=OverAllState)
```

### 2.1.3. 定義圖結構

#### 2.1.3.1. 定義圖節點

```python
def node_1(state: OverAllState) -> OverAllState:
    pre_id = state["cur_id"]
    return {
        "logs": ["node_1 執行完畢"],
        "cur_id": pre_id + ", node_1"
    }

def node_2(state: OverAllState) -> OverAllState:
    pre_id = state["cur_id"]
    return {
        "logs": ["node_2 執行完畢"],
        "cur_id": pre_id + ", node_2"
    }
```

#### 2.1.3.2. 新增節點

```python
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
```

#### 2.1.3.3. 新增邊

```python
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)
```

## 2.2. 編譯狀態圖

將上一步得到的狀態圖編譯為可執行的執行圖

```python
graph = builder.compile()
```

## 2.3. 呼叫狀態圖

可以透過invoke呼叫計算圖

```python
print(graph.invoke({"cur_id": "start"}))
```

## 2.4. 完整程式碼

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add

class OverAllState(TypedDict):
    logs: Annotated[list[str], add]
    cur_id: str

def node_1(state: OverAllState) -> OverAllState:
    pre_id = state["cur_id"]
    return {
        "logs": ["node_1 執行完畢"],
        "cur_id": pre_id + ", node_1"
    }

def node_2(state: OverAllState) -> OverAllState:
    pre_id = state["cur_id"]
    return {
        "logs": ["node_2 執行完畢"],
        "cur_id": pre_id + ", node_2"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()

print(graph.invoke({"cur_id": "start"}))
```

執行結果如下

```
{'logs': ['node_1 執行完畢', 'node_2 執行完畢'], 'cur_id': 'start, node_1, node_2'}
```

## 2.5. 圖結構視覺化

### 2.5.1. 繪製mermaid並獲取原始碼

mermaid是一種生成圖表和流程圖的文字標記語言，它可以把簡單的文字描述直接渲染成視覺化圖形。

透過以下程式碼可以用mermaid語法表達圖結構，並列印mermaid原始碼

```python
raw_mermaid = graph.get_graph().draw_mermaid()
print(raw_mermaid)
```

輸出如下

```
---
config:
  flowchart:
    curve: linear
---
graph TD;
    __start__([<p>__start__</p>]):::first
    node_1(node_1)
    node_2(node_2)
    __end__([<p>__end__</p>]):::last
    __start__ --> node_1;
    node_1 --> node_2;
    node_2 --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fcmermaidmermain
```

輸出文字從`graph TD;`開始的部分為mermaid原始碼。

```mermaid
graph TD;
    __start__([<p>__start__</p>]):::first
    node_1(node_1)
    node_2(node_2)
    __end__([<p>__end__</p>]):::last
    __start__ --> node_1;
    node_1 --> node_2;
    node_2 --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

### 2.5.2. 繪製mermaid並轉換為png

Langgraph也支援將mermaid轉換為圖片位元組流

```python
png_bytes = graph.get_graph().draw_mermaid_png()
```

`draw_mermaid_png()`底層會先呼叫`draw_mermaid()`得到mermaid語法的圖表程式碼，然後呼叫線上服務渲染為mermaid圖片。

預設的mermaid線上渲染服務連結為：https://mermaid.ink，由於網路問題可能存在渲染失敗的情況，通常重試即可成功。

可以透過`draw_mermaid_png()`的`base_url`引數替換可用的mermaid線上渲染服務，

#### 2.5.2.1. jupyter環境下直接展示圖片

在jupyter環境下，可以透過IPython提供的功能將圖片位元組流直接展示為圖片。

```python
from IPython.display import display, Image

png_bytes = graph.get_graph().draw_mermaid_png()
png = Image(png_bytes)
display(png)
```

執行結果如下所示

![image-20260522103648868](images/image-20260522103648868.png)

#### 2.5.2.2. 儲存為圖片檔案

也可以將圖片位元組流轉換為PNG檔案落盤

```python
png_bytes = graph.get_graph().draw_mermaid_png()
png_filename = 'first_demo_graph.png'
with open(png_filename, "wb") as f:
    f.write(png_bytes)
```

執行結束後，程式碼檔案同級目錄下將會出現生成好的圖片檔案，如下圖所示。

![image-20260522103907281](images/image-20260522103907281.png)

如果看不到檔案，可以重新整理上級目錄

![image-20260522104032434](images/image-20260522104032434.png)

圖片內容如下

![first_demo_graph](images/first_demo_graph.png)

#### 2.5.2.3. 快捷用法

在 `Jupyter` 環境下，可以直接使用 `display(graph)` 快速展示編譯後的圖結構：

```python
from IPython.display import display

display(graph)
```

效果如下

![image-20260527174858380](images/image-20260527174858380.png)

# 3. 圖的狀態（State）管理

## 3.1. 狀態定義

狀態的定義實際上是在宣告狀態的Schema，後者是狀態欄位的完整描述。

官方推薦了三種定義Schema的方式：TypedDict、dataclass、Pydantic

### 3.1.1. TypedDict

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add

class OverAllState(TypedDict):
    logs: Annotated[list[str], add]
    cur_id: str

def node_1(state: OverAllState) -> OverAllState:
    pre_id = state["cur_id"]
    return {
        "logs": ["node_1 執行完畢"],
        "cur_id": pre_id + ", node_1"
    }

def node_2(state: OverAllState) -> OverAllState:
    pre_id = state["cur_id"]
    return {
        "logs": ["node_2 執行完畢"],
        "cur_id": pre_id + ", node_2"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()

print(graph.invoke({"cur_id": "start"}))
```

輸出

```json
{'logs': ['node_1 執行完畢', 'node_2 執行完畢'], 'cur_id': 'start, node_1, node_2'}
```

### 3.1.2. dataclass

屬性呼叫方式由`['欄位名']`變為`.欄位名`。

```python
from langgraph.graph import StateGraph, START, END
from typing import Annotated
from dataclasses import dataclass
from operator import add

@dataclass
class OverAllState:
    logs: Annotated[list[str], add]
    cur_id: str

def node_1(state: OverAllState) -> OverAllState:
    pre_id = state.cur_id
    return {
        "logs": ["node_1 執行完畢"],
        "cur_id": pre_id + ", node_1"
    }

def node_2(state: OverAllState) -> OverAllState:
    pre_id = state.cur_id
    return {
        "logs": ["node_2 執行完畢"],
        "cur_id": pre_id + ", node_2"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()

print(graph.invoke({"cur_id": "start"}))
```

輸出

```json
{'logs': ['node_1 執行完畢', 'node_2 執行完畢'], 'cur_id': 'start, node_1, node_2'}
```

### 3.1.3. Pydantic

Pydantic模型的欄位訪問方式和dataclass相同。

```python
from langgraph.graph import StateGraph, START, END
from typing import Annotated
from pydantic import BaseModel
from operator import add

class OverAllState(BaseModel):
    logs: Annotated[list[str], add]
    cur_id: str

def node_1(state: OverAllState) -> OverAllState:
    pre_id = state.cur_id
    return {
        "logs": ["node_1 執行完畢"],
        "cur_id": pre_id + ", node_1"
    }

def node_2(state: OverAllState) -> OverAllState:
    pre_id = state.cur_id
    return {
        "logs": ["node_2 執行完畢"],
        "cur_id": pre_id + ", node_2"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()

print(graph.invoke({"cur_id": "start"}))
```

輸出

```json
{'logs': ['node_1 執行完畢', 'node_2 執行完畢'], 'cur_id': 'start, node_1, node_2'}
```

### 3.1.4. 校驗行為

學習LangChain的結構化輸出時我們提到：Pydantic對格式要求最嚴格，如果模型返回的內容不符合結構化Schema的要求，則丟擲`ValidationError`。而其餘方式都不會對模型的返回結果進行校驗，即便模型返回的內容不符合結構化要求，也會原樣返回給使用者。

而作為LangGraph計算圖的狀態時，這三種方式都要求欄位名稱完全一致。只是處理方式不同。具體規則如下

#### 3.1.4.1. 輸入欄位不匹配

##### 1. TypedDict

TypedDict將輸入欄位視為字典的`Key`，不匹配時丟擲`KeyError`異常。

##### 2. dataclass

dataclass將輸入欄位視為類的`屬性`，不匹配時丟擲`TypeError（型別錯誤）`異常。

##### 3. Pydantic

Pydantic對輸入欄位進行校驗，不匹配時丟擲`ValidationError`異常。

#### 3.1.4.2. 節點返回欄位不匹配

圖節點返回的是對於狀態的更新，如果返回欄位和狀態欄位不匹配，上述三種Schema定義方式的行為是統一的：狀態更新會被忽略。

### 3.1.5. 推薦用法

在實際使用中，推薦優先使用 `TypedDict` 定義 LangGraph 狀態圖的 State Schema。

大多數官方案例也採用 `TypedDict` 方式定義狀態 `Schema`。這種方式寫法簡潔、結構清晰，能夠直接描述狀態中包含哪些欄位，以及每個欄位對應的資料型別，非常適合用於定義圖執行過程中的共享狀態。

相比普通 `dict`，`TypedDict` 可以提供更明確的欄位約束和型別提示；相比 `dataclass`，`TypedDict` 更貼近 LangGraph 中狀態的更新方式，因為節點通常返回的是表示“部分狀態更新”的字典，而不是完整物件；相比 `Pydantic BaseModel`，它又更加輕量，不會引入額外的資料校驗開銷。因此，在沒有複雜校驗需求的情況下，`TypedDict` 是定義 LangGraph State Schema 的首選方式。

## 3.2. State Reducer

#### 3.2.1. 什麼是State Reducer

State Reducer 是 LangGraph 中用於合併狀態更新的核心機制。在 LangGraph 的 `StateGraph` 中，每個節點可以讀取和寫入共享狀態，而 Reducer 定義瞭如何將多個節點對同一狀態鍵的更新合併 

Reducer 的核心特徵：

- 函式簽名：`(Value, Value) -> Value`，接收當前值和更新值，返回合併後的新值
- 註解定義：透過 `Annotated[Type, reducer_function]` 為狀態鍵指定 Reducer
- 預設行為：未指定 Reducer 的狀態鍵使用覆蓋策略（Last-Write-Wins）

#### 3.2.2. 如何定義Reducer

##### 3.2.2.1. 定義Reducer函式

Reducer 本質上是一個二元合併函式，用於定義當同一個欄位產生多個更新值時，LangGraph 應該如何將這些值合併為一個最終結果。

函式簽名：`(Value, Value) -> Value`

示例程式碼如下：

```python
def my_reducer(left: list[str], right: list[str]) -> list[str]:
    return left + right

left = ['a', 'b']
right = ['c']
print(my_reducer(left, right))
```

其中，`my_reducer` 用於處理 `list[str]` 型別的資料。它接收兩個列表引數：

- `left`：當前已累計的狀態值；
- `right`：本次待合併的新值。

函式內部透過 `left + right` 將兩個列表合併，並返回合併後的結果。

因此，該 Reducer 的作用是：當某個狀態欄位存在多次列表更新時，將這些列表內容追加合併，而不是直接覆蓋原值。

執行結果如下

```
['a', 'b', 'c']
```

##### 3.2.2.2. 將Reducer和狀態欄位關聯

在 LangGraph 中，Reducer 通常透過 Python 的 `typing.Annotated` 與狀態欄位進行關聯。

`Annotated[]` 是 Python 提供的一種型別註解擴充套件機制，用於在原始型別之外附加額外的後設資料資訊。需要注意的是，`Annotated[]` 本身並不規定這些後設資料的具體含義，它只負責在型別註解中保留這些資訊。

嚴格來說，`Annotated` 的第一個引數是被註解的原始型別，後續引數是附加的後設資料。至於這些後設資料表示什麼、如何解析，則由使用它的框架或工具自行決定。

在 LangGraph 中，框架利用這一機制，將狀態欄位的型別和 Reducer 規則同時宣告在欄位定義中。其基本形式如下：

```python
Annotated[Type, reducer_function]
```

其中：

- `Type`：表示狀態欄位的資料型別；
- `reducer_function`：表示該欄位對應的 Reducer 函式。

示例程式碼如下：

```
from typing import TypedDict, Annotated

class OverAllState(TypedDict):
    logs: Annotated[list[str], my_reducer]
    cur_id: str
```

在上述程式碼中：

- `logs` 欄位的型別是 `list[str]`；
- `my_reducer` 是與 `logs` 欄位關聯的 Reducer 函式；
- 當多個節點同時更新 `logs` 欄位時，LangGraph 會使用 `my_reducer` 將多個列表合併；
- `cur_id` 欄位沒有指定 Reducer，因此採用預設更新規則。

##### 3.2.2.3. 常用內建Reducer函式

###### 1. operator.add

`operator.add` 是 Python 內建的加法操作函式，底層由 C 實現

它接收兩個引數，等價於 `a（第一個引數）+b（第二個引數）`

程式碼如下

```python
from operator import add

print(f"{add(1,2) = }")
print(f"{add([1,2], [3,4]) = }")
print(f"{add(['a','b'], ['c']) = }")
```

輸出如下

```
add(1,2) = 3
add([1,2], [3,4]) = [1, 2, 3, 4]
add(['a','b'], ['c']) = ['a', 'b', 'c']
```

###### 2. langgraph.graph.message.add_messages

`add_messages` 是 LangGraph 中專用於合併訊息列表的 Reducer 函式，常用於維護對話歷史類的狀態欄位。其函式簽名如下：

```python
def add_messages(
    left: Messages,
    right: Messages,
    *,
    format: Literal["langchain-openai"] | None = None,
) -> Messages:
    ...
    return merged
```

引數說明：

- `left`：狀態中已有的訊息列表；
- `right`：當前節點返回的訊息更新值；
- `format`：可選引數，用於指定返回訊息的格式，通常無需手動設定。

`left` 與 `right` 的型別均為 `Messages`。`Messages` 可以理解為 LangChain 訊息物件的列表，其中每個元素都是 `BaseMessage` 或其子類的例項，常見子類包括：

- `HumanMessage`：使用者的輸入訊息；
- `AIMessage`：AI 的回覆訊息；
- `SystemMessage`：系統提示訊息；
- `ToolMessage`：工具呼叫的結果訊息。

`add_messages` 處理的是對話訊息序列，而非普通的字串列表。

`BaseMessage` 包含一個可選的 `id` 屬性，用於唯一標識一條訊息。`add_messages` 在合併 `left` 與 `right` 時，不是簡單地執行列表拼接，而是依據訊息的 `id` 進行合併：

- 若 `right` 中的某條訊息的 `id` 在 `left` 中不存在，則將該訊息追加到結果列表末尾；
- 若 `right` 中的某條訊息的 `id` 與 `left` 中已有訊息的 `id` 相同，則使用 `right` 中的新訊息替換 `left` 中的舊訊息。

因此，`add_messages` 的作用可以概括為：在保留歷史訊息的基礎上追加新訊息，並允許透過相同的訊息 `id` 覆蓋已有訊息。

需要特別說明，`add_messages` 並非簡單地對 `left` 與 `right` 求“並集”。更準確地說，它是一個基於訊息 `id` 的訊息列表合併函式：既支援追加新訊息，也支援更新已有訊息。

可以理解為：

```python
merged = left + right
```

但若 `right` 中存在與 `left` 相同 `id` 的訊息，則最終結果中不會出現重複訊息，而是用 `right` 中的訊息覆蓋 `left` 中對應的舊訊息。

示例程式碼如下

```python
from langgraph.graph.message import add_messages
from langchain.messages import HumanMessage, AIMessage, SystemMessage

left = [
    SystemMessage(content="你是個善解人意的助手", id='1'),
    HumanMessage(content="你好", id='2'),
    AIMessage(content="你好~", id='3'),
]

right = [
    HumanMessage(content="我是老王，你是小王", id='2'),
    AIMessage(content="好的，我記住啦", id='3'),
    HumanMessage(content="你是誰？", id='4'),
    AIMessage(content="我是小王", id='5'),
]

merged = add_messages(left, right)

for msg in merged:
    print(msg)
```

輸出如下

```
content='你是個善解人意的助手' additional_kwargs={} response_metadata={} id='1'
content='我是老王，你是小王' additional_kwargs={} response_metadata={} id='2'
content='好的，我記住啦' additional_kwargs={} response_metadata={} id='3' tool_calls=[] invalid_tool_calls=[]
content='你是誰？' additional_kwargs={} response_metadata={} id='4'
content='我是小王' additional_kwargs={} response_metadata={} id='5' tool_calls=[] invalid_tool_calls=[]
```

### 3.2.3. 預設行為

如果某個 State 欄位沒有顯式定義 `Reducer`，LangGraph 會使用預設的狀態更新行為：後一次更新值會覆蓋該欄位原有的狀態值。

換句話說，當節點返回的更新結果中包含某個欄位時，如果該欄位沒有配置 Reducer，LangGraph 不會對新舊值進行追加、合併或累加，而是直接使用本次返回的新值替換原來的舊值。

示例程式碼如下：

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class OverAllState(TypedDict):
    logs: list[str]
    id: str

def node_a(state: OverAllState):
    return {
        "logs": ["node_a"],
        "id": "node_a"
    }

def node_b(state: OverAllState):
    return {
        "logs": ["node_b"],
        "id": "node_b"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()
result = graph.invoke({"logs": ["START"], "id": "start"})
print('=' * 30, '-> result <-', '=' * 30)
print(result)
```

輸出如下

```
============================== -> result <- ==============================
{'logs': ['node_b'], 'id': 'node_b'}
```

可以看到，`logs`欄位和`id`欄位都沒有定義`Reducer`，因此，節點返回的新值會覆蓋初始狀態中的舊值，圖執行結果中的狀態值和最後一次更新保持一致。

## 3.3. 節點中訪問State

### 3.3.1. 圖節點中讀取State

在 LangGraph 中，節點本質上是一個可呼叫物件，通常定義為普通 Python 函式。節點函式被執行時，LangGraph 會自動將當前圖執行到該節點時的 `State` 傳入節點函式。

節點函式的第一個引數通常是當前執行圖的狀態物件，也就是 `State`。

```
def node(state: StateSchema):
    ...
```

其中，`state` 表示當前節點執行時可以訪問到的全域狀態快照。節點可以透過讀取 `state` 中的欄位獲取上游節點寫入的資料，並基於這些資料完成當前節點的業務邏輯。

示例程式碼如下：

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add

class OverAllState(TypedDict):
    logs: Annotated[list[str], add]
    id: str

def node_a(state: OverAllState):
    for k, v in state.items():
        print(f"k: {k}, v: {v}")

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", END)

graph = builder.compile()
result = graph.invoke({"logs": ["START"], "id": "start"})
```

輸出如下

```
k: logs, v: ['START']
k: id, v: start
```

### 3.3.2. 圖節點更新State

在 LangGraph 中，節點函式通常不需要返回更新後的完整狀態，只需要返回本節點對狀態的區域性更新。

也就是說，節點的返回值可以只包含需要修改的狀態欄位。

- 對於節點沒有返回的欄位，LangGraph 會保留其原有狀態值；

- 對於節點返回的欄位，LangGraph 會根據該欄位是否配置了 `Reducer` 來決定如何合併更新值。
  
  - 如果欄位配置了 `Reducer`，則使用對應的 `Reducer` 函式將舊值和新值合併；
  - 如果欄位沒有配置 `Reducer`，則按照預設規則使用節點返回的新值覆蓋原值。

LangGraph執行時會按照狀態欄位的`Reducer`函式將其與當前的最新狀態合併。

示例程式碼如下：

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add

class OverAllState(TypedDict):
    logs: Annotated[list[str], add]
    id: str

def node_a(state: OverAllState):
    for k, v in state.items():
        print(f"k: {k}, v: {v}")
    return {
        "logs": ["node_a 更新狀態"]
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", END)

graph = builder.compile()
result = graph.invoke({"logs": ["START"], "id": "start"})
print('=' * 30, '-> result <-', '=' * 30)
print(result)
```

輸出如下

```
k: logs, v: ['START']
k: id, v: start
============================== -> result <- ==============================
{'logs': ['START', 'node_a 更新狀態'], 'id': 'start'}
```

在上述示例中：

- `logs` 欄位透過 `Annotated[list[str], add]` 繫結了 Reducer 函式 `operator.add`，因此 LangGraph 會將原有的 `logs` 值和 `node_a` 返回的新 `logs` 值進行列表拼接：

```
["START"] + ["node_a 更新狀態"]
```

最終得到：

```
["START", "node_a 更新狀態"]
```

- `id` 欄位沒有出現在 `node_a` 的返回值中，因此該欄位不會被更新。圖執行結束後，輸出狀態中的 `id` 仍然保持輸入時的值：

```
"id": "start"
```

因此，LangGraph 節點更新 State 的核心規則可以概括為：

> 節點只返回需要更新的欄位；未返回的欄位保持不變；返回的欄位根據是否配置 Reducer 決定是合併還是覆蓋。

### 3.3.3. Overwrite繞過Reducer

在前面的示例中，如果某個狀態欄位定義了 `Reducer`，那麼節點返回該欄位的更新值時，LangGraph 預設會透過對應的 `Reducer` 將新值與已有狀態值進行合併。

在某些場景下，我們可能並不希望繼續執行 `Reducer` 的聚合邏輯，而是希望本次更新直接覆蓋舊值。這時可以使用 `Overwrite`。

`Overwrite` 的作用是：告訴 LangGraph 本次狀態更新不走該欄位原本定義的 `Reducer`，而是直接用新值覆蓋狀態中的舊值。

需要注意的是，`Overwrite` 隻影響當前這一次更新，並不會修改狀態欄位本身的 `Reducer` 定義。後續節點如果繼續正常返回該欄位的更新值，仍然會按照原來的 `Reducer` 邏輯進行合併。

示例程式碼如下：

```python
from langgraph.graph import StateGraph, START, END
from langgraph.types import Overwrite
from typing import TypedDict, Annotated
from operator import add

class OverAllState(TypedDict):
    logs: Annotated[list[str], add]
    id: str

def node_a(state: OverAllState):
    return {
        "logs": ["node_a"],
        "id": "node_a"
    }

def node_b(state: OverAllState):
    return {
        "logs": Overwrite(["node_b"]),
        "id": "node_b"
    }

def node_c(state: OverAllState):
    return {
        "logs": ["node_c"],
        "id": "node_c"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", "node_c")
builder.add_edge("node_c", END)

graph = builder.compile()
result = graph.invoke({"logs": ["START"], "id": "start"})
print('=' * 30, '-> result <-', '=' * 30)
print(result)
```

輸出如下

```
============================== -> result <- ==============================
{'logs': ['node_b', 'node_c'], 'id': 'node_c'}
```

上述程式碼中：

- `logs` 欄位繫結了 `operator.add()` 函式
  - 如果沒有 `Overwrite`，則最終輸出的 `logs` 的值應為 `['START', 'node_a', 'node_b', 'node_c']`
  - `node_b` 返回更新時，用 `Overwrite` 包裹了 `logs` 欄位的值，那麼當前狀態的 `logs` 會被 `["node_b"]` 覆蓋，因此最終輸出的 `logs` 欄位值變成了 `['node_b', 'node_c']`
- `id` 欄位按照預設行為，保留最後一次更新的值。

## 3.4. Multi Schema用法

### 3.4.1. 狀態型別

`LangGraph` 支援在一個圖中使用多個狀態 Schema，用於區分圖的外部輸入、外部輸出、內部共享狀態以及節點間的臨時狀態。

常見狀態型別可以分為以下幾類：

- 全域狀態 / 內部狀態：圖內部主要使用的狀態，建立 `StateGraph` 時傳遞給 `state_schema` 引數。它通常包含圖執行過程中需要讀寫的大部分欄位。
- 輸入狀態：圖對外接收輸入時使用的狀態，建立 `StateGraph` 時傳遞給 `input_schema` 引數。它用於約束呼叫圖時允許傳入哪些欄位。
- 輸出狀態：圖最終對外返回結果時使用的狀態，建立 `StateGraph` 時傳遞給 `output_schema` 引數。它用於約束圖執行結束後只返回哪些欄位。
- 私有狀態：圖內部節點之間傳遞的臨時狀態，通常不作為圖的輸入，也不作為圖的最終輸出。它可以透過節點函式的入參型別註解宣告，並在節點返回值中寫入。

需要注意，輸入狀態和輸出狀態主要面向圖的邊界，即“圖如何接收外部輸入”和“圖如何返回外部結果”；而全域狀態和私有狀態主要面向圖內部節點之間的資料傳遞。

### 3.4.2. 狀態之間的關係

#### 3.4.2.1. 設計規範

本節主要說明 `LangGraph` 狀態設計中的規範。以下規則屬於工程上的最佳實踐，違反這些規範未必一定導致程式報錯，但容易降低程式碼的可讀性和可維護性。

1. 輸入狀態和輸出狀態通常應是全域狀態的子集
   輸入狀態描述圖對外需要接收的資料，輸出狀態描述圖最終需要返回的資料。通常情況下，它們都應該是全域狀態的一部分。
   如：
   
   ```python
   class InputState(TypedDict):
       username: str
   
   class OutputState(TypedDict):
       graph_output: str
   
   class OverAllState(TypedDict):
       username: str
       nickname: str
       graph_output: str
   ```
   
   其中，`InputState` 和 `OutputState` 的所有欄位均存在於 `OverAllState` 中。

2. 私有狀態和全域狀態應儘量避免欄位重名
   私有狀態的定位是圖內部某些節點之間傳遞的臨時欄位。如果私有狀態欄位和全域狀態欄位重名，雖然某些情況下程式仍然可以執行，但容易讓人誤以為該欄位是全域共享欄位，從而造成理解混亂。
   因此，推薦讓私有狀態欄位和全域狀態欄位保持清晰邊界。

3. 節點函式應明確宣告入參狀態型別和返回狀態型別
   節點函式的第一個引數通常是當前節點可讀取的狀態。透過型別註解宣告該引數，可以明確表達該節點需要讀取哪些欄位。
   同時，給節點函式宣告返回狀態型別，也可以幫助閱讀者理解該節點會更新哪些欄位。
   例如：
   
   ```python
   def node_1(state: InputState) -> OverAllState:
       return {
           "nickname": "Dear " + state["username"]
       }
   ```

4. 節點函式中不應該訪問入參狀態型別中不存在的欄位
   節點實際接收到的狀態會按照其入參型別進行裁剪。因此，如果節點入參宣告為 `InputState`，就不應該在節點內部訪問 `InputState` 中不存在的欄位。
   例如：
   
   ```python
   def node_1(state: InputState) -> OverAllState:
       return {
           "nickname": state["username"]
       }
   ```
   
   如果在該函式中訪問：
   
   ```
   state["nickname"]
   ```
   
   而 `nickname` 不屬於 `InputState`，執行時就可能丟擲 `KeyError`。

5. 節點函式返回的字典應儘量和返回型別註解保持一致
   從 Python 型別註解的角度看，函式返回型別只是靜態提示，執行時不會自動強制校驗。
   從 LangGraph 的執行機制看，節點返回的是對狀態的部分更新，不是完整狀態。只要返回欄位已經被圖記錄為可用狀態欄位，LangGraph 就可以將其作為狀態更新處理。
   不過，從工程規範上講，節點返回字典中的欄位最好和函式返回型別註解保持一致，這樣更利於閱讀、除錯和維護。

#### 3.4.2.2. 原始碼層面的約束

本節從底層機制角度說明 `LangGraph` 如何記錄、裁剪和更新狀態。

##### 3.4.2.2.1. 狀態的記錄

`LangGraph` 的狀態並不是簡單儲存在一個普通字典中，而是會被拆分成多個可讀寫的狀態欄位。每個狀態欄位在底層通常對應一個 `Channel`。

這些狀態欄位會在不同階段被記錄到狀態圖中。

1. `StateGraph` 記錄狀態欄位的核心方法是 `_add_schema()`
   `_add_schema()` 會解析傳入的狀態 Schema，並將其中宣告的欄位記錄到圖中，使這些欄位成為圖執行時可以讀寫的狀態欄位。

2. 建立 `StateGraph` 時，會記錄 `state_schema`、`input_schema` 和 `output_schema` 中的欄位
   當建立狀態圖時：
   
   ```
   builder = StateGraph(
       OverAllState,
       input_schema=InputState,
       output_schema=OutputState
   )
   ```
   
   LangGraph 會解析這些 Schema，並將其中涉及的欄位加入圖的狀態管理體系。

3. 呼叫 `add_node()` 新增節點時，也可能記錄節點入參宣告的狀態 Schema
   當新增節點時，`LangGraph` 會根據節點函式第一個引數的型別註解推斷該節點的輸入狀態型別。
   如果這個輸入狀態型別之前沒有被圖記錄過，LangGraph 也會透過 `_add_schema()` 將其加入圖中。
   這也是私有狀態能夠生效的原因。
   例如：
   
   ```python
   class PrivateState(TypedDict):
       greeting: str
   
   def node_3(state: PrivateState) -> OutputState:
       return {
           "graph_output": state["greeting"]
       }
   ```
   
   當 `node_3` 被新增到圖中時，`PrivateState` 中的 `greeting` 欄位會被記錄到圖中，從而成為圖內部可以傳遞的狀態欄位。

4. 總結
   
   - 全域狀態、輸入狀態、輸出狀態通常在建立 `StateGraph` 時被記錄。
   - 私有狀態通常在呼叫 `add_node()` 新增節點時，根據節點入參型別註解被記錄。
   - 被記錄後的狀態欄位，底層會成為圖執行時可以讀寫的狀態欄位。

##### 3.4.2.2.2. 狀態的訪問

1. 呼叫圖時，輸入會按照 `input_schema` 進行約束
   當呼叫圖時：
   
   ```python
   graph.invoke({"username": "小黃"})
   ```
   
   如果建立圖時宣告瞭 `input_schema`，那麼外部輸入會按照 `input_schema` 進行約束。
   如果沒有宣告 `input_schema`，則通常按照 `state_schema` 作為圖的輸入 Schema。
   因此，`input_schema` 的作用不是“只讓第一個節點可見”，而是約束圖的外部輸入結構。
   此處的約束是指：按照 `schema` 裁剪輸入，只保留 `schema` 中出現的狀態欄位

2. 節點接收到的狀態會按照節點入參型別進行裁剪
   每個節點能讀取哪些欄位，主要取決於該節點第一個引數的型別註解。
   例如：
   
   ```python
   def node_1(state: InputState) -> OverAllState:
       ...
   ```
   
   此時，`node_1` 接收到的 `state` 會按照 `InputState` 進行裁剪。即使圖的全域狀態中還有其他欄位，`node_1` 也不應該訪問不屬於 `InputState` 的欄位。
   如果訪問了入參狀態中不存在的欄位，例如：
   
   ```python
   state["nickname"]
   ```
   
   就可能丟擲：
   
   ```python
   KeyError
   ```

3. 節點返回的是狀態更新，而不是完整狀態
   節點函式不需要返回完整狀態，只需要返回本節點想要更新的欄位。
   例如：
   
   ```python
   def node_1(state: InputState) -> OverAllState:
       return {
           "nickname": "Dear " + state["username"]
       }
   ```
   
   這裡雖然返回型別註解是 `OverAllState`，但函式實際只返回了 `nickname` 一個欄位。這是允許的，因為 LangGraph 會把節點返回值視為對狀態的部分更新。

4. 節點返回值的應用主要由欄位名稱和圖中已記錄的狀態欄位決定
   節點返回的字典會根據欄位名稱寫入對應狀態欄位，並按照該欄位的 `Reducer` 規則進行合併。
   需要注意的是，函式返回型別註解主要用於表達程式碼意圖，不是嚴格的執行時寫入邊界。
   也就是說，如果某個欄位已經被圖記錄為可用狀態欄位，那麼節點即使沒有在返回型別註解中宣告該欄位，也可能仍然可以返回並更新它。
   不過，為了程式碼清晰，仍然推薦讓節點的返回值和返回型別註解保持一致。

5. 最終輸出會按照 `output_schema` 進行裁剪
   圖執行完成後，最終返回給外部呼叫方的結果會按照 `output_schema` 進行裁剪。
   因此，`output_schema` 的作用不是“只讓最後一個節點可見”，而是約束圖最終對外暴露哪些欄位。
   例如，圖內部狀態中可能同時存在：
   
   ```
   username
   nickname
   greeting
   graph_output
   ```
   
   但如果 `output_schema` 只包含：
   
   ```
   graph_output
   ```
   
   那麼最終 `graph.invoke()` 的返回結果就只會包含 `graph_output`。

### 3.4.3. 案例

下面透過一個簡單案例說明四類狀態的定義和使用。

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class InputState(TypedDict):
    username: str

class OutputState(TypedDict):
    graph_output: str

class OverAllState(TypedDict):
    nickname: str
    username: str
    graph_output: str

class PrivateState(TypedDict):
    greeting: str

def node_1(state: InputState) -> OverAllState:
    # 向全域狀態寫入資料
    return {
        "nickname": "Dear " + state["username"]
    }

def node_2(state: OverAllState) -> PrivateState:
    # 從全域狀態讀取資料，寫入私有狀態
    return {
        "greeting": state["nickname"] + ", 早上好~"
    }

def node_3(state: PrivateState) -> OutputState:
    # 從私有狀態讀取資料，寫入輸出狀態
    return {
        "graph_output": state["greeting"] + " 很高興認識你！"
    }

builder = StateGraph(OverAllState,input_schema=InputState,output_schema=OutputState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", "node_3")
builder.add_edge("node_3", END)

graph = builder.compile()
print(graph.invoke({"username":"小黃"}))
```

輸出如下

```json
{'graph_output': 'Dear 小黃, 早上好~ 很高興認識你！'}
```

### 3.4.4. 案例執行過程分析

上述案例中，各類狀態的作用如下。

#### 1. 輸入狀態

```python
class InputState(TypedDict):
    username: str
```

`InputState` 用於約束圖的外部輸入。

因此呼叫圖時，只需要傳入：

```
{"username": "小黃"}
```

#### 2. 全域狀態

```python
class OverAllState(TypedDict):
    username: str
    nickname: str
    graph_output: str
```

`OverAllState` 是圖內部主要使用的狀態 Schema。

其中：

- `username` 來自圖的輸入；
- `nickname` 由 `node_1` 寫入；
- `graph_output` 由 `node_3` 寫入，並最終作為圖的輸出返回。

#### 3. 私有狀態

```python
class PrivateState(TypedDict):
    greeting: str
```

`PrivateState` 用於節點之間傳遞臨時資料。

在本例中：

```python
def node_2(state: OverAllState) -> PrivateState:
    return {
        "greeting": state["nickname"] + ", 早上好~"
    }
```

`node_2` 寫入了 `greeting` 欄位。

隨後：

```python
def node_3(state: PrivateState) -> OutputState:
    return {
        "graph_output": state["greeting"] + " 很高興認識你！"
    }
```

`node_3` 透過 `PrivateState` 讀取 `greeting` 欄位，並生成最終輸出。

#### 4. 輸出狀態

```python
class OutputState(TypedDict):
    graph_output: str
```

`OutputState` 用於約束圖最終返回給外部呼叫方的資料。

雖然圖內部執行過程中還存在 `username`、`nickname`、`greeting` 等欄位，但最終結果只返回：

```json
{'graph_output': 'Dear 小黃, 早上好~ 很高興認識你！'}
```

這是因為圖建立時宣告瞭：

```python
output_schema=OutputState
```

所以最終輸出會按照 `OutputState` 進行裁剪。

## 3.5. 預定義狀態

### 3.5.1. MessagesState

`LangGraph` 構建的計算圖通常會和 `LLM` 結合使用，而 `LLM` 在執行過程中通常需要維護一組訊息列表。為了提升開發效率，`LangGraph` 官方提供了一個預定義狀態型別：`langgraph.graph.message.MessagesState`。

開發者可以直接繼承該狀態型別，並在其基礎上擴充套件自定義狀態欄位。

原始碼如下：

```python
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

由此可知，`MessagesState` 只有一個欄位：`messages`。

該欄位的型別是列表，元素型別為 `AnyMessage`；同時，它透過 `Annotated` 繫結了內建 `Reducer` 函式 `add_messages`。

`add_messages` 的完全限定名（英文全稱 `fully qualified name`）是：

 `langgraph.graph.message.add_messages`，正是上文 3.2.2.3.2 節介紹的內建 `Reducer` 函式。

示例如下：

```python
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langchain.messages import HumanMessage

from dotenv import load_dotenv
load_dotenv(override=True)

model = ChatDeepSeek(
    model='deepseek-v4-flash',
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)

class OverAllState(MessagesState):
    username: str
    output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "messages": [HumanMessage("你好，我是 " + state["username"])]
    }

def llm_node(state: OverAllState) -> OverAllState:
    res = model.invoke(state["messages"])

    return {
        "messages": [res],
        "output": res.content
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "llm_node")
builder.add_edge("llm_node", END)

graph = builder.compile()
response = graph.invoke({"username": "小黃"})
print(response)
```

輸出如下

```json
{
    "messages": [
        HumanMessage(
            content="你好，我是 小黃",
            additional_kwargs={},
            response_metadata={},
            id="155e1ef4-5bbc-4250-b978-62a7a5918cef",
        ),
        AIMessage(
            content="你好呀，小黃！😊 我是DeepSeek，很高興認識你！有什麼我可以幫你的嗎？無論是聊天、解答問題、幫你寫作、程式設計，還是其他任何需要，儘管告訴我吧！你名字裡的“黃”是哪個黃呀？😄",
            additional_kwargs={
                "refusal": "None",
            },
            response_metadata={
                "token_usage": {
                    "completion_tokens": 57,
                    "prompt_tokens": 10,
                    "total_tokens": 67,
                    "completion_tokens_details": "None",
                    "prompt_tokens_details": {
                        "audio_tokens": "None",
                        "cached_tokens": 0,
                    },
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 10,
                },
                "model_provider": "deepseek",
                "model_name": "deepseek-v4-flash",
                "system_fingerprint": "fp_8b330d02d0_prod0820_fp8_kvcache_20260402",
                "id": "17d57633-2ffb-4af3-be87-b3d58f9acd2b",
                "finish_reason": "stop",
                "logprobs": "None",
            },
            id="lc_run--019e6890-4544-7212-b4f2-aa20fc079911-0",
            tool_calls=[],
            invalid_tool_calls=[],
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 57,
                "total_tokens": 67,
                "input_token_details": {
                    "cache_read": 0,
                },
                "output_token_details": {},
            },
        ),
    ],
    "username": "小黃",
    "output": "你好呀，小黃！😊 我是DeepSeek，很高興認識你！有什麼我可以幫你的嗎？無論是聊天、解答問題、幫你寫作、程式設計，還是其他任何需要，儘管告訴我吧！你名字裡的“黃”是哪個黃呀？😄",
}
```

上述案例中，`OverAllState` 繼承了 `MessagesState`，因此可用的狀態欄位為

```
messages
username
output
```

只關注 `messages` 狀態，執行流程如下：

1. `node_a` 返回一條 `HumanMessage`；
2. `LangGraph` 使用 `add_messages` 將該訊息合併到 `messages` 狀態欄位中；
3. `llm_node` 從 `state["messages"]` 中讀取完整訊息列表，並呼叫模型；
4. `llm_node` 將模型生成的 `AIMessage` 作為狀態更新返回；
5. `LangGraph` 再次透過 `add_messages` 將 `AIMessage` 合併到 `messages` 中；
6. 最終狀態中包含完整訊息列表。

`MessagesState` 幫開發者預先定義好了 `messages` 欄位及其合併規則。在構建聊天機器人、Agent、工具呼叫流程、多輪對話流程時，它可以提升開發效率。

### 3.5.2. AgentState

`AgentState` 是 `LangChain Agent` 內部使用的狀態型別。由於 `LangChain Agent` 底層也是基於 `LangGraph` 執行圖構建的，所以從技術上講，開發者也可以將 `AgentState` 或其子類作為自定義 `LangGraph` 的狀態型別。

`AgentState` 的全類名，也可以稱為類的完全限定名（英文全稱： `fully qualified class name`）是：`langchain.agents.middleware.types.AgentState`

原始碼如下

```python
class AgentState(TypedDict, Generic[ResponseT]):
    """State schema for the agent."""

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[Annotated[JumpTo | None, EphemeralValue, PrivateStateAttr]]
    structured_response: NotRequired[Annotated[ResponseT, OmitFromInput]]
```

該狀態中主要包含三個欄位。

1. messages

```
messages: Required[Annotated[list[AnyMessage], add_messages]]
```

`messages` 用於儲存 Agent 執行過程中的訊息列表。

該欄位和 `MessagesState` 中的 `messages` 欄位類似，也使用 `add_messages` 作為 `Reducer`。

2. jump_to

```
jump_to: NotRequired[Annotated[JumpTo | None, EphemeralValue, PrivateStateAttr]]
```

`jump_to` 是 `LangChain Agent` 內部使用的控制欄位，主要服務於 Agent 中介軟體體系。

它通常用於表示執行流程的跳轉意圖，例如某些中介軟體希望影響 Agent 後續應該進入哪個節點。

需要注意的是，`jump_to` 並不是普通 LangGraph 狀態圖中的通用跳轉機制。

在自定義 `StateGraph` 中，即使狀態中定義了 `jump_to` 欄位，`LangGraph` 也不會因為該欄位的值自動跳轉到某個節點。普通 `LangGraph` 執行圖如果需要控制後續流向，通常應使用：

```python
Command(goto="node_name")
```

見下文。

3. structured_response

```python
structured_response: NotRequired[Annotated[ResponseT, OmitFromInput]]
```

`structured_response` 用於儲存 Agent 最終生成的結構化輸出。

當使用 `LangChain Agent` 的結構化輸出能力時，例如指定 `response_format`，Agent 最終生成的結構化結果通常會被寫入該欄位。

其中，`OmitFromInput` 表示該欄位不應作為外部輸入欄位暴露給呼叫方，而是由 Agent 執行過程中內部生成。

總體來看，`AgentState` 是專門為 LangChain Agent 執行時設計的狀態型別。

因此，在普通自定義 `LangGraph` 專案中，一般不建議直接基於 `AgentState` 擴充套件圖狀態。
