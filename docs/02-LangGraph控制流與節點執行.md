# 4. 控制流

## 4.1. 順序結構

### 4.1.1. add_edge

**`add_edge`** 用於在兩個節點之間新增一條有向邊。邊是圖結構中最基本的元素之一，節點之間的執行順序、分支跳轉以及迴圈控制，最終都依賴節點和邊共同表達。

因此，在 LangGraph 中，基礎的控制流結構都可以透過 **`add_edge`** 進行構建。

**示例如下：**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class OverAllState(TypedDict):
    username: str
    greeting: str
    output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "greeting": "Dear " + state["username"]
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "output": state["greeting"] + "，你好！"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

graph = builder.compile()
res = graph.invoke({"username": "小黃"})
print(res)

from IPython.display import display

display(graph)
```

**輸出如下：**

```json
{
  "username": "小黃",
  "greeting": "Dear 小黃",
  "output": "Dear 小黃，你好！"
}
```

![image-20260527181124131](images/image-20260527181124131.png)

在上述示例中，圖的執行流程如下：

```
START -> node_a -> node_b -> END
```

其中：

- **`START -> node_a`** 表示圖從 `node_a` 開始執行；
- **`node_a -> node_b`** 表示 `node_a` 執行完成後，繼續執行 `node_b`；
- **`node_b -> END`** 表示 `node_b` 執行完成後，圖進入結束狀態。

### 4.1.2. add_sequence

如果需要構建一組按順序執行的節點，也可以使用 **`add_sequence`**。

**`add_sequence`** 支援傳入一個可執行物件列表。LangGraph 會按照列表順序依次新增節點，並在相鄰節點之間自動新增邊。預設情況下，函式名會被用作節點名稱。

**示例如下：**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class OverAllState(TypedDict):
    username: str
    greeting: str
    output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "greeting": "Dear " + state["username"]
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "output": state["greeting"] + "，你好！"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_edge(START, "node_a")
builder.add_sequence([node_a, node_b])
builder.add_edge("node_b", END)

graph = builder.compile()
res = graph.invoke({"username": "小黃"})
print(res)

from IPython.display import display

display(graph)
```

輸出如下

```json
{
  "username": "小黃",
  "greeting": "Dear 小黃",
  "output": "Dear 小黃，你好！"
}
```

![image-20260527181941605](images/image-20260527181941605.png)

上述程式碼中：

```
builder.add_sequence([node_a, node_b])
```

大致等價於：

```
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge("node_a", "node_b")
```

因此，完整執行流程仍然是：

```
START -> node_a -> node_b -> END
```

相比手動呼叫多次 **`add_node`** 和 **`add_edge`**，**`add_sequence`** 更適合用於構建簡單的線性執行流程。

### 4.1.3. 省略指向 **`END`** 的邊

在 LangGraph 中，圖的終止並不完全依賴某個真實執行的特殊節點。

從執行機制上看，LangGraph 會在每個 **`SuperStep`** 開始時，根據當前發生更新的 **`Channel`** 以及節點之間的觸發關係，計算本輪需要執行的任務列表。如果沒有新的節點被啟用，也就沒有新的任務需要執行，圖執行自然結束。

需要注意的是，**`END` 並不是執行階段真正執行的節點**。也就是說，指向 **`END`** 的邊不會像指向普通節點的邊那樣，觸發一個真實的節點任務。它更多用於表達圖結構中的“終止語義”：當前路徑執行到這裡即可結束。

因此，在一些簡單的線性流程中，即使省略指向 **`END`** 的邊，最後一個節點執行完成後，如果沒有後續節點被觸發，圖也可以正常結束。

示例如下：

```python
from langgraph.graph import StateGraph, START
from typing import TypedDict

class OverAllState(TypedDict):
    username: str
    greeting: str
    output: str

def node_a(state: OverAllState) -> OverAllState:
    return {
        "greeting": "Dear " + state["username"]
    }

def node_b(state: OverAllState) -> OverAllState:
    return {
        "output": state["greeting"] + "，你好！"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")

graph = builder.compile()
res = graph.invoke({"username": "小黃"})
print(res)

from IPython.display import display

display(graph)
```

輸出如下

```json
{
  "username": "小黃",
  "greeting": "Dear 小黃",
  "output": "Dear 小黃，你好！"
}
```

![image-20260527182015373](images/image-20260527182015373.png)

在這個例子中，雖然沒有顯式新增：

```python
builder.add_edge("node_b", END)
```

但是 **`node_b`** 執行完成後，沒有新的節點被觸發，圖執行會自然結束。

不過，**可以省略指向 `END` 的邊，並不表示 `END` 沒有意義**。

顯式新增 **`END`** 邊可以讓圖結構更加完整，也能更清晰地表達“流程到此結束”的語義。尤其是在分支、條件跳轉、迴圈退出等場景中，顯式指向 **`END`** 通常更利於閱讀和維護。

和 **`END`** 不同，**`START` 通常不能省略**。因為 **`START`** 不只是一個語義上的起點標記，它還用於告訴 LangGraph：圖執行時應當從哪些節點開始執行。也就是說，下面這條邊是啟動圖執行的關鍵：

```python
builder.add_edge(START, "node_a")
```

如果沒有從 **`START`** 出發的邊，或者沒有透過其他方式指定入口節點，LangGraph 就無法確定圖的初始執行節點。

因此，在實際開發中，建議保留指向 **`END`** 的邊。雖然在某些簡單流程中省略這些邊也能正常執行，但顯式新增它們，可以讓圖結構更加完整、語義更加清晰，便於後續維護。

## 4.2. 分支結構

### 4.2.1. 靜態分支（Static Branch）

- **定義**：節點的下游候選節點 **在圖編譯階段就完全確定**，只是執行時根據條件選擇哪條邊執行。
- 特點：
  - 下游節點集合固定，數量、目標在編譯時確定
  - 執行時可選擇**一個或多個**下游目標
  - 可以用來做條件分支，但不生成新的節點

⚡ 核心判斷：

> **編譯期知道下游集合 → 靜態分支**

------

#### 4.2.1.1. 並行節點

並行節點是最簡單的靜態分支形式。

當多個節點都從同一個上游節點觸發時，它們會在同一個**超步**被啟用。典型寫法如下：

```python
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")
```

**示例：兩個節點並行執行**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_deepseek import ChatDeepSeek
from langchain.messages import HumanMessage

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
    joke: str

def node_a(state: OverAllState) -> OverAllState:
    poem = model.invoke(
        [
            HumanMessage(f"寫一首關於 {state['topic']} 的七言絕句")
        ]
    ).content
    return {
        "poem": poem
    }

def node_b(state: OverAllState) -> OverAllState:
    joke = model.invoke(
        [
            HumanMessage(f"寫一個關於 {state['topic']} 的笑話")
        ]
    ).content
    return {
        "joke": joke
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")

builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

graph = builder.compile()
res = graph.invoke({"topic": "貓咪"})
print(res)

from IPython.display import display

display(graph)
```

上述案例中，**`node_a`** 和 **`node_b`** 都由 **`START`** 觸發。圖執行時，二者會在**同一個超步中**被排程，它們各自讀取當前狀態並獨立執行。

需要注意的是：

- 這裡的“並行”主要指**排程語義上的並行**；兩個節點之間沒有先後依賴；
- 它們的輸出會在當前**超步**執行完成後統一合併到狀態中；
- 如果兩個節點寫入同一個狀態欄位，則該欄位通常需要配置合適的 **`Reducer`**，否則可能出現狀態更新衝突，丟擲 **`InvalidUpdateError`** 異常

**輸出如下**

```json
{
    "topic": "貓咪",
    "poem": "《貓咪》\n夜巡簷角步輕悄，晝臥花陰曬暖毛。\n偶逐流鶯穿柳過，忽驚蝴蝶上眉梢。\n\n賞析：這首作品以貓咪日常為切入點，透過“夜巡簷角”、“晝臥花陰”展現其晝伏夜出的習性，“逐流鶯”、“驚蝴蝶”則捕捉其靈動瞬間。全詩未著“貓”字，卻以“輕悄步”、“曬暖毛”等細節勾勒出貓咪的形神特徵，尾句“上眉梢”更將好奇神態融入蝴蝶意象，物我交融，餘韻悠長。",
    "joke": "有一隻貓走進了一家披薩店，店員問：“您好，請問您要什麼？”\n貓淡定地說：“喵～（我要一個12寸的海鮮披薩，加雙倍芝士。）”\n店員愣了愣，說：“貓先生，您確定？”\n貓點點頭，店員只好照做，然後貓掏出錢包付了錢，趴在小桌子上優雅地吃了起來。\n\n這時，旁邊桌的客人看呆了，忍不住問店員：“它怎麼能像人一樣點餐、付錢、吃披薩？”\n店員聳聳肩，小聲說：“我也不知道，但自從它上次用我的電腦打了一局《貓里奧》通關後，我就沒敢拒絕它的任何要求。”"
}
```

![image-20260528141239527](images/image-20260528141239527.png)

#### 4.2.1.2. 條件分支

**`StateGraph`** 提供了 **`add_conditional_edges`** 方法，用於從某個上游節點出發，根據執行時狀態選擇下游節點。

方法簽名如下

```python
def add_conditional_edges(
    self,
    source: str,
    path: Callable[..., Hashable | Sequence[Hashable]]
    | Callable[..., Awaitable[Hashable | Sequence[Hashable]]]
    | Runnable[Any, Hashable | Sequence[Hashable]],
    path_map: dict[Hashable, str] | list[str] | None = None,
) -> Self:
```

不考慮 **`self`**，核心引數有三個：

- **`source`**：條件分支的起始節點；
- **`path`**：路由規則，是一個可執行物件，通常是函式
- **`path_map`**：路由規則的返回值到真實節點名之間的對映關係。

其中，**`path`** 的返回值表示跳轉的目標節點，可以是：

- 字串或特殊物件 **`END`** 表示的單個目標；
- 字串或特殊物件 **`END`** 表示的多個目標組成的序列；

**`path_map`** 

- 可以省略，即取預設值 **`None`**，此時 **`path`** 返回值中出現的字串必須是合法的節點名稱。

- 可以是字典，維護 **`path`** 返回值和真實節點的對映。

- 也可以是列表，如下

  ```python
  path_map=["node_a", "node_b", "node_c"]
  ```

  相當於

  ```python
  path_map={
      "node_a": "node_a",
      "node_b": "node_b",
      "node_c": "node_c",
  }
  ```

  此時也要求 **`path`** 返回值中出現的字串必須是合法的節點名稱。

##### 4.2.1.2.1. 不使用 `path_map`

如果不傳 **`path_map`**，那麼路由函式的返回值通常應當直接是圖中的節點名稱。如下

```python
def router(state: OverAllState) -> Literal["node_a", "node_b"]: 
    if "詩" in state["content_type"]: 
        return "node_a" 
    return "node_b"
```

此時，**`router`** 返回的 **`"node_a"`** 和 **`"node_b"`** 必須能夠直接對應圖中已經註冊的節點名。

**完整案例如下**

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

class OverAllState(TypedDict):
    topic: str
    content_type: str
    poem: str
    joke: str

def node_a(state: OverAllState) -> OverAllState:
    poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的七言絕句")]).content

    return {
        "poem": poem
    }

def node_b(state: OverAllState) -> OverAllState:
    joke = model.invoke([HumanMessage(f"寫一個關於 {state['topic']} 的笑話")]).content

    return {
        "joke": joke
    }

def router(state: OverAllState) -> Literal["node_a", "node_b"]:
    if "詩" in state["content_type"]:
        return "node_a"
    return "node_b"

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_conditional_edges(START, router)
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

graph = builder.compile()
poem_res = graph.invoke({"topic": "布偶狗", "content_type": "詩"})
joke_res = graph.invoke({"topic": "布偶狗", "content_type": "笑話"})

print('=' * 30, '-> poem_res <-', '=' * 30)
print(poem_res)
print('=' * 30, '-> joke_res <-', '=' * 30)
print(joke_res)

from IPython.display import display

display(graph)
```

**輸出如下**

```json
============================== -> poem_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "詩",
    "poem": "《詠布偶狗》\n絨身靜臥似憨眠，無骨何妨守戶前。\n不吠晨昏隨主步，垂髫憐抱共跚連。\n\n注：我的詩中“無骨”暗喻布偶狗沒有生命骨架，卻依然守護著家門；“跚連”形容孩童與布偶狗相偕學步的蹣跚之態。透過“絨身”“垂髫”等意象，既保留了布偶狗的柔軟特質，又賦予其超越玩偶的溫情守護之意，在靜態與動態的轉換間實現了擬人化的詩意昇華。"
}

============================== -> joke_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "笑話",
    "joke": "有一天，一隻布偶狗在街上閒逛，遇到了一隻真狗。\n\n真狗好奇地問：“你是什麼品種？怎麼看起來毛這麼長、這麼滑，眼神還這麼呆？”\n\n布偶狗驕傲地挺起胸膛：“我可是最頂級的模擬布偶狗！純手工縫製，水晶眼睛，進口棉花填充，咬不壞、摔不爛，還不用溜。”\n\n真狗愣了一下，問：“那你平時都幹嘛？”\n\n布偶狗嘆了口氣：“看家唄……主人說我最大的優點就是——丟不了，誰撿了都想還回來，因為太假了，連肉都不香。”"
}
```

![image-20260528141804888](images/image-20260528141804888.png)

觀察圖結構可以發現，**`__start__`**指向**`node_a`**和**`node_b`**的線是虛線，這表示節點的跳轉是有條件的，不是固定的。

##### 4.2.1.2.2. 使用 `path_map`

如果不希望路由函式直接返回節點名，而是返回業務語義更強的標識，可以使用 **`path_map`** 進行對映。如下：

```python
def router(state: OverAllState) -> Literal["a", "b"]: 
    if "詩" in state["content_type"]: 
        return "a" 
    return "b"

builder.add_conditional_edges( 
    START,
    router,
    path_map={ 
        "a": "node_a", 
        "b": "node_b", 
    } 
)
```

此時返回的 **`"a"`** 和 **`"b"`** 可以不是圖中已註冊的節點名稱，但要透過 **`path_map`** 對映到正確的節點

這種寫法的好處是：

- 路由函式可以返回業務含義更清晰的標籤；
- 圖節點名稱可以保持工程化命名；
- 渲染圖結構時，邊上可以顯示路由標籤，使圖更容易理解。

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

class OverAllState(TypedDict):
    topic: str
    content_type: str
    poem: str
    ci_poem: str
    joke: str

def node_a(state: OverAllState) -> OverAllState:
    poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的七言絕句")]).content

    return {
        "poem": poem
    }

def node_b(state: OverAllState) -> OverAllState:
    joke = model.invoke([HumanMessage(f"寫一個關於 {state['topic']} 的笑話")]).content

    return {
        "joke": joke
    }

def router(state: OverAllState) -> Literal["a", "b"]:
    if "詩" in state["content_type"]:
        return "a"
    return "b"

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_conditional_edges(
    START,
    router,
    path_map={
        "a": "node_a",
        "b": "node_b",
    }
)
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)

graph = builder.compile()
poem_res = graph.invoke({"topic": "布偶狗", "content_type": "詩"})
joke_res = graph.invoke({"topic": "布偶狗", "content_type": "笑話"})

print('=' * 30, '-> poem_res <-', '=' * 30)
print(poem_res)
print('=' * 30, '-> joke_res <-', '=' * 30)
print(joke_res)

from IPython.display import display

display(graph)
```

**輸出如下**

```json
============================== -> poem_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "詩",
    "poem": "《布偶狗》\n布偶妝成似犬形，絨毛細軟眼如星。\n不吠不跳乖巧坐，疑是仙童降畫屏。\n\n注：我的仿寫創作思路是以玩具布偶狗為意象，透過“妝成似犬形”點明其擬態特徵。後三句運用比喻（眼如星）、擬人（乖巧坐）、想象（仙童降畫屏）手法，賦予靜態玩偶動態神韻。末句以“仙童”暗喻其靈動氣質，呼應首句的“布偶”屬性，使全詩在虛實之間形成童趣與仙氣的張力。"
}

============================== -> joke_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "笑話",
    "joke": "好的，這裡有一個關於布偶狗的笑話：\n\n有一隻布偶狗，它從來不叫，也從來不跑。它的主人很擔心，就帶它去看獸醫。\n\n獸醫檢查了半天，推了推眼鏡說：“你這狗啊，沒別的毛病，就是太乖了，乖到連狗的身份都忘了。你知道它為什麼這麼安靜嗎？”\n\n主人搖搖頭。\n\n獸醫嘆了口氣，說：“因為它是個‘布偶’，沒有嘴，也沒有腿。它唯一的技能，就是等你給它配個‘程式’，然後坐在那裡，假裝自己是一隻不會亂咬東西的電子狗。說真的，這笑話比它還冷。”"
}
```

![image-20260528141959832](images/image-20260528141959832.png)

觀察圖結構可以發現，**`__start__`**指向**`node_a`**和**`node_b`**的虛線上出現了文字**`a`**和**`b`**，它們是路由函式返回的名稱，透過**`path_map`**對映到具體的下游節點。

##### 4.2.1.2.3. 同時路由至多個節點

**`add_conditional_edges`** 也支援一次路由到多個下游節點。

###### 1. 不用`path_map`

**示例如下**

```python
from collections.abc import Sequence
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

class OverAllState(TypedDict):
    topic: str
    content_type: str
    poem: str
    ci_poem: str
    joke: str

def node_a(state: OverAllState) -> OverAllState:
    poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的七言絕句")]).content

    return {
        "poem": poem
    }

def node_b(state: OverAllState) -> OverAllState:
    joke = model.invoke([HumanMessage(f"寫一個關於 {state['topic']} 的笑話")]).content

    return {
        "joke": joke
    }

def node_c(state: OverAllState) -> OverAllState:
    ci_poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的詞")]).content

    return {
        "ci_poem": ci_poem
    }

def router(state: OverAllState) -> Sequence[Literal["node_a", "node_b", "node_c"]]:
    if "詩" in state["content_type"]:
        return ["node_a", "node_c"]
    return ["node_b", "node_c"]

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_conditional_edges(
    START,
    router
)
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)
builder.add_edge("node_c", END)

graph = builder.compile()
poem_res = graph.invoke({"topic": "布偶狗", "content_type": "詩"})
joke_res = graph.invoke({"topic": "布偶狗", "content_type": "笑話"})

print('=' * 30, '-> poem_res <-', '=' * 30)
print(poem_res)
print('=' * 30, '-> joke_res <-', '=' * 30)
print(joke_res)

from IPython.display import display

display(graph)
```

在這個例子中：

- 當 **`content_type`** 包含 **`"詩"`** 時，同時觸發 **`node_a`** 和 **`node_c`**；
- 否則同時觸發 **`node_b`** 和 **`node_c`**。

**輸出如下**

```json
============================== -> poem_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "詩",
    "poem": "《詠布偶狗》\n鐵骨棉裘本異儔，垂頭搖尾學溫柔。\n非關皮相失真性，恐向人間惹舊愁。\n\n賞析：這首作品以布偶狗為題，透過“鐵骨棉裘”的悖論意象，巧妙揭示材質與形態的錯位。後兩句筆鋒一轉，從擬態之“學溫柔”深入至本真之“失真性”，結句“恐向人間惹舊愁”更以物喻人，賦予玩偶以靈性，暗含對世情虛偽的諷喻，餘韻悠長。",
    "ci_poem": "《搗練子·布偶狗》\n針線巧，布絨柔。靜臥妝臺伴月幽。未解鈴鐺搖夜語，卻隨清夢上雲舟。\n\n注：我的仿作將布偶狗擬人化，透過“針線巧，布絨柔”展現其手工質感，“伴月幽”營造靜謐氛圍。末句“隨清夢上雲舟”暗合現代人渴望逃離現實的隱喻，既保留古典詞牌的意境美，又賦予布偶狗超越物象的情感寄託。"
}

============================== -> joke_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "笑話",
    "ci_poem": "《鷓鴣天·布偶狗》\n絨目含星尾作虹，垂蹄靜臥笑春風。\n無人自戲絨球轉，得主頻搖鈴鐸濃。\n\n偎暖日，撲簾櫳。嬌憨總在爪痕中。\n痴心不解浮生事，一抱虛溫萬事空。\n\n注：本詞以布偶狗為意象，透過“絨目含星”、“垂蹄靜臥”等細節摹寫其柔順之態。下闋“偎暖日”、“撲簾櫳”擬人化筆法，寄寓物我相忘之趣。結句“一抱虛溫”暗喻繁華終歸寂滅之理，將玩偶之趣昇華為對生命本真的哲思。",
    "joke": "小明帶他的布偶狗去寵物醫院，醫生檢查後說：“你這狗沒心跳沒呼吸，已經死了。”\n小明急了：“不可能！它剛剛還對我搖尾巴！”\n醫生嘆了口氣：“那是你兜裡的鑰匙串，走起路來叮噹響，它尾巴上的鈴鐺在共振。”\n小明沉默片刻，掏出手機拍了張照發朋友圈：“我的狗死了，但它的尾巴還在聽我走路。”\n評論區炸了：“建議主人也去查查腦子，可能也共振壞了。”"
}
```

![image-20260528142244747](images/image-20260528142244747.png)

觀察圖結構可以發現，**`node_a`**、**`node_b`**和**`node_c`**獨立於圖結構之外。

和上一節案例相比，**`router`**函式返回的是序列而非單個節點，渲染器無法推斷節點間的對映關係。

###### 2. 新增對映

透過 **`path_map`** 顯示宣告對映關係，明確下游節點集合，在提升程式碼可讀性的同時，也有助於渲染器正確展示條件邊。

當前場景下 **`path`** 返回值中的字串就是合法的節點名稱，**`path_map`** 可以是字典

```python
path_map={
    "node_a": "node_a",
    "node_b": "node_b",
    "node_c": "node_c",
}
```

也可以是列表

```python
path_map=["node_a", "node_b", "node_c"]
```

**完整案例如下**

```python
from collections.abc import Sequence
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

class OverAllState(TypedDict):
    topic: str
    content_type: str
    poem: str
    ci_poem: str
    joke: str

def node_a(state: OverAllState) -> OverAllState:
    poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的七言絕句")]).content

    return {
        "poem": poem
    }

def node_b(state: OverAllState) -> OverAllState:
    joke = model.invoke([HumanMessage(f"寫一個關於 {state['topic']} 的笑話")]).content

    return {
        "joke": joke
    }

def node_c(state: OverAllState) -> OverAllState:
    ci_poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的詞")]).content

    return {
        "ci_poem": ci_poem
    }

def router(state: OverAllState) -> Sequence[Literal["node_a", "node_b", "node_c"]]:
    if "詩" in state["content_type"]:
        return ["node_a", "node_c"]
    return ["node_b", "node_c"]

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_conditional_edges(
    START,
    router,
    path_map={
        "node_a": "node_a",
        "node_b": "node_b",
        "node_c": "node_c",
    }
    # path_map=["node_a", "node_b", "node_c"]
)
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)
builder.add_edge("node_c", END)

graph = builder.compile()
poem_res = graph.invoke({"topic": "布偶狗", "content_type": "詩"})
joke_res = graph.invoke({"topic": "布偶狗", "content_type": "笑話"})

print('=' * 30, '-> poem_res <-', '=' * 30)
print(poem_res)
print('=' * 30, '-> joke_res <-', '=' * 30)
print(joke_res)

from IPython.display import display

display(graph)
```

**輸出如下**

```json
============================== -> poem_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "詩",
    "poem": "《布偶狗》\n布偶憨然臥錦茵，牽繩隨主步香塵。\n偶因客至微昂首，原是無聲座上賓。\n\n注：我的創作思路是抓住布偶狗靜中有動的特質。首句以“憨然臥錦茵”勾勒其靜態萌態，次句“牽繩隨主步香塵”暗喻寵物與人的陪伴關係。轉句“偶因客至微昂首”捕捉其反應，既保留布偶的擬真特性，又暗示機械性動作。結句“原是無聲座上賓”點明其非生物屬性，與開篇“布偶”形成閉環。全詩透過動靜、真假的微妙轉化，賦予靜物以靈性。",
    "ci_poem": "《醉花陰·布偶狗》\n絨耳垂垂星作眸，憨臥小窗幽。棉絮裹憨態，線描眉眼，縫就三分柔。\n舊塵不染春衫袖，伴我度春秋。雖無溫舌語，月斜人靜，也解倚床頭。\n\n注：我以擬人筆法賦予布偶狗靈性，透過“絨耳垂垂”“棉絮裹憨態”等細節勾勒其柔軟形態，又於“月斜人靜”處暗藏陪伴深情。下闋“舊塵不染”暗喻其純淨守護，末句“解倚床頭”更將靜物寫活，道出玩偶與主人之間無聲的慰藉。"
}

============================== -> joke_res <- ==============================

{
    "topic": "布偶狗",
    "content_type": "笑話",
    "ci_poem": "《南歌子·布偶狗》\n絨耳垂春水，圓睛印月痕。\n棉絮縫成憨態真。\n不向朱門搖尾，臥蓬門。\n\n舊線牽雲袖，新絨補雪身。\n線頭散作淚斑紋。\n但把殘年縫進，掌中溫。\n\n注：我的布偶狗，是外婆用舊棉褲的棉花和二姐穿小的燈芯絨外套一針一線縫成的。二十年過去，棉絮從它破了洞的耳朵裡露出，像吐著舌頭。我模仿陸游“我與狸奴不出門”的意境，透過“棉絮縫春水”喻指時光在針腳裡流逝，而“線頭淚斑”則是故意縫補的裂痕——我們總要在破碎的事物裡，重新認出圓滿的形狀。",
    "joke": "好的，這是一個關於布偶狗的笑話：\n\n有一隻布偶狗，它特別特別懶，懶到什麼程度呢？它的主人叫它去撿飛盤，它都懶得動。主人決定訓練它，就扔出一個飛盤，大聲喊：“布偶，快去撿！”\n\n布偶狗懶洋洋地抬頭看了一眼飛盤落在遠處，然後又趴下了。主人很生氣，又扔了一個，它還是不理。\n\n主人無奈，只好採取了終極手段——假扮成一隻會動的布偶狗，自己衝過去把飛盤叼了回來。\n\n布偶狗一看，渾身毛髮都驚得炸了起來，它對旁邊的一隻小花狗低聲說：“天哪，你看，那玩意兒居然能自己動！它還是個永動機！嚇死狗了，好賴哦！”"
}
```

![image-20260528143421030](images/image-20260528143421030.png)

如圖所示，圖結構被正確渲染。

#### 4.2.1.3. defer node execution

某些情況下，我們希望在所有常規任務節點執行完畢後，再進行日誌、審計等收尾工作

此時可以在新增節點時設定**`defer=True`**，如下：

```python
builder.add_node("audit_node", audit_node, defer=True)
```

**`defer=True`** 的含義是：

當前節點不會在其被觸發後立即執行，而是被延遲到常規圖執行流程結束後，再在**額外的超步中**觸發執行。

這類節點適合用於：

- 日誌記錄；
- 審計檢查；
- 結果彙總；
- 收尾清理；
- 統一校驗前面節點是否已完成。

##### 4.2.1.3.1. 底層實現機制

![Defer延遲觸發底層機制](images/Defer延迟触发底层机制.png)

###### 1. 編譯階段：使用特殊 Channel

1. **`LangGraph`** 在編譯狀態圖時，會為邊建立對應的 **`Channel`**。

2. 此時會根據節點的 **`defer`** 屬性建立不同型別的 **`Channel`**，如下。

   ```python
   self.channels[branch_channel] = (
       LastValueAfterFinish(Any)
       if node.defer
       else EphemeralValue(Any, guard=False)
   )
   ```

   **`defer`** 預設值為 **`False`**

   對於普通節點，邊對應的通道型別是 **`EphemeralValue`**，可以理解為普通臨時通道；而對於 **`defer=True`** 的節點，邊對應的通道型別是特殊的 **`LastValueAfterFinish`**。

###### 2. 常規執行階段-寫入但不觸發

1. 在圖執行過程中，每個節點執行完成後，會向其下游邊對應的 **`Channel`** 寫入資料。
2. 常規的 **`Channel`** 在執行開始後處於可用狀態，被寫入後記錄在 **`updated_channels`** 列表中，從而在下一個超步中觸發下游節點的執行。
3. 但是，**`LastValueAfterFinish`** 型別的通道起初是不可用的，首次被寫入時不會新增到 **`updated_channels`** 列表中，下游節點自然不會被觸發。

###### 3. 常規流程結束後：呼叫`finish()`喚醒延遲節點

1. **`LangGraph`** 底層用 **`trigger_to_nodes`** 維護了 **邊的 `Channel` -> 節點** 的對映，是一個字典。
2. 在每個超步結束後，執行時會根據 **`updated_channels`** 判斷是否還有新的節點需要被觸發。
3. 如果 **`updated_channels`** 和 **`trigger_to_nodes`** 的 key 沒有交集，說明當前沒有新的普通節點需要繼續執行，常規執行流程已結束。
4. 此時，**`LangGraph`** 執行時會呼叫所有 **`Channel`** 的 **`finish()`** 方法。
5. 對於普通 **`Channel`** ，**`finish()`** 通常不會產生新的觸發效果；但對於 **`LastValueAfterFinish`** 型別通道，首次呼叫 **`finish()`** 時，會將內部的 **`finished`** 標記設定為 **`True`**，並返回 **`True`**。
6. 一旦 **`finished=True`**，該通道的 **`is_available()`** 就會變為 **`True`**。
7. 於是，原本被延遲的通道會被加入 **`updated_channels`**，從而在額外的超步中觸發對應的 **`defer`** 節點。

###### 4. 總結

因此，**`defer=True`** 的執行機制可以概括為：

> 觸發邊的 **`Channel`** 為特殊型別，首次寫入不觸發；常規流程結束後，特殊通道 **`finish()`**；通道變為可用；從而觸發延遲節點，後者在額外超步中執行。

##### 4.2.1.3.2. 案例

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain.messages import HumanMessage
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

class OverAllState(TypedDict):
    topic: str
    poem: str
    joke: str

def node_a(state: OverAllState) -> OverAllState:
    poem = model.invoke([HumanMessage(f"寫一首關於 {state['topic']} 的七言絕句")]).content

    return {
        "poem": poem
    }

def node_b(state: OverAllState) -> OverAllState:
    joke = model.invoke([HumanMessage(f"寫一個關於 {state['topic']} 的笑話")]).content

    return {
        "joke": joke
    }

def audit_node(state: OverAllState) -> OverAllState:
    logger.info(f"任務節點全部執行完畢，詩 {'已生成' if state['poem'] else '未生成'}，笑話 {'已生成' if state['joke'] else '未生成'}")

builder = StateGraph(state_schema=OverAllState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("audit_node", audit_node, defer=True)
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")
builder.add_edge(START, "audit_node")
builder.add_edge("node_a", END)
builder.add_edge("node_b", END)
builder.add_edge("audit_node", END)

graph = builder.compile()
res = graph.invoke({"topic": "布偶狗"})
print(res)

from IPython.display import display

display(graph)
```

在這個圖中：

- **`node_a`** 和 **`node_b`** 是普通節點，在常規流程中被觸發；
- **`audit_node`** 雖然也由 **`START`** 觸發，但由於設定了 **`defer=True`**，不會立即執行；
- **`node_a`** 和 **`node_b`** 都執行完成後，常規執行流程結束，**`audit_node`** 才會在額外的超步中執行；
- 因此，**`audit_node`** 中可以讀取到 **`node_a`** 和 **`node_b`** 已經寫入並提交後的狀態。

**輸出如下**

```json
2026-05-28 17:07:09.618 | INFO | __main__:audit_node:40 - 任務節點全部執行完畢，詩 已生成，笑話 已生成

{
    'topic': '布偶狗',
    'poem': '《詠布偶狗》\n'
            '綢身棉腑自憨嬌，靜臥無眠守寂寥。\n'
            '不吠不嗔街巷事，偎人一晌解無聊。\n'
            '\n'
            '注：我的創作思路是透過擬人化手法，賦予布偶狗以溫柔靜默的品格。'
            '首句以“綢身棉腑”點明材質，次句“守寂寥”暗合寵物陪伴的特質。'
            '後兩句透過“不吠不嗔”與“解無聊”的對比，凸顯布偶狗無聲勝有聲的治癒力量，'
            '在機械玩物中注入人文溫度。',
    'joke': '這是一個關於布偶狗的笑話：\n'
            '\n'
            '有一隻布偶狗，它什麼都好，毛茸茸的，藍眼睛，性格溫順，'
            '唯一的缺點就是——它是個布偶，不會動。\n'
            '\n'
            '它的主人每天都把它放在沙發上，假裝它在看電視、在思考狗生。\n'
            '\n'
            '有一天，主人帶了一隻真的活狗回家，想讓布偶狗有個伴。'
            '活狗非常活潑，對著布偶狗又叫又搖尾巴，但布偶狗一動不動。\n'
            '\n'
            '活狗很奇怪，繞著布偶狗轉了三圈，然後湊上去聞了聞。\n'
            '\n'
            '最後，活狗嘆了口氣，對主人說：\n'
            '\n'
            '“主人，這隻狗……是不是在用‘靜默模式’跟我交流？'
            '它的藍芽是不是斷了？”'
}
```

![image-20260528164128093](images/image-20260528164128093.png)

##### 4.2.1.3.3. 小結

**`defer=True`** 適合“最後執行”的收尾節點。

它的本質是透過特殊的 **`Channel`** 控制觸發時機：

1. 編譯階段為延遲節點建立 **`LastValueAfterFinish`** 型別通道；
2. 常規執行階段該通道可以被寫入，但不可用，不會觸發下游節點；
3. 常規流程結束後呼叫通道的 **`finish()`** 方法；
4. **`finish()`** 首次生效後將通道標記為可用；
5. 延遲節點在額外超步中被觸發執行。

> 因此， **`defer=True`** 將節點的觸發訊號延遲釋放，使該節點在常規流程結束後執行。

### 4.2.2. 動態分支（Dynamic Branch）

- **定義**：節點的後續執行路徑在 **執行時** 才確定，可以根據當前狀態、輸入資料或中間結果，動態決定要觸發哪些下游任務或跳轉到哪個下游節點。
- 特點：
  - 下游執行目標可以在執行時選擇；
  - 下游任務數量可以在執行時決定；
  - 可以為同一個下游節點動態建立多個執行任務；
  - 適合實現 Map-Reduce 式動態扇出、多工並行處理、執行時條件跳轉等場景。
  
  需要注意的是，所謂“動態”通常不是指執行時臨時建立新的節點定義。節點本身一般仍需要在圖編譯前註冊。動態性主要體現在：**執行時決定觸發哪些節點，以及為這些節點建立多少個執行任務**。
- 典型用法：
  - **`Send`**（動態扇出任務/資料）
  - **`Command(goto=...)`**（執行時跳轉到下游節點）

⚡ 核心判斷：

> **執行時決定後續執行目標或任務數量 → 動態分支**

#### 4.2.2.1. 並行節點

**`Send`** 結合 **`add_conditional_edges()`** 使用，可以用於動態扇出任務

所謂**扇出（Fan-out）**，是指一個上游節點像扇子一樣，向外分發出多個下游任務。例如，根據一個主題，同時生成詩、詞、笑話三個任務；又如，根據一個列表，為列表中的每個元素動態啟動一個處理任務。

具體來說，路由函式可以返回一個 **`Send`** 例項序列。每個 **`Send`** 例項都描述了一次獨立的任務分發：

- 分發到哪個下游節點；
- 給這個下游節點傳入什麼私有狀態。

執行時，**`LangGraph`** 會根據返回的每個 **`Send`** 例項建立對應的任務。這些任務通常會在同一個超步中並行執行。

**`Send`** 類構造器原始碼如下

```python
def __init__(self, /, node: str, arg: Any) -> None:
    """
    Initialize a new instance of the `Send` class.

    Args:
        node: The name of the target node to send the message to.
        arg: The state or message to send to the target node.
    """
    self.node = node
    self.arg = arg
```

該構造器接收兩個引數，並記錄為例項屬性：

- node：待啟動的下游節點名稱，必須是已在狀態圖中註冊的合法名稱
- arg：傳遞給下游節點的資訊，僅對**`node`**指向的節點可見，通常應是私有狀態。每個 **`Send`** 例項接收到的 **`arg`** 是獨立的，互不相干。

**例項如下**

```python
from typing import TypedDict, Literal
from collections.abc import Sequence
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek

from dotenv import load_dotenv
load_dotenv(override=True)

CONTENT_TYPES = ["poem", "ci_poem", "joke"]

model = ChatDeepSeek(
    model = "deepseek-v4-flash",
    extra_body={
        "thinking": {
            "type": "disabled"
        }
    }
)

class OverAllState(TypedDict):
    topic: str
    poem: str
    ci_poem: str
    joke: str

class WorkerState(TypedDict):
    """
    私有狀態，只對 Worker 節點可用
    """
    content_type: Literal["poem", "ci_poem", "joke"]
    prompt: str

class InputState(TypedDict):
    topic: str

class OutputState(TypedDict):
    poem: str
    ci_poem: str
    joke: str

def worker_node(state: WorkerState) -> OutputState:
    content_type = state["content_type"]
    prompt = state["prompt"]

    content = model.invoke([HumanMessage(prompt)]).content
    return {
        content_type: content
    }

def router(state: InputState) -> Sequence[Send]:
    prompt = "請生成關於 {} 的 {}"
    english2chinese = {
        "poem": "一首詩",
        "ci_poem": "一首詞",
        "joke": "一個笑話"
    }

    topic = state["topic"]

    return [Send(
            "worker_node",
            {
                "content_type": content_type,
                "prompt": prompt.format(topic, english2chinese[content_type]),
            }
        ) for content_type in CONTENT_TYPES
    ]

builder = StateGraph(state_schema=OverAllState, input_schema=InputState, output_schema=OutputState)
builder.add_node("worker_node", worker_node)
builder.add_conditional_edges(
    START,
    router,
    path_map=["worker_node"]
)
builder.add_edge("worker_node", END)

graph = builder.compile()
res = graph.invoke({"topic": "布偶狗"})
print(res)

from IPython.display import display
display(graph)
```

在這個案例中，**`router()`** 並沒有直接返回某一個固定的下游節點名稱，而是返回了多個 **`Send`** 例項：

```python
[ 
    Send("worker_node", {"content_type": "poem", ...}), 
    Send("worker_node", {"content_type": "ci_poem", ...}), 
    Send("worker_node", {"content_type": "joke", ...}), 
]
```

因此，執行時會動態建立三個指向 **`worker_node`** 的任務。三個任務執行的是同一個節點函式，但它們接收到的私有狀態不同，所以可以分別生成**詩、詞和笑話**。

**輸出如下**

```json
{
  "poem": "## 《布偶狗》\n\n它曾蜷在藤椅裡數穀粒，\n一隻耳朵垂向磨損的地板。\n現在簷角的水滴是它的心跳，\n牽動穿珠眼珠轉動。\n\n穿碎花裙的小女孩，\n用膝蓋丈量過它的靜默。\n她鬆開橡皮筋的午後，\n線縫裡滲出稚嫩的氣流。\n\n有人將米尺抖成琴絃，\n摺疊的假寐裡，\n它代替遠方的稻草人，\n在積雨的布紋中紮根。\n\n田野在練習告別，\n而它守著發芽的梯田。\n當月光填滿每道接縫，\n皮毛間湧出成群的往事。",
  "ci_poem": "《臨江仙·布偶狗》\n絨作皮毛棉作骨，琉璃眸底春凝。\n也無吠影也無驚。倚床垂耳聽，抱主索糖迎。\n\n不向殘羹爭冷炙，舊衾猶帶餘馨。\n學人解語卻無聲。偶沾星與月，懶問雨和晴。\n\n注：我以布偶狗為題，透過“絨作皮毛棉作骨”等句，以擬人手法賦予玩偶靈性。下闋“不向殘羹爭冷炙”暗喻玩偶超然物外的品性，末句“偶沾星與月”更添空靈意境，將玩偶與自然意象相融，表達出靜默相伴的永恆溫馨。",
  "joke": "# 布偶狗的笑話\n\n有一天，一隻布偶狗走進一家寵物店，對店主說：\n\n“老闆，我想買一隻真正的狗朋友。”\n\n店主看了看它，好奇地問：“你不是狗嗎？”\n\n布偶狗嘆了口氣，說：“唉，我是布偶做的，只能陪主人睡覺和賣萌，但我不會汪汪叫，也不會搖尾巴，更不會追球。每次主人想帶我出去散步，我只能在包裡安靜地坐著，感覺自己特別沒用。”\n\n店主笑了笑，說：“那你想要什麼樣的狗朋友？”\n\n布偶狗眼睛一亮：“我想要一隻真正的狗，可以帶著我去跑、去叫、去玩！我要學習怎麼當一隻好狗！”\n\n店主想了想，指著一隻活潑的小金毛說：“那這隻怎麼樣？它精力旺盛，可以教你很多。”\n\n布偶狗激動地衝過去，結果因為自己是布做的，腿太軟，直接摔了個跟頭，四腳朝天躺在地上。\n\n小金毛跑過來，聞了聞它，然後叼起它的棉花尾巴，一路拖到了狗窩裡。\n\n布偶狗掙扎著喊：“等等！我還沒學會怎麼站起來！”\n\n小金毛歪了歪頭，汪汪了兩聲，像是說：“沒事，我先教你躺平。”\n\n從此以後，布偶狗成了小金毛最好的“墊子”——每天被壓在身下睡覺，還覺得特別溫暖。\n\n布偶狗心想：“原來，當一隻合格的布偶狗朋友，最重要的技能是——當沙發。” 🛋️🐾"
}
```

![image-20260529111549501](images/image-20260529111549501.png)

此處圖結構能成功渲染的關鍵，是在 **`path_map`** 中顯式宣告瞭可能被路由到的下游節點：

```python
path_map=["worker_node"]
```

因為 **`Send`** 的目標和數量可以執行時動態決定，圖渲染器無法僅靠執行時返回值提前知道圖結構。透過 **`path_map`** 宣告候選下游節點後，渲染圖才能正確展示 **`START`** 到 **`worker_node`** 的條件邊關係。

補充說明：如果多個並行任務寫入同一個狀態欄位，通常需要為該欄位定義 reducer，用於合併多個任務的輸出。本例中三個任務分別寫入 **`poem`**、**`ci_poem`**、**`joke`** 三個不同欄位，因此不會發生同一欄位的併發合併問題。

---

#### 4.2.2.2. 條件分支

##### 4.2.2.2.1. Command介紹

**`Command`** 是 **`LangGraph`** 中用於控制圖執行的多功能原語，它的構造器可以接受四個引數，並記錄在同名類屬性中：

- **`update`**：更新圖狀態，效果等同於節點直接返回狀態更新字典；
- **`goto`**：指定節點執行完成後的跳轉目標，可用於執行時條件分支。當需要同時更新狀態並控制跳轉時，比單獨使用條件邊更合適；
- **`graph`**：存在子圖時，用於指定跳轉發生在哪一層圖中，例如從子圖跳轉到父圖；
- **`resume`**：用於恢復被中斷的圖執行，常見於 **`human-in-the-loop`** 場景。

##### 4.2.2.2.2. 用`Command`實現條件分支

可以透過 **`Command(goto=...)`** 在節點內部實現條件分支。

與 **`add_conditional_edges()`** 相比，**`Command`** 更適合“狀態更新”和“控制流跳轉”需要放在同一個節點返回值中的場景。

例如，一個節點既要更新狀態，又要根據當前狀態決定下一步跳轉目標，就可以返回：

```python
return Command(
    update={"foo": "bar"},
    goto="next_node"
)
```

**示例如下：**

```python
from typing import TypedDict, Literal
from langgraph.types import Command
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

class OverAllState(TypedDict):
    topic: str
    content_type: Literal["poem", "joke"]
    poem: str
    joke: str

def router(state: OverAllState) -> Command[Literal["poem_node", "joke_node", END]]:
    content_type = state["content_type"]

    if content_type == "poem":
        return Command (
            goto="poem_node"
        )
    elif content_type == "joke":
        return Command (
            goto="joke_node"
        )
    return Command (
        goto=END
    )

def poem_node(state: OverAllState) -> OverAllState:
    topic = state["topic"]
    prompt = f"請生成一首關於 {topic} 的七言絕句"
    poem = model.invoke([HumanMessage(prompt)]).content

    return {
        "poem": poem
    }

def joke_node(state: OverAllState) -> OverAllState:
    topic = state["topic"]
    prompt = f"請生成一個關於 {topic} 的冷笑話"
    joke = model.invoke([HumanMessage(prompt)]).content

    return {
        "joke": joke
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("router", router)
builder.add_node("poem_node", poem_node)
builder.add_node("joke_node", joke_node)
builder.add_edge(START, "router")
builder.add_edge("poem_node", END)
builder.add_edge("joke_node", END)

graph = builder.compile()
poem_res = graph.invoke({"topic": "布偶貓", "content_type": "poem"})
joke_res = graph.invoke({"topic": "布偶貓", "content_type": "joke"})

# 這裡故意傳入一個不符合 Literal["poem", "joke"] 的值，
# 用來觀察執行時兜底分支。
# 注意：Literal 主要服務於靜態型別檢查，
# 預設不會在 Python 執行時阻止非法值傳入。
illegal_res = graph.invoke({
    "topic": "布偶貓",
    "content_type": "illegal"
})

print('=' * 30, '-> poem <-', '=' * 30)
print(poem_res)
print('=' * 30, '-> joke <-', '=' * 30)
print(joke_res)
print('=' * 30, '-> illegal <-', '=' * 30)
print(illegal_res)

from IPython.display import display
display(graph)
```

上述程式碼中，**`router()`** 節點根據 **`content_type`** 的值決定下一步跳轉目標：

* 當 **`content_type == "poem"`** 時，跳轉到 **`poem_node`**；
* 當 **`content_type == "joke"`** 時，跳轉到 **`joke_node`**；
* 當傳入其他非法值時，跳轉到 **`END`**，圖直接結束。

**結果如下**

```python
============================== -> poem <- ==============================
{
    'topic': '布偶貓',
    'content_type': 'poem',
    'poem': '《布偶貓》\n雪砌絨身碧眼秋，一簾幽夢臥雲舟。\n忽聽銀鈴搖碎月，輕銜星子入西樓。\n\n（注：此詩透過“雪砌絨身”、“碧眼秋”等意象勾勒布偶貓雪白柔順的毛髮與澄澈眼眸；“臥雲舟”、“銜星子”等超現實筆法，賦予其精靈般的氣質；末句“入西樓”暗合其優雅步態與神秘秉性，整體形成月光浸染的夢幻意境。）'
}

============================== -> joke <- ==============================
{
    'topic': '布偶貓',
    'content_type': 'joke',
    'joke': '給你分享一個關於布偶貓的冷笑話：\n\n---\n\n有一天，一隻布偶貓跑去寵物店裡應聘。  \n店員問：“你有什麼特長呢？”  \n布偶貓懶洋洋地回答：“我特別軟。”  \n店員說：“還有呢？”  \n貓翻個身，露出肚皮：“你看，我連摸都不需要自己動——你只要一伸手，我自己就‘布偶’過去了。”\n\n---\n\n希望能讓你會心一笑（或者冷到打個哆嗦）😺❄️'
}

============================== -> illegal <- ==============================
{
    'topic': '布偶貓',
    'content_type': 'illegal'
}
```

![image-20260529164837663](images/image-20260529164837663.png)

這裡使用：

```python
Command[Literal["poem_node", "joke_node", END]]
```

作為 **`router()`** 的返回值型別註解。

註解不能限制 **`goto`** 在執行時只能寫這些值，而是為了讓 LangGraph 和型別檢查工具知道：這個節點可能跳轉到哪些目標。對於圖結構渲染來說，這個註解非常重要。如果不宣告，渲染出來的圖可能無法正確表達 **`router`** 節點的潛在跳轉關係。

需要注意的是，如果某個節點使用 **`Command(goto=...)`** 控制後續跳轉，一般不要再給這個節點額外新增普通下游邊。否則，普通邊和 **`Command`** 指定的跳轉都可能生效，導致多個下游節點被同時觸發。

因此，本例中只新增：

```python
builder.add_edge(START, "router")
```

而不新增類似下面這樣的邊：

```python
builder.add_edge("router", "poem_node")
builder.add_edge("router", "joke_node")
```

因為 **`router`** 的後續跳轉已經由 **`Command(goto=...)`** 決定。

---

#### 4.2.2.3. 小結

動態分支有兩類典型應用場景：

| 場景     | 典型 API                                   | 說明                                        |
| -------- | ------------------------------------------ | ------------------------------------------- |
| 動態扇出 | **`Send`** + **`add_conditional_edges()`** | 執行時建立多個任務，常用於 **`Map-Reduce`** |
| 動態跳轉 | **`Command(goto=...)`**                    | 節點內部根據狀態決定跳轉目標                |

二者的區別如下：

* **`Send`** 更強調“一個節點動態分發多個任務例項”；
* **`Command(goto=...)`** 更強調“當前節點執行完後動態跳轉到哪個節點”。

> **`Send` 解決的是：執行時要啟動多少個任務例項。**
> **`Command(goto=...)` 解決的是：當前節點執行完後要去哪裡。**

不過，無論是 **`Send`** 還是 **`Command(goto=...)`**，目標節點通常都需要提前註冊到圖中。所謂“動態”，主要是執行時動態決定任務數量、任務輸入或跳轉路徑，而不是執行時臨時建立新的節點。

## 4.3. 多分支匯聚：Fan-in

上文提到了**扇出（Fan-out）**，它是指像開啟扇子一樣，由一個上游節點分發出多個下游分支。

與之相對，**扇入（Fan-in）**是指像合攏扇子一樣，多個上游分支匯聚到同一個下游節點。

**Fan-out** 對應的是“分支結構”，**Fan-in** 對應的是“多分支匯聚結構”。

### 4.3.1. 靜態扇入

在計算機中，**“與”**表示兩個或多個條件同時滿足，而**“或”**表示兩個或多個條件任意一個滿足。

當多個上游分支同時匯入同一個下游節點時，根據觸發條件的不同，可以分成兩種情況：

- **“與”**觸發：上游所有分支全部到達才可觸發下游節點
- **“或”**觸發：任意一個分支到達，都可以觸發下游節點

需要注意，這裡的 **“與 / 或”** 只是幫助理解的類比，並不是 **`LangGraph`** 的官方術語。

#### 4.3.1.1 **“與”**觸發：等待所有上游分支到達

這是多分支匯聚中**最常見**的情況。

**`LangGraph`** 的計算圖是在一系列超步中完成的，如果能看到每個節點例項執行時的超步編號，則節點執行順序一目瞭然。

**`LangGraph`** 的節點可以透過名為 **`config`** 的有名引數獲取執行時配置

**`config`** 的後設資料中記錄了當前節點所在的 **`SuperStep`** 序號，可以透過下面的方式獲取：

```python
config["metadata"]["langgraph_step"]
```

**詳見下文。**

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig

from loguru import logger

class EmptyState(TypedDict):
    pass

def node_a(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_a 被觸發", cur_step)
    return {}

def node_b(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_b 被觸發", cur_step)
    return {}

def node_c(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_c 被觸發", cur_step)
    return {}

def node_d(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_d 被觸發", cur_step)
    return {}

def node_e(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_e 被觸發", cur_step)
    return {}

builder = StateGraph(state_schema=EmptyState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_node("node_d", node_d)
builder.add_node("node_e", node_e)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_a", "node_c")
builder.add_edge("node_b", "node_d")
builder.add_edge(["node_c", "node_d"], "node_e")

graph = builder.compile()
graph.invoke({})

from IPython.display import display
display(graph)
```

**執行結果如下**

```json
2026-06-05 14:55:01.705 | INFO     | __main__:node_a:12 - cur_step: 1, node_a 被觸發
2026-06-05 14:55:01.708 | INFO     | __main__:node_b:17 - cur_step: 2, node_b 被觸發
2026-06-05 14:55:01.710 | INFO     | __main__:node_c:22 - cur_step: 2, node_c 被觸發
2026-06-05 14:55:01.713 | INFO     | __main__:node_d:27 - cur_step: 3, node_d 被觸發
2026-06-05 14:55:01.714 | INFO     | __main__:node_e:32 - cur_step: 4, node_e 被觸發
```

![image-20260605145540986](images/image-20260605145540986.png)

由執行結果可知：

* **`node_a`** 在第 1 個超步執行；
* **`node_b`** 和 **`node_c`** 在第 2 個超步並行執行；
* **`node_d`** 在第 3 個超步執行；
* **`node_e`** 在第 4 個超步執行。

雖然 **`node_c`** 在第 2 個超步已經執行完成，但是 **`node_e`** 並不會立刻觸發。
因為這裡使用的是：

```python
builder.add_edge(["node_c", "node_d"], "node_e")
```

這表示 **`node_e`** 需要等待 **`node_c`** 和 **`node_d`** 兩個上游節點全部完成後，才會被觸發一次。

因此，這種寫法對應的是 **“與”觸發**：等待所有上游分支到達方可觸發。

#### 4.3.1.2 **“或”**觸發：任意上游分支到達即可觸發

另一種情況是：多個上游分支分別連線到同一個下游節點，但它們之間沒有顯式的同步等待關係。

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig

from loguru import logger

class EmptyState(TypedDict):
    pass

def node_a(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_a 被觸發", cur_step)
    return {}

def node_b(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_b 被觸發", cur_step)
    return {}

def node_c(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_c 被觸發", cur_step)
    return {}

def node_d(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_d 被觸發", cur_step)
    return {}

def node_e(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("cur_step: {}, node_e 被觸發", cur_step)
    return {}

builder = StateGraph(state_schema=EmptyState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_node("node_d", node_d)
builder.add_node("node_e", node_e)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_a", "node_c")
builder.add_edge("node_b", "node_d")

# 獨立觸發：node_c 完成後可以觸發 node_e
builder.add_edge("node_c", "node_e")
# 獨立觸發：node_d 完成後可以觸發 node_e
builder.add_edge("node_d", "node_e")

graph = builder.compile()
graph.invoke({})

from IPython.display import display
display(graph)
```

**執行結果如下**

```json
2026-06-05 15:09:11.715 | INFO     | __main__:node_a:12 - cur_step: 1, node_a 被觸發
2026-06-05 15:09:11.720 | INFO     | __main__:node_b:17 - cur_step: 2, node_b 被觸發
2026-06-05 15:09:11.723 | INFO     | __main__:node_c:22 - cur_step: 2, node_c 被觸發
2026-06-05 15:09:11.729 | INFO     | __main__:node_d:27 - cur_step: 3, node_d 被觸發
2026-06-05 15:09:11.729 | INFO     | __main__:node_e:32 - cur_step: 3, node_e 被觸發
2026-06-05 15:09:11.732 | INFO     | __main__:node_e:32 - cur_step: 4, node_e 被觸發
```

![image-20260605151209760](images/image-20260605151209760.png)

從執行結果可以看出，**`node_e`** 被觸發了兩次：

1. **`node_c`** 在第 2 個超步執行完成後，觸發 **`node_e`** 在第 3 個超步執行；
2. **`node_d`** 在第 3 個超步執行完成後，再次觸發 **`node_e`** 在第 4 個超步執行。

原因是這裡使用了兩條獨立的邊：

```python
builder.add_edge("node_c", "node_e")
builder.add_edge("node_d", "node_e")
```

這表示 **`node_c`** 和 **`node_d`** 都可以分別觸發 **`node_e`**，它們之間沒有同步等待關係。

因此，這種寫法對應的是 **獨立觸發**，也可以類比為 **“或”觸發**。

需要特別注意：

```python
builder.add_edge(["node_c", "node_d"], "node_e")
```

和

```python
builder.add_edge("node_c", "node_e")
builder.add_edge("node_d", "node_e")
```

不是等價寫法。

前者表示 **等待多個上游全部完成後才觸發一次**；
後者表示 **多個上游分支分別獨立觸發下游節點**。

### 4.3.2. 動態扇入-MapReduce結構

在上文我們透過 **`Send`** 動態生成了多個下游任務。

這種模式本質上是一種**動態扇出**：根據執行時資料，將一個任務拆分為多個子任務，並分別傳送給下游節點處理。

如果這些子任務分別產生中間結果，並在後續透過 **`Reducer`** 進行合併，也就是重新 **扇入** 到一個下游節點中，最終得到統一的結果，那麼就構成了典型的 **`MapReduce`** 結構。

**`MapReduce`** 是大資料計算中的經典模型，通常包含兩個核心階段：

* **`Map`：對映階段**
  將輸入資料對映為中間結果。

  在 **`LangGraph`** 中，可以理解為透過 **`Send`** 將子任務分發給多個 **`mapper`** 節點例項，每個節點例項獨立完成區域性計算：將部分輸入資料對映為中間結果。
  
* **`Reduce`：歸約階段**
  將多個子任務產生的中間結果進行彙總、合併或聚合，得到最終結果。
  
  在 **`LangGraph`** 中，通常由一個特定的 **`reducer`** 節點完成歸約：它接收上游 **`mapper`** 節點例項產生的中間結果，處理後得到計算圖的最終輸出。

本節實現一個經典的詞頻統計任務

```python
輸入資料
  |
  | hello world
  | hello Atguigu
  | hello LLM
  v

Map：對映為中間鍵值對
  |
  | (hello, 1), (world, 1)
  | (hello, 1), (Atguigu, 1)
  | (hello, 1), (LLM, 1)
  v

Shuffle / Group：按 Key 分組
  |
  | hello   -> [1, 1, 1]
  | world   -> [1]
  | Atguigu -> [1]
  | LLM     -> [1]
  v

Reduce：歸約 / 聚合
  |
  | hello   -> 3
  | world   -> 1
  | Atguigu -> 1
  | LLM     -> 1
  v

最終結果
```

需要注意，本節示例中沒有單獨實現一個 **`Shuffle`** 節點，而是把 **`Shuffle / Group`** 的邏輯也放在了 **`reducer_node`** 中完成。

在下面的示例中，我們用 **`Send`** 動態派發任務，建立了多個 **`mapper_node`** 例項。

每個 **`mapper_node`** 例項負責處理一條輸入資料，並輸出中間產物：**鍵值對**。

隨後，下游的 **`reducer_node`** 收集所有中間結果，完成 **`Shuffle / Group`** 和最終的 **`Reduce`** 聚合。

**示例如下**

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from _collections_abc import Sequence
from operator import add

from loguru import logger

class OverAllState(TypedDict):
    input_values: list[str]
    entries: Annotated[list[tuple[str, int]], add]
    word_counts: dict[str, int]

def router_map(state: OverAllState) -> Sequence[Send]:
    input_values = state["input_values"]

    tasks = []
    for input_value in input_values:
        tasks.append(
            Send(
                "mapper_node",
                {"input_value": input_value}
            )
        )

    return tasks

class MaperInputState(TypedDict):
    input_value: str

def mapper_node(state: MaperInputState) -> OverAllState:
    input_value = state["input_value"]
    words = input_value.split(" ")
    entries = []

    for word in words:
        entries.append((word, 1))

    return {
        "entries": entries
    }

def reducer_node(state: OverAllState) -> OverAllState:
    entries = state["entries"]
    logger.info("reducer entries: {}", entries)

    shuffle_dict = {}

    for k, v in entries:
        if k not in shuffle_dict:
            shuffle_dict[k] = [v]
        else:
            shuffle_dict[k].append(v)

    logger.info("reducer shuffle entries: {}", shuffle_dict)

    reduce_dict = {}

    for k, v in shuffle_dict.items():
        reduce_dict[k] = sum(v)

    return {
        "word_counts": reduce_dict
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("mapper_node", mapper_node)
builder.add_node("reducer_node", reducer_node)
builder.add_conditional_edges(START, router_map, path_map=["mapper_node"])
builder.add_edge("mapper_node", "reducer_node")
builder.add_edge("reducer_node", END)

graph = builder.compile()
word_counts = graph.invoke(
    {"input_values": [
        "hello world",
        "hello Atguigu",
        "hello LLM"
    ]}
)

print(word_counts)

from IPython.display import display
display(graph)
```

執行結果如下

![image-20260605140650633](images/image-20260605140650633.png)

```json
2026-06-05 13:52:01.917 | INFO     | __main__:reducer_node:45 - reducer entries: [('hello', 1), ('world', 1), ('hello', 1), ('Atguigu', 1), ('hello', 1), ('LLM', 1)]
2026-06-05 13:52:01.918 | INFO     | __main__:reducer_node:55 - reducer shuffle entries: {'hello': [1, 1, 1], 'world': [1], 'Atguigu': [1], 'LLM': [1]}
{
    "input_values": [
        "hello world",
        "hello Atguigu",
        "hello LLM",
    ],
    "entries": [
        ("hello", 1),
        ("world", 1),
        ("hello", 1),
        ("Atguigu", 1),
        ("hello", 1),
        ("LLM", 1),
    ],
    "word_counts": {
        "hello": 3,
        "world": 1,
        "Atguigu": 1,
        "LLM": 1,
    },
}
```

從結果可以看出，三個輸入字串分別被對映為了中間鍵值對：

```python
("hello", 1), ("world", 1)
("hello", 1), ("Atguigu", 1)
("hello", 1), ("LLM", 1)
```

由於 **`entries`** 欄位使用了 **`Reducer`**（**`LangGraph`** 狀態的 **`Reducer`**，而不是當前示例中的 **`reducer_node`**）：

```python
entries: Annotated[list[tuple[str, int]], add]
```

所以多個 **`mapper_node`** 任務例項返回的 **`entries`** 會被合併到同一個狀態欄位中。

隨後，**`reducer_node`** 讀取合併後的 **`entries`**，先按單詞進行分組：

```python
{
    "hello": [1, 1, 1],
    "world": [1],
    "Atguigu": [1],
    "LLM": [1],
}
```

再對每個分組中的數值進行求和，得到最終詞頻統計結果：

```python
{
    "hello": 3,
    "world": 1,
    "Atguigu": 1,
    "LLM": 1,
}
```

如果按照 **任務例項** 而不是 **節點定義** 來繪製執行圖，那麼這個示例實際的任務級執行圖如下所示：

```mermaid
flowchart TD
    START([__start__])

    START --> M1["mapper_node # task 1"]
    START --> M2["mapper_node # task 2"]
    START --> M3["mapper_node # task 3"]

    M1 --> R["reducer_node task"]
    M2 --> R
    M3 --> R

    R --> END([__end__])
```

需要注意，**`display(graph)`** 展示的是節點級計算圖，而不是執行時的任務例項圖。
因此在視覺化圖中只會看到一個 **`mapper_node`** 節點；但在實際執行時，**`Send`** 會根據輸入資料動態建立多個 **`mapper_node`** 任務例項。

## 4.4. 迴圈結構

### 4.4.1. 迴圈結構的實現

本節透過兩種方式實現經典的 **`ReAct`** 迴圈結構。**`LangChain Agent`** 底層執行圖架構正是 **`ReAct`** 。

**`ReAct`** 是 **`Reason + Action`** 的縮寫，即“推理 + 行動”架構。其核心思想是：

1. **Reason**：大模型根據當前訊息狀態進行推理，判斷是否需要呼叫工具；
2. **Action**：如果需要呼叫工具，則生成工具呼叫請求；
3. **Observation**：工具執行後，將執行結果以 **`ToolMessage`** 的形式返回給大模型；
4. **Loop**：大模型基於新的觀察結果繼續推理，決定是否繼續呼叫工具；
5. **Final Answer**：當大模型不再發起工具呼叫時，生成最終回答，流程結束。

因此，**`ReAct`** 本質上是一個典型的 **“LLM → Tool → LLM → Tool → ... → LLM”** 迴圈結構。

本節分別使用兩種方式實現該迴圈：

* **靜態實現**：透過 **`add_conditional_edges()`** 在圖結構中顯式定義條件路由；
* **動態實現**：透過 **`Command(goto=...)`** 在節點返回值中觸發執行時跳轉。

---

#### 4.4.1.1. 靜態實現

所謂“靜態實現”，並不是指執行路徑完全固定，而是指：

> **節點的下游候選集合在圖編譯階段已經確定，執行時只是從這些候選節點中選擇下一步。**

在本例中，**`llm_node`** 的下游候選節點是固定的：

* 如果大模型返回了 **`tool_calls`**，則進入 **`tool_node`**；
* 如果大模型沒有返回 **`tool_calls`**，則進入 **`output_node`**。

也就是說，圖結構在編譯階段已經知道 **`llm_node`** 可能流向 **`tool_node`** 或 **`output_node`**，執行時只負責判斷具體走哪一條路徑。

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langchain.messages import HumanMessage, ToolMessage, SystemMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from random import randint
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
def get_weather(city: str="北京"):
    """
    查詢指定城市當日天氣

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣晴朗，東南風三級，氣溫 25~30 ℃"

@tool(parse_docstring=True)
def get_news(domain: Literal["AI", "食品安全"]):
    """
    查詢特定領域的當日熱點

    Args:
        domain: 特定領域
    """
    if domain == "AI":
        return "Anthropic 釋出了 Claude Opus-4.8，但透過 API 用中文向它傳送“你是誰？”時，大多數情況下返回的卻是“Qwen”或“Deepseek”。"
    else:
        return "雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍"

tools = [get_weather, get_news]

model_with_tools = model.bind_tools(tools=tools)

class OverAllState(MessagesState):
    user_input: str
    final_answer: str

def input_node(state: OverAllState) ->OverAllState:
    return {
        "messages": [HumanMessage(state["user_input"])],
    }

def llm_node(state: OverAllState) -> OverAllState:
    messages = state["messages"]
    ai_msg = model_with_tools.invoke(messages)
    return {
        "messages": [ai_msg],
    }

def tool_node(state: OverAllState) -> OverAllState:
    messages = state["messages"]
    ai_msg = messages[-1]
    tool_calls = ai_msg.tool_calls

    fail_prob = 6 # 失敗機率，6表示 60% 機率失敗，7 -> 70%，8 -> 80%，依次類推

    for tool_call in tool_calls:
        if tool_call["name"] == "get_weather":
            # 生成 [0, 9] 範圍內的隨機數
            if randint(0, 9) < fail_prob: # 60% 機率因 “網路波動” 而呼叫失敗
                messages.append(
                    ToolMessage(
                        content="網路波動，呼叫失敗，請重試",
                        tool_call_id=tool_call["id"]
                    )
                )
            else:
                messages.append(get_weather.invoke(tool_call))
        elif tool_call["name"] == "get_news":
            # 生成 [0, 9] 範圍內的隨機數
            if randint(0, 9) < fail_prob: # 60% 機率因 “網路波動” 而呼叫失敗
                messages.append(
                    ToolMessage(
                        content="網路波動，呼叫失敗，請重試",
                        tool_call_id=tool_call["id"]
                    )
                )
            else:
                messages.append(get_news.invoke(tool_call))
        else:
            messages.append(
                ToolMessage(
                    content="工具名稱錯誤，呼叫失敗，請重試",
                    tool_call_id=tool_call["id"]
                )
            )

    return {
        "messages": messages
    }

def output_node(state: OverAllState) -> OverAllState:
    return {
        "final_answer": state["messages"][-1].content
    }

def router(state: OverAllState) -> Literal["tool_node", "output_node"]:
    messages = state["messages"]
    lst_msg = messages[-1]

    if lst_msg.tool_calls:
        return "tool_node"
    return "output_node"

builder = StateGraph(state_schema=OverAllState)
builder.add_node("input_node", input_node)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", tool_node)
builder.add_node("output_node", output_node)

builder.add_edge(START, "input_node")
builder.add_edge("input_node", "llm_node")
builder.add_conditional_edges(
    "llm_node",
    router
)
builder.add_edge("tool_node", "llm_node")
builder.add_edge("output_node", END)

graph = builder.compile()
ai_res = graph.invoke({
    "user_input": "幫我查詢杭州當日天氣和AI熱點",
    "messages": [SystemMessage("如果工具呼叫失敗，必須重新呼叫直至成功")]
})
food_safety_res = graph.invoke({
    "user_input": "幫我查詢當日天氣和食品安全相關的熱點",
    "messages": [SystemMessage("如果工具呼叫失敗，必須重新呼叫直至成功")]
})

print('=' * 30, '-> ai_res <-', '=' * 30)
print("user_input: ", ai_res["user_input"])
print("final_answer: ", ai_res["final_answer"])
for msg in ai_res["messages"]:
    msg.pretty_print()

print('=' * 30, '-> food_safety_res <-', '=' * 30)
print("user_input: ", food_safety_res["user_input"])
print("final_answer: ", food_safety_res["final_answer"])
for msg in food_safety_res["messages"]:
    msg.pretty_print()

from IPython.display import display
display(graph)
```

**執行結果如下**

```json
============================== -> ai_res <- ==============================
user_input:  幫我查詢杭州當日天氣和AI熱點
final_answer:  查詢成功！以下是結果彙總：

---

### 🌤️ 杭州當日天氣
- **天氣狀況**：晴朗
- **氣溫範圍**：25°C ~ 30°C
- **風力**：東南風三級

### 🤖 AI熱點
**Anthropic 釋出了 Claude Opus-4.8**，但透過 API 用中文向它傳送"你是誰？"時，大多數情況下返回的卻是"Qwen"或"Deepseek"。（這條AI新聞可能反映了當前大模型領域的一些有趣現象或爭議）

---

杭州今天天氣不錯，晴朗舒適，適合外出活動！而AI領域似乎又有了新的模型釋出動態。您還想了解其他資訊嗎？
================================[1m System Message [0m================================

如果工具呼叫失敗，必須重新呼叫直至成功
================================[1m Human Message [0m=================================

幫我查詢杭州當日天氣和AI熱點
==================================[1m Ai Message [0m==================================

好的，我來同時查詢杭州的天氣和AI熱點。
Tool Calls:
  get_weather (call_00_DPkgkfOYSBOuic3ipHj11702)
 Call ID: call_00_DPkgkfOYSBOuic3ipHj11702
  Args:
    city: 杭州
  get_news (call_01_clcon3yt50HhIKGKBaxl4926)
 Call ID: call_01_clcon3yt50HhIKGKBaxl4926
  Args:
    domain: AI
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
==================================[1m Ai Message [0m==================================

兩次呼叫都因網路波動失敗了，讓我重新嘗試查詢。
Tool Calls:
  get_weather (call_00_ruPVWhBySBDG9B9AR7vN4587)
 Call ID: call_00_ruPVWhBySBDG9B9AR7vN4587
  Args:
    city: 杭州
  get_news (call_01_ENBOMtrHXaJn7u1o7PPS6090)
 Call ID: call_01_ENBOMtrHXaJn7u1o7PPS6090
  Args:
    domain: AI
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
=================================[1m Tool Message [0m=================================
Name: get_news

Anthropic 釋出了 Claude Opus-4.8，但透過 API 用中文向它傳送“你是誰？”時，大多數情況下返回的卻是“Qwen”或“Deepseek”。
==================================[1m Ai Message [0m==================================

天氣查詢仍然失敗，我再次嘗試查詢天氣。
Tool Calls:
  get_weather (call_00_BSSyk3lOTQxZEzXLmbJr7873)
 Call ID: call_00_BSSyk3lOTQxZEzXLmbJr7873
  Args:
    city: 杭州
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
==================================[1m Ai Message [0m==================================
Tool Calls:
  get_weather (call_00_WQZzpmwpfIQfGjkO98752270)
 Call ID: call_00_WQZzpmwpfIQfGjkO98752270
  Args:
    city: 杭州
=================================[1m Tool Message [0m=================================
Name: get_weather

杭州 今天天氣晴朗，東南風三級，氣溫 25~30 ℃
==================================[1m Ai Message [0m==================================

查詢成功！以下是結果彙總：

---

### 🌤️ 杭州當日天氣
- **天氣狀況**：晴朗
- **氣溫範圍**：25°C ~ 30°C
- **風力**：東南風三級

### 🤖 AI熱點
**Anthropic 釋出了 Claude Opus-4.8**，但透過 API 用中文向它傳送"你是誰？"時，大多數情況下返回的卻是"Qwen"或"Deepseek"。（這條AI新聞可能反映了當前大模型領域的一些有趣現象或爭議）

---

杭州今天天氣不錯，晴朗舒適，適合外出活動！而AI領域似乎又有了新的模型釋出動態。您還想了解其他資訊嗎？
============================== -> food_safety_res <- ==============================
user_input:  幫我查詢當日天氣和食品安全相關的熱點
final_answer:  查詢成功！以下是您需要的資訊：

---

### 🌤️ 當日天氣（北京）
- **天氣狀況：** 晴朗
- **氣溫：** 25~30℃
- **風力：** 東南風三級

### 🔍 食品安全熱點
**雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍**
> 這是一則關於知名食品企業雙匯旗下子公司豬肉產品被檢出抗生素殘留嚴重超標的新聞，超標幅度高達37.5倍，屬於較為嚴重的食品安全問題。

---

如果您想查詢其他城市的天氣，也可以告訴我哦！
================================[1m System Message [0m================================

如果工具呼叫失敗，必須重新呼叫直至成功
================================[1m Human Message [0m=================================

幫我查詢當日天氣和食品安全相關的熱點
==================================[1m Ai Message [0m==================================

好的，我來同時查詢當日天氣和食品安全相關的熱點。
Tool Calls:
  get_weather (call_00_NkvnFHT4M4h9wwENZmyu9753)
 Call ID: call_00_NkvnFHT4M4h9wwENZmyu9753
  Args:
    city: 北京
  get_news (call_01_rbFBctitbMLZQivR1TYd2949)
 Call ID: call_01_rbFBctitbMLZQivR1TYd2949
  Args:
    domain: 食品安全
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
=================================[1m Tool Message [0m=================================
Name: get_news

雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍
==================================[1m Ai Message [0m==================================

天氣查詢因為網路波動失敗了，我重新查詢一下天氣資訊。
Tool Calls:
  get_weather (call_00_fWmSdUOseojF7PADvgOA7804)
 Call ID: call_00_fWmSdUOseojF7PADvgOA7804
  Args:
    city: 北京
=================================[1m Tool Message [0m=================================
Name: get_weather

北京 今天天氣晴朗，東南風三級，氣溫 25~30 ℃
==================================[1m Ai Message [0m==================================

查詢成功！以下是您需要的資訊：

---

### 🌤️ 當日天氣（北京）
- **天氣狀況：** 晴朗
- **氣溫：** 25~30℃
- **風力：** 東南風三級

### 🔍 食品安全熱點
**雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍**
> 這是一則關於知名食品企業雙匯旗下子公司豬肉產品被檢出抗生素殘留嚴重超標的新聞，超標幅度高達37.5倍，屬於較為嚴重的食品安全問題。

---

如果您想查詢其他城市的天氣，也可以告訴我哦！
```

![image-20260529172457629](images/image-20260529172457629.png)

本例執行圖中的迴圈結構如下：

```text
START
  ↓
input_node
  ↓
llm_node
  ├── 有 tool_calls → tool_node → llm_node
  └── 無 tool_calls → output_node → END
```

其中，迴圈發生在：

```text
llm_node → tool_node → llm_node
```

只要大模型持續返回工具呼叫，流程就會不斷回到 **`llm_node`**，形成 **`ReAct`** 迴圈。

需要注意的是，本例中“工具呼叫失敗後繼續重試”主要依賴這條系統提示詞：

```python
SystemMessage("如果工具呼叫失敗，必須重新呼叫直至成功")
```

也就是說，是否繼續重試，在當前實現中主要由大模型決定，而不是由程式邏輯強制保證。

因此，如果模型在多次工具呼叫失敗後選擇停止重試並生成最終回答，執行圖不會阻止它。

---

#### 4.4.1.2. 動態實現

除了靜態路由，我們還可以利用 **`Command`** 在執行時動態指定下一個要執行的節點。

在本節的實現中，**`llm_node`** 藉助 **`Command`** 在返回值中同時完成兩件事：

- 更新狀態；
- 控制下一步的跳轉。

這裡的 **動態** 是指：

> **節點在執行時，根據自身的執行結果，直接返回“狀態更新 + 下一跳控制指令”。**

在本例中，**`llm_node`** 呼叫大模型後，會根據返回結果決定後續流程：

* 如果 **`ai_msg.tool_calls`** 不為空，則 **`goto="tool_node"`**；
* 如果 **`ai_msg.tool_calls`** 為空，則 **`goto="output_node"`**。

這樣一來，路由邏輯就被內聚在 **`llm_node`** 節點，不再需要額外定義 **`router()`** 函式，也不再需要呼叫 **`add_conditional_edges()`** 從 **`llm_node`** 新增條件邊。

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.types import Command
from langchain.messages import HumanMessage, ToolMessage, SystemMessage
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek

from random import randint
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
def get_weather(city: str="北京"):
    """
    查詢指定城市當日天氣

    Args:
        city: 城市名稱
    """
    return f"{city} 今天天氣晴朗，東南風三級，氣溫 25~30 ℃"

@tool(parse_docstring=True)
def get_news(domain: Literal["AI", "食品安全"]):
    """
    查詢特定領域的當日熱點

    Args:
        domain: 特定領域
    """
    if domain == "AI":
        return "Anthropic 釋出了 Claude Opus-4.8，但透過 API 用中文向它傳送“你是誰？”時，大多數情況下返回的卻是“Qwen”或“Deepseek”。"
    else:
        return "雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍"

tools = [get_weather, get_news]

model_with_tools = model.bind_tools(tools=tools)

class OverAllState(MessagesState):
    user_input: str
    final_answer: str

def input_node(state: OverAllState) ->OverAllState:
    return {
        "messages": [HumanMessage(state["user_input"])],
    }

def llm_node(state: OverAllState) -> Command[Literal["tool_node", "output_node"]]:
    messages = state["messages"]
    ai_msg = model_with_tools.invoke(messages)
    if ai_msg.tool_calls:
        goto = "tool_node"
    else:
        goto = "output_node"

    return Command(
        goto=goto,
        update={
            "messages": [ai_msg],
        }
    )

def tool_node(state: OverAllState) -> OverAllState:
    messages = state["messages"]
    ai_msg = messages[-1]
    tool_calls = ai_msg.tool_calls

    fail_prob = 6 # 失敗機率，6表示 60% 機率失敗，7 -> 70%，8 -> 80%，依次類推

    for tool_call in tool_calls:
        if tool_call["name"] == "get_weather":
            # 生成 [0, 9] 範圍內的隨機數
            if randint(0, 9) < fail_prob: # 60% 機率因 “網路波動” 而呼叫失敗
                messages.append(
                    ToolMessage(
                        content="網路波動，呼叫失敗，請重試",
                        tool_call_id=tool_call["id"]
                    )
                )
            else:
                messages.append(get_weather.invoke(tool_call))
        elif tool_call["name"] == "get_news":
            # 生成 [0, 9] 範圍內的隨機數
            if randint(0, 9) < fail_prob: # 60% 機率因 “網路波動” 而呼叫失敗
                messages.append(
                    ToolMessage(
                        content="網路波動，呼叫失敗，請重試",
                        tool_call_id=tool_call["id"]
                    )
                )
            else:
                messages.append(get_news.invoke(tool_call))
        else:
            messages.append(
                ToolMessage(
                    content="工具名稱錯誤，呼叫失敗，請重試",
                    tool_call_id=tool_call["id"]
                )
            )

    return {
        "messages": messages
    }

def output_node(state: OverAllState) -> OverAllState:
    return {
        "final_answer": state["messages"][-1].content
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("input_node", input_node)
builder.add_node("llm_node", llm_node)
builder.add_node("tool_node", tool_node)
builder.add_node("output_node", output_node)

builder.add_edge(START, "input_node")
builder.add_edge("input_node", "llm_node")
builder.add_edge("tool_node", "llm_node")
builder.add_edge("output_node", END)

graph = builder.compile()
ai_res = graph.invoke({
    "user_input": "幫我查詢杭州當日天氣和AI熱點",
    "messages": [SystemMessage("如果工具呼叫失敗，必須重新呼叫直至成功")]
})
food_safety_res = graph.invoke({
    "user_input": "幫我查詢當日天氣和食品安全相關的熱點",
    "messages": [SystemMessage("如果工具呼叫失敗，必須重新呼叫直至成功")]
})

print('=' * 30, '-> ai_res <-', '=' * 30)
print("user_input: ", ai_res["user_input"])
print("final_answer: ", ai_res["final_answer"])
for msg in ai_res["messages"]:
    msg.pretty_print()

print('=' * 30, '-> food_safety_res <-', '=' * 30)
print("user_input: ", food_safety_res["user_input"])
print("final_answer: ", food_safety_res["final_answer"])
for msg in food_safety_res["messages"]:
    msg.pretty_print()

from IPython.display import display
display(graph)
```

**執行結果如下所示**

```json
============================== -> ai_res <- ==============================
user_input:  幫我查詢杭州當日天氣和AI熱點
final_answer:  以下是查詢結果：

---

### 🌤️ 杭州當日天氣
- **天氣狀況**：晴朗
- **氣溫**：25~30 ℃
- **風力**：東南風三級

### 🤖 AI 熱點
- **Anthropic 釋出了 Claude Opus-4.8**，但有趣的是，透過 API 用中文向它傳送"你是誰？"時，大多數情況下返回的卻是"Qwen"或"Deepseek"。

---

看起來杭州今天天氣不錯，適合外出活動！而AI領域這則關於Claude的有趣現象也引發了不少討論。還有其他想了解的嗎？
================================[1m System Message [0m================================

如果工具呼叫失敗，必須重新呼叫直至成功
================================[1m Human Message [0m=================================

幫我查詢杭州當日天氣和AI熱點
==================================[1m Ai Message [0m==================================

好的，我來同時查詢杭州的天氣和AI熱點。
Tool Calls:
  get_weather (call_00_QAXNeCIuy4MEe91ZiBQp0274)
 Call ID: call_00_QAXNeCIuy4MEe91ZiBQp0274
  Args:
    city: 杭州
  get_news (call_01_5hXZth3YLTZFZZKE48i62455)
 Call ID: call_01_5hXZth3YLTZFZZKE48i62455
  Args:
    domain: AI
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
=================================[1m Tool Message [0m=================================
Name: get_news

Anthropic 釋出了 Claude Opus-4.8，但透過 API 用中文向它傳送“你是誰？”時，大多數情況下返回的卻是“Qwen”或“Deepseek”。
==================================[1m Ai Message [0m==================================

天氣查詢遇到了網路波動，我重新嘗試一下。
Tool Calls:
  get_weather (call_00_ooZcTsB9ntQRU3tXDrVj7186)
 Call ID: call_00_ooZcTsB9ntQRU3tXDrVj7186
  Args:
    city: 杭州
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
==================================[1m Ai Message [0m==================================

再次重試：
Tool Calls:
  get_weather (call_00_EwVrJmFUZaYZfvkOxveK7822)
 Call ID: call_00_EwVrJmFUZaYZfvkOxveK7822
  Args:
    city: 杭州
=================================[1m Tool Message [0m=================================
Name: get_weather

杭州 今天天氣晴朗，東南風三級，氣溫 25~30 ℃
==================================[1m Ai Message [0m==================================

以下是查詢結果：

---

### 🌤️ 杭州當日天氣
- **天氣狀況**：晴朗
- **氣溫**：25~30 ℃
- **風力**：東南風三級

### 🤖 AI 熱點
- **Anthropic 釋出了 Claude Opus-4.8**，但有趣的是，透過 API 用中文向它傳送"你是誰？"時，大多數情況下返回的卻是"Qwen"或"Deepseek"。

---

看起來杭州今天天氣不錯，適合外出活動！而AI領域這則關於Claude的有趣現象也引發了不少討論。還有其他想了解的嗎？
============================== -> food_safety_res <- ==============================
user_input:  幫我查詢當日天氣和食品安全相關的熱點
final_answer:  非常抱歉，天氣查詢介面持續出現網路波動，暫時無法獲取到天氣資訊。以下是目前已獲取到的資訊：

---

### 📰 食品安全熱點
**雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍**
> 這是今日食品安全領域的一條重要新聞，涉及知名肉製品企業雙匯發展，其子公司檢測出豬肉產品中抗生素殘留超標情況較為嚴重。

---

### 🌤️ 天氣查詢
天氣介面當前多次重試均因網路波動失敗，暫時無法獲取當日天氣資訊，建議稍後再嘗試查詢。
================================[1m System Message [0m================================

如果工具呼叫失敗，必須重新呼叫直至成功
================================[1m Human Message [0m=================================

幫我查詢當日天氣和食品安全相關的熱點
==================================[1m Ai Message [0m==================================

我來為你查詢當日天氣和食品安全相關的熱點。
Tool Calls:
  get_weather (call_00_JYYAWJk569VD0TZ4LCyr0840)
 Call ID: call_00_JYYAWJk569VD0TZ4LCyr0840
  Args:
    city: 北京
  get_news (call_01_YkzloPKV0DVwL1r5nBgi8164)
 Call ID: call_01_YkzloPKV0DVwL1r5nBgi8164
  Args:
    domain: 食品安全
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
=================================[1m Tool Message [0m=================================
Name: get_news

雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍
==================================[1m Ai Message [0m==================================

天氣查詢遇到網路波動，我來重試一下。
Tool Calls:
  get_weather (call_00_MjNdBAQz2gW6EzZavsZ91123)
 Call ID: call_00_MjNdBAQz2gW6EzZavsZ91123
  Args:
    city: 北京
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
==================================[1m Ai Message [0m==================================
Tool Calls:
  get_weather (call_00_pkcSelcAJiFDNpU7II0d9212)
 Call ID: call_00_pkcSelcAJiFDNpU7II0d9212
  Args:
    city: 北京
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
==================================[1m Ai Message [0m==================================
Tool Calls:
  get_weather (call_00_QKgt5xYTos0H1c6CIS9a6172)
 Call ID: call_00_QKgt5xYTos0H1c6CIS9a6172
  Args:
    city: 北京
=================================[1m Tool Message [0m=================================

網路波動，呼叫失敗，請重試
==================================[1m Ai Message [0m==================================

非常抱歉，天氣查詢介面持續出現網路波動，暫時無法獲取到天氣資訊。以下是目前已獲取到的資訊：

---

### 📰 食品安全熱點
**雙匯發展子公司豬肉產品被抽檢出抗生素超標37.5倍**
> 這是今日食品安全領域的一條重要新聞，涉及知名肉製品企業雙匯發展，其子公司檢測出豬肉產品中抗生素殘留超標情況較為嚴重。

---

### 🌤️ 天氣查詢
天氣介面當前多次重試均因網路波動失敗，暫時無法獲取當日天氣資訊，建議稍後再嘗試查詢。
```

![image-20260529172516935](images/image-20260529172516935.png)

本例和**靜態實現**的核心區別體現在 **`llm_node`** 中：

```python
def llm_node(state: OverAllState) -> Command[Literal["tool_node", "output_node"]]:
    ai_msg = model_with_tools.invoke(state["messages"])

    if ai_msg.tool_calls:
        goto = "tool_node"
    else:
        goto = "output_node"

    return Command(
        update={
            "messages": [ai_msg],
        },
        goto=goto,
    )
```

其返回值型別：

```python
Command[Literal["tool_node", "output_node"]]
```

表明該節點返回的是一個 **`Command`** 物件，且 **`goto`** 欄位的值只能是：

- **`"tool_node"`**  
- 或 **`"output_node"`**

這是靜態約束，不會參與執行時校驗。主要作用是提升程式碼可讀性、透過靜態型別檢查，同時幫助 **`LangGraph`** 更準確地推斷圖結構。

---

#### 4.4.1.3. 小結

|            | 靜態實現                               | 動態實現                   |
| ---------- | -------------------------------------- | -------------------------- |
| 路由位置   | 路由邏輯在獨立的 **`router()`** 函式中 | 路由邏輯寫在節點返回值中   |
| 圖結構表達 | 顯式宣告條件邊，更直觀                 | 控制邏輯更內聚，程式碼更緊湊 |
| 適合場景   | 路由規則獨立、希望圖結構更清晰         | 節點執行結果直接決定下一跳 |

兩種方式都能實現 **`ReAct`** 迴圈，本質區別不在於是否能迴圈，而在於：

> **路由邏輯寫在哪裡。**

* 基於 **`add_conditional_edges()`** 的靜態實現：把控制邏輯放在圖結構定義階段；
* 基於 **`Command(goto=...)`** 的動態實現：把控制邏輯放在節點返回值中。

---

### 4.4.2. 引入遞迴限制

在存在迴圈結構的圖中，如果沒有合理的停止條件，執行圖可能會一直迴圈執行。為了避免無限迴圈，**`LangGraph`** 提供了**遞迴限制**機制，用於限制單次圖執行過程中允許執行的最大 **`SuperStep`** 數量。

當執行圖在達到停止條件之前耗盡允許的最大步數時，**`LangGraph`** 會丟擲 **`GraphRecursionError`**。開發者既可以在圖內部提前檢測剩餘步數並優雅退出，也可以在圖外部捕獲異常並集中處理。

#### 4.4.2.1. 步驟計數器

##### 4.4.2.1.1. 執行時配置物件`config`

**`LangGraph`** 執行節點時，會向節點函式注入執行時配置物件 **`config`**。該物件通常使用 **`RunnableConfig`** 型別標註，用於記錄本次執行的配置資訊和部分執行時後設資料。

節點函式的第一個引數必須是執行時狀態。如果需要訪問執行時配置，可以在狀態引數之後宣告額外引數 **`config`**。此時，**`LangGraph`** 會在呼叫節點函式之前，將執行時配置物件以關鍵字引數的方式傳入節點函式。

**`config`** 的後設資料中記錄了當前節點所在的 **`SuperStep`** 序號，可以透過下面的方式獲取：

```python
config["metadata"]["langgraph_step"]
```

需要注意的是，這裡的步驟編號對應圖執行過程中的 **`SuperStep`**，從 `1` 開始計數。對於順序執行的節點，不同節點通常位於不同的 **`SuperStep`**；對於並行執行的節點，多個節點可能處於同一個  **`SuperStep`**，因此它們讀取到的 **`langgraph_step`** 可能相同。

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig

from loguru import logger

class EmptyState(TypedDict):
    pass

def node_a(state: EmptyState, config: RunnableConfig) -> EmptyState | None:
    current_step = config["metadata"]["langgraph_step"]
    logger.info(current_step)

def node_b(state: EmptyState, config: RunnableConfig) -> EmptyState | None:
    current_step = config["metadata"]["langgraph_step"]
    logger.info(current_step)

def node_c(state: EmptyState, config: RunnableConfig) -> EmptyState | None:
    current_step = config["metadata"]["langgraph_step"]
    logger.info(current_step)

builder = StateGraph(state_schema=EmptyState)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_c", node_c)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", "node_c")
builder.add_edge("node_c", END)

graph = builder.compile()
graph.invoke({})

from IPython.display import display
display(graph)
```

執行結果如下

```
2026-05-29 19:40:07.569 | INFO     | __main__:node_a:12 - 1
2026-05-29 19:40:07.571 | INFO     | __main__:node_b:16 - 2
2026-05-29 19:40:07.573 | INFO     | __main__:node_c:20 - 3
```

![image-20260529195252649](images/image-20260529195252649.png)

可以看到，**`node_a`**、**`node_b`**、**`node_c`** 是順序執行的三個節點，因此分別處於第 **`1`**、**`2`**、**`3`** 個 **`SuperStep`**。

#### 4.4.2.2. 配置**遞迴限制**

**`recursion_limit`** 表示單次圖執行過程中允許執行的最大 **`SuperStep`** 數量。可以在呼叫執行圖時透過 **`config`** 顯式配置：

```python
graph.invoke(input, config={"recursion_limit": 10})
```

需要注意的是，**`recursion_limit` 的預設值可能隨版本變化、執行環境切換而變化**。

##### 4.4.2.2.1. 版本的變化

官方文件提到：從 **`LangGraph 1.0.6`** 開始，**`recursion_limit`** 預設為 **`1000`**，本專案執行在 **`LangGraph 1.1.2`** 版本，實測發現 **`recursion_limit`** 預設為 **`10000`**。

##### 4.4.2.2.2. 環境的變化

閱讀原始碼可知，**`LangGraph`** 執行時可能從多個來源讀取預設值

如下：

| 來源                                  | 預設值      | 說明                                                         |
| :------------------------------------ | :---------- | :----------------------------------------------------------- |
| **`langchain_core.runnables.config`** | **`25`**    | **`RunnableConfig`** 中定義的預設值，**`LangChain Agent`** 執行時生效 |
| **`langgraph._internal._config`**     | **`10000`** | **`LangGraph`** 本地圖執行時內部配置中的預設值，自定義 **`LangGraph`** 圖結構時生效 |
| **`langgraph_api.utils.config`**      | **`10011`** | **`LangGraph API / 服務側`**相關配置中的預設值               |

對於自定義圖結構的 **`LangGraph`** 執行時，其預設值取自 **`langgraph._internal._config`**，所以除錯看到的預設值為 **`10000`**。

##### 4.4.2.2.3. 最佳實踐

在實際開發中，建議顯式傳入 **`recursion_limit`**，避免不同版本、不同執行入口或不同部署方式下預設值不同導致實際執行結果和預期不符。

#### 4.4.2.3. 優雅退出：主動方法（Proactive Approach）

**`RemainingSteps`** 是 **`LangGraph`** 提供的特殊託管值，表示**剩餘可用步數**，由執行時維護。

**`LangGraph`** 執行時會根據當前步數和 **`recursion_limit`** 計算剩餘步數，並填充到 **`RemainingSteps`** 型別的狀態欄位中。開發者可以在狀態中宣告一個 **`RemainingSteps`** 型別的欄位，來獲取**剩餘可用步數**。

藉助 **`RemainingSteps`**，開發者可以在圖內部提前判斷剩餘步數是否充足，並根據剩餘步數動態路由。例如，當剩餘步數較少時，不再繼續迴圈，而是路由到 **`END`** 或兜底節點，從而讓執行圖正常結束。

這種方式是在達到遞迴限制之前主動處理，因此稱為 **主動方法（Proactive Approach）**。

**示例如下**

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.managed import RemainingSteps
from langchain_core.runnables.config import RunnableConfig

from loguru import logger

class OverAllState(TypedDict):
    remaining_steps: RemainingSteps

def loop_node(state: OverAllState, config: RunnableConfig) -> OverAllState:
    cur_step = config["metadata"]["langgraph_step"]
    remaining_steps = state["remaining_steps"]
    logger.info("loop_node, cur_step: {}, remaining_step: {}", cur_step, remaining_steps)

def router(state: OverAllState) -> Literal["loop_node", END]:
    remaining_steps = state["remaining_steps"]
    if remaining_steps < 3:
        logger.info("當前可用超步：{}，已不足2步，終止執行圖", remaining_steps)
        return END
    return "loop_node"

builder = StateGraph(state_schema=OverAllState)
builder.add_node("loop_node", loop_node)
builder.add_edge(START, "loop_node")
builder.add_conditional_edges("loop_node", router)

graph = builder.compile()
graph.invoke({}, config={"recursion_limit": 10})

from IPython.display import display
display(graph)
```

**輸出如下**

```
2026-06-01 10:23:40.412 | INFO | __main__:loop_node:14 - loop_node, cur_step: 1, remaining_step: 9
2026-06-01 10:23:40.413 | INFO | __main__:loop_node:14 - loop_node, cur_step: 2, remaining_step: 8
2026-06-01 10:23:40.414 | INFO | __main__:loop_node:14 - loop_node, cur_step: 3, remaining_step: 7
2026-06-01 10:23:40.414 | INFO | __main__:loop_node:14 - loop_node, cur_step: 4, remaining_step: 6
2026-06-01 10:23:40.415 | INFO | __main__:loop_node:14 - loop_node, cur_step: 5, remaining_step: 5
2026-06-01 10:23:40.416 | INFO | __main__:loop_node:14 - loop_node, cur_step: 6, remaining_step: 4
2026-06-01 10:23:40.417 | INFO | __main__:loop_node:14 - loop_node, cur_step: 7, remaining_step: 3
2026-06-01 10:23:40.417 | INFO | __main__:loop_node:14 - loop_node, cur_step: 8, remaining_step: 2
2026-06-01 10:23:40.418 | INFO | __main__:router:19    - 當前可用超步：2，已不足2步，終止執行圖
```

![image-20260601102425369](images/image-20260601102425369.png)

本例中，**`recursion_limit`** 被顯式設定為 **`10`**。

第 **`1`** 個 **`SuperStep`** 執行時，剩餘步數為 **`9`**；第 **`2`** 個 **`SuperStep`** 執行時，剩餘步數為 **`8`**；依次類推。。。當前**超步序號**和**剩餘步數之和**等於 **`recursion_limit`**。

第 **`8`** 個 SuperStep 執行時，剩餘步數為 **`2`**。此時路由函式判斷剩餘步數較少，不再繼續迴圈，而是路由到 **`END`**，執行圖正常結束。

這種方式在執行圖內部主動處理，不會丟擲異常，因此是**優雅退出**的**主動方法**。

#### 4.4.2.4. 異常中斷：被動方法（Reactive Approach）

如果圖中存在迴圈結構，並且執行圖在達到停止條件之前耗盡了允許的最大步數，**`LangGraph`** 會丟擲 **`GraphRecursionError`**。

開發者可以在圖外部捕獲該異常，處理遞迴限制超限的情況。由於這種方式是在異常已經發生之後再處理，因此稱為 **被動方法（`Reactive Approach`）**。

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError
from langchain_core.runnables import RunnableConfig

from loguru import logger

class EmptyState(TypedDict):
    pass

def loop_node(state: EmptyState, config: RunnableConfig) -> EmptyState:
    cur_step = config["metadata"]["langgraph_step"]
    logger.info("loop_node, cur_step: {}", cur_step)

builder = StateGraph(state_schema=EmptyState)
builder.add_node("loop_node", loop_node)
builder.add_edge(START, "loop_node")
builder.add_edge("loop_node", "loop_node")

graph = builder.compile()
try:
    graph.invoke({}, config={"recursion_limit": 10})
except GraphRecursionError as e:
    logger.info("超步數量達到最大限制，丟擲異常: {}", e)

from IPython.display import display
display(graph)
```

**執行結果如下**

```
2026-06-01 10:13:06.116 | INFO | __main__:loop_node:13 - loop_node, cur_step: 1
2026-06-01 10:13:06.117 | INFO | __main__:loop_node:13 - loop_node, cur_step: 2
2026-06-01 10:13:06.118 | INFO | __main__:loop_node:13 - loop_node, cur_step: 3
2026-06-01 10:13:06.119 | INFO | __main__:loop_node:13 - loop_node, cur_step: 4
2026-06-01 10:13:06.119 | INFO | __main__:loop_node:13 - loop_node, cur_step: 5
2026-06-01 10:13:06.120 | INFO | __main__:loop_node:13 - loop_node, cur_step: 6
2026-06-01 10:13:06.120 | INFO | __main__:loop_node:13 - loop_node, cur_step: 7
2026-06-01 10:13:06.121 | INFO | __main__:loop_node:13 - loop_node, cur_step: 8
2026-06-01 10:13:06.121 | INFO | __main__:loop_node:13 - loop_node, cur_step: 9
2026-06-01 10:13:06.122 | INFO | __main__:loop_node:13 - loop_node, cur_step: 10
2026-06-01 10:13:06.122 | INFO | __main__:<module>:24  - 超步數量達到最大限制，丟擲異常: Recursion limit of 10 reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key.
                                                    For troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT
```

![image-20260601104129478](images/image-20260601104129478.png)

本例中，**`loop_node`** 的下游仍然是 **`loop_node`** 本身，因此執行圖會不斷迴圈。由於沒有任何停止條件，當執行步數達到 **`recursion_limit=10`** 後，LangGraph 丟擲 **`GraphRecursionError`**。

這種方式雖然可以避免異常導致整個程序崩潰，但圖本身已經被異常中斷，不能像主動方法那樣正常結束。

#### 4.4.2.5. 主動方法和被動方法的對比

主動方法和被動方法的最大區別在於：

> **主動方法是在圖內部提前處理遞迴限制；被動方法是在圖外部捕獲`遞迴限制異常`。**

| 方法                                 | 超限檢測     | 處理方法                               | 控制流               |
| :----------------------------------- | :----------- | :------------------------------------- | :------------------- |
| 主動(藉助 **`RemainingSteps`**)      | 達到限制之前 | 在圖結構內部透過條件路由處理           | 圖繼續執行，正常結束 |
| 被動(捕獲 **`GraphRecursionError`**) | 超出限制之後 | 圖結構外部，透過 **`try/except`** 處理 | 圖執行被異常中斷     |

**主動方法的優勢：**

- 在圖內部實現優雅降級
- 可以將中間狀態儲存到檢查點中
- 透過返回部分結果改善使用者體驗
- 圖可以正常完成，不會丟擲異常

**被動方法的優勢：**

- 實現更簡單
- 不需要修改圖的內部邏輯
- 可以集中處理錯誤

實際開發中，如果迴圈結構本身是業務邏輯的一部分，例如 **ReAct 迴圈、多輪反思、自我修正、工具呼叫重試** 等，更推薦使用主動方法，在圖內部提前處理遞迴限制。

如果只是為了兜底防止無限迴圈，也可以保留被動方法，在最外層捕獲 **`GraphRecursionError`**，作為最後一道防線。

## 4.5. Edges總結：LangGraph中的邊

上文我們已經學習了 **`LangGraph`** 中各種邊的用法。本節對 **`LangGraph` 中的邊** 做一個系統性總結。

### 4.5.1. `LangGraph`官方對邊的定義和分類

**`Edges(邊)`** 定義了節點之間的依賴關係，決定圖如何根據當前狀態決定下一步，以及何時停止執行。

邊主要有以下幾種型別：

#### 4.5.1.1. 普通邊(Normal Edges)

**普通邊** 表示從當前節點直接流轉到下一個節點。

**例如**

```python
builder.add_edge("node_a", "node_b")
```

其含義是：**`node_a`** 執行完成後，下一步執行 **`node_b`**。

#### 4.5.1.2. 條件邊(Conditional Edges)

**條件邊** 表示當前節點執行完成後，呼叫一個 **路由函式** 來決定下一步進入**哪個或哪些**節點。

**例如**

```python
builder.add_conditional_edges("node_a", router)
```

其中，**`router`** 會根據當前圖狀態返回後續目標節點。

如果路由函式返回一個節點名，則下一步進入該節點；如果返回多個節點名，則這些目標節點會在下一個超步中並行執行。

#### 4.5.1.3. 入口點(Entry Point)

**入口點** 表示圖開始執行時，首先執行哪個節點。

本質上，入口點就是一條 **以 `START` 為起點的普通邊**。

**例如**

```python
builder.add_edge(START, "node_a")
```

其含義是：當使用者輸入進入圖時，首先執行 **`node_a`**。

**`LangGraph`** 也提供了專門的 API 來宣告入口點：

```python
builder.set_entry_point("node_a")
```

**二者是等價的。**

#### 4.5.1.4. 條件入口點(Conditional Entry Point)

**條件入口點** 表示圖開始執行時，並不固定進入某一個節點，而是先呼叫一個 **路由函式**，再根據路由結果決定首先執行哪個節點，或者哪些節點。

本質上，條件入口點就是一條 **以 `START` 為起點的條件邊**。

**例如**

```python
builder.add_conditional_edges(START, router)
```

其含義是：圖開始執行時，先執行 **`router`**，再根據 **`router`** 的返回值決定首個執行節點。

#### 4.5.1.5. 注意

1. 一個節點可以有多個出邊。此時，這些出邊對應的目標節點會在下一個超步中**並行**執行。
2. 除了上述方式，條件邊還可以透過在節點中返回 **`Command(goto=...)`** 來實現，雖然方式不同，但邊的性質和作用完全一致。
3. 在實際開發中，建議同一個節點儘量只選擇一種路由機制：
   - 要麼使用普通邊，固定流轉；
   - 要麼使用條件邊或 **`Command(goto=...)`**，動態流轉。

不要在同一個節點上同時混用普通邊和動態路由，否則多個路徑可能同時生效，最終導致執行圖邏輯混亂，與預期不符。

### 4.5.2. 指向END的終止邊

除了官方文件中列出的幾種邊，還有一類非常重要的邊：**指向 `END` 的邊**。

嚴格來說，**`END`** 不是普通業務節點，而是 **LangGraph 中的特殊終止標記**。當流程流轉到 **`END`** 時，表示該路徑不再繼續執行後續節點。

為了便於理解，可以將指向 **`END`** 的邊分為兩種情況。

#### 4.5.2.1. 終止點（Finish Point）

**終止點** 表示某個節點執行完成後，圖流程結束。

本質上，它是一條 **以 `END` 為目標點的普通邊**。

**例如**

```python
builder.add_edge("node_a", END)
```

其含義是：當 **`node_a`** 執行完成後，當前路徑終止，不再繼續執行其他節點。

**`LangGraph`** 也提供了專門的 API 來宣告結束點：

```python
builder.set_finish_point("node_a")
```

二者是等價的。

#### 4.5.2.2. 條件終止點（Conditional Finish Point）

**條件終止點** 表示圖在執行過程中，透過 **路由函式** 判斷是繼續執行後續節點，還是終止當前路徑。

本質上，它是一條 **路由結果中包含 `END` 的條件邊**。

**例如**

```python
def router(state: EmptyState) -> Literal["node_b", END]:
    if state["is_finished"]:
        return END
    return "node_b"

builder.add_conditional_edges("node_a", router)
```

其含義是：

* 如果 **`state["is_finished"]`** 為真，則返回 **`END`**，流程終止；
* 否則返回 **`"node_b"`**，繼續執行 **`node_b`**。

### 4.5.3. END和終止邊的說明

1. 在編譯後的執行圖中，**終止邊** 和 **`END`** 並沒有具體的 **`Channel`** 和 **節點** 與之對應，它們只是**終止標記**，表示執行圖的結束。
2. 終止邊的宣告可以省略，**`LangGraph`** 執行時會在沒有活躍節點時自然終止。但是，為了程式的可讀性和圖結構視覺化渲染器的正常工作，最好顯式宣告指向 **`END`** 的邊。

# 5. 節點執行與容錯機制

節點執行失敗時，如果未做任何處理，可能導致整個執行圖執行失敗。為了提升執行圖的穩定性，處理臨時故障、超時、異常恢復以及重複計算等問題，**`LangGraph`** 提供了一系列節點執行與容錯機制：重試、超時設定、異常處理和節點快取。對應關係如下。

| 問題/場景    | 對應機制                    | 機制型別             | 說明                                                         |
| ------------ | --------------------------- | -------------------- | ------------------------------------------------------------ |
| **臨時故障** | **重試 Retry**              | **節點容錯機制**     | 網路抖動、介面偶發失敗、模型服務短暫不可用，可以透過重試機制再次執行節點。 |
| **超時**     | **超時設定 Timeout**        | **節點容錯機制**     | 某個節點執行時間過長，可以透過超時限制避免圖執行被長時間阻塞。 |
| **異常恢復** | **異常處理 Error Handling** | **節點容錯機制**     | 節點丟擲異常後，透過異常捕獲、兜底邏輯、降級返回、路由到錯誤處理節點等方式恢復流程。 |
| **重複計算** | **快取 Cache**              | **節點執行最佳化機制** | 相同輸入反覆觸發耗時節點，可以透過節點快取避免重複執行，提高效能。 |

## 5.1. LangGraph的節點容錯機制

**`LangGraph`** 提供了三種異常處理機制

- **`retries`**：重試機制。節點執行失敗時，根據重試策略自動重新執行。
- **`Timeouts`**：超時控制。限制單次節點執行的最大等待時間。
- **`Error Handling`**：錯誤處理。重試次數耗盡後，執行特定的異常處理邏輯。

三者的執行順序如下：

1. 節點開始執行。
2. 如果節點執行超時或丟擲異常，本次節點嘗試失敗。
3. 重試策略 **`RetryPolicy`** 判斷該異常是否需要重試。
4. 如果滿足重試條件，並且尚未達到最大嘗試次數，則重新執行節點。
5. 如果重試次數耗盡，節點仍然失敗，則進入 **`error_handler`** 錯誤處理邏輯。
6. 如果沒有配置錯誤處理邏輯，則異常繼續向外丟擲，可能導致整個圖執行失敗。

需要注意：

* **重試機制** 是當前版本中最常用、最基礎的節點容錯能力。
* **超時控制** 和 **錯誤處理** 是較新版本引入的能力，要求 **`langgraph>=1.2`**。
* 本課程當前環境為 **`langgraph==1.1.2`**，因此重點講解重試機制和節點快取，超時控制與錯誤處理僅做概念說明。

## 5.2. 重試機制

### 5.2.1. 基本用法

重試機制用於處理臨時性異常，例如網路抖動、遠端服務短暫不可用、API 偶發失敗等。

在新增節點時，可以透過 **`retry_policy=`** 配置節點的重試策略。

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import RetryPolicy

from requests.exceptions import HTTPError
from loguru import logger

class EmptyState(TypedDict):
    pass

def node_a(state: EmptyState) -> EmptyState:
    logger.info(f"node a 執行")
    raise HTTPError("網路連線超時...")

builder = StateGraph(state_schema=EmptyState)
builder.add_node(
    "node_a",
    node_a,
    retry_policy=RetryPolicy(
        max_attempts=3,
        jitter=False
    )
)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", END)

graph = builder.compile()

try:
    graph.invoke({})
except HTTPError as e:
    logger.info("重試次數耗盡: {}", e)

from IPython.display import display
display(graph)
```

**輸出如下**

```
2026-06-01 16:44:56.684 | INFO     | __main__:node_a:12 - node a 執行
2026-06-01 16:44:57.185 | INFO     | __main__:node_a:12 - node a 執行
2026-06-01 16:44:58.186 | INFO     | __main__:node_a:12 - node a 執行
2026-06-01 16:44:58.187 | INFO     | __main__:<module>:32 - 重試次數耗盡: 網路連線超時...
```

![image-20260601164518909](images/image-20260601164518909.png)

本例中：

* **`max_attempts=3`** 表示最多嘗試 3 次。
* 這 3 次包括首次執行，而不是首次失敗後的 3 次重試。
* 因此，節點總共會被呼叫 3 次。
* 3 次全部失敗後，異常繼續向外丟擲。
* 外層的 **`try...except`** 捕獲該異常，並列印日誌。

### 5.2.2. 重試策略配置詳解

超時策略透過 **`RetryPolicy`** 配置，其主要引數如下

| 引數                   | 型別                                                         | 預設值                 | 描述                                     |
| :--------------------- | :----------------------------------------------------------- | :--------------------- | :--------------------------------------- |
| **`max_attempts`**     | **`int`**                                                    | **`3`**                | 最大嘗試次數（包括首次執行）             |
| **`initial_interval`** | **`float`**                                                  | **`0.5`**              | 第一次重試前的等待時間，單位：秒         |
| **`backoff_factor`**   | **`float`**                                                  | **`2.0`**              | 每次重試後等待時間的放大倍數             |
| **`max_interval`**     | **`float`**                                                  | **`128.0`**            | 相鄰兩次重試之間的最大等待時間，單位：秒 |
| **`jitter`**           | **`bool`**                                                   | **`True`**             | 是否為重試間隔新增隨機抖動               |
| **`retry_on`**         | **`type[Exception] | Sequence[type[Exception]] | Callable[[Exception], bool]`** | **`default_retry_on`** | 哪些異常需要觸發重試                     |

#### 5.2.2.1. `max_attempts`

**`max_attempts`** 表示最大嘗試次數，包括首次執行。

例如：

```python
RetryPolicy(max_attempts=3)
```

表示：

```text
第 1 次：首次執行
第 2 次：第 1 次重試
第 3 次：第 2 次重試
```

如果第 3 次仍然失敗，則不再繼續重試。

#### 5.2.2.2. `initial_interval`

**`initial_interval`** 表示第一次重試前的等待時間，單位為秒。

例如：

```python
RetryPolicy(initial_interval=0.5)
```

表示首次失敗後，等待 **`0.5s`** 再進行第一次重試。

#### 5.2.2.3. `backoff_factor`

**`backoff_factor`** 表示重試間隔的增長倍數。

預設情況下，**`RetryPolicy`** 使用指數退避策略：

```text
第一次失敗後：等待 initial_interval
第二次失敗後：等待 initial_interval * backoff_factor
第三次失敗後：繼續乘以 backoff_factor
```

例如：

```python
RetryPolicy(
    initial_interval=0.5,
    backoff_factor=2.0
)
```

等待時間大致為：

```text
0.5s -> 1.0s -> 2.0s -> 4.0s ...
```

#### 5.2.2.4. `max_interval`

**`max_interval`** 表示相鄰兩次重試之間的最大等待時間。

即使指數退避計算出的等待時間繼續增長，也不會超過 **`max_interval`**。

例如：

```python
RetryPolicy(
    initial_interval=1,
    backoff_factor=2,
    max_interval=5
)
```

等待時間大致為：

```text
1s -> 2s -> 4s -> 5s -> 5s ...
```

#### 5.2.2.5. `jitter`

**`jitter`** 表示是否為重試間隔新增隨機抖動（新增隨機數，可正可負）。

在併發場景中，如果大量任務同時失敗，並且按照固定間隔同時重試，可能導致服務在某個時間點被大量請求打爆。

加入 **`jitter`** 後，不同任務的重試時間會被打散，從而降低瞬時流量峰值。

上述案例中，為了讓日誌時間更穩定，觀察指數退避策略，所以設定了：

```python
RetryPolicy(jitter=False)
```

如果是生產環境，通常建議保留預設值：

```python
RetryPolicy(jitter=True)
```

#### 5.2.2.6. `retry_on`

**`retry_on`** 用於設定哪些異常需要觸發重試。

它支援三種寫法：

##### 寫法一：指定單個異常型別

```python
RetryPolicy(retry_on=HTTPError)
```

表示只有丟擲 **`HTTPError`** 時才重試。

##### 寫法二：指定多個異常型別

```python
RetryPolicy(
    retry_on=(HTTPError, ConnectionError)
)
```

表示丟擲 **`HTTPError`** 或 **`ConnectionError`** 時觸發重試。

##### 寫法三：自定義判斷函式

```python
def should_retry(exc: Exception) -> bool:
    return isinstance(exc, HTTPError)

RetryPolicy(retry_on=should_retry)
```

這種寫法最靈活。

**`should_retry`** 接收一個異常例項，返回一個布林值：

* 返回 **`True`**：表示該異常需要重試。
* 返回 **`False`**：表示該異常不需要重試。

### 5.2.3. 預設重試條件

**`retry_on`** 的預設值為 **`default_retry_on`**。

**`default_retry_on`** 是一個可呼叫物件，它接收一個 **`Exception`** 例項，並返回一個 **`bool`** 值：

```text
True  -> 需要重試
False -> 不需要重試
```

預設情況下，**`default_retry_on`** 會對大多數異常進行重試，但以下異常及其子類通常不會觸發重試：

* **`ValueError`**
* **`TypeError`**
* **`ArithmeticError`**
* **`ImportError`**
* **`LookupError`**
* **`NameError`**
* **`SyntaxError`**
* **`RuntimeError`**
* **`ReferenceError`**
* **`StopIteration`**
* **`StopAsyncIteration`**
* **`OSError`**

這些異常通常更像是程式碼邏輯錯誤、型別錯誤、語法錯誤或執行時錯誤，單純重試通常沒有意義。

對於主流 **`HTTP`** 庫中的異常，例如 **`requests`** 和 **`httpx`**，預設策略通常只對 **`5xx`** 狀態碼進行重試。

原因是：

* **`4xx`** 通常表示客戶端請求錯誤，例如引數錯誤、鑑權失敗、資源不存在等。
* **`5xx`** 通常表示服務端異常，例如服務暫時不可用、閘道器錯誤、內部服務錯誤等。

因此，**`5xx`** 更適合透過重試進行恢復。

**`default_retry_on`** 的核心邏輯如下：

```python
def default_retry_on(exc: Exception) -> bool:
    import httpx
    import requests

    if isinstance(exc, ConnectionError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return 500 <= exc.response.status_code < 600
    if isinstance(exc, requests.HTTPError):
        return 500 <= exc.response.status_code < 600 if exc.response else True
    if isinstance(
        exc,
        (
            ValueError,
            TypeError,
            ArithmeticError,
            ImportError,
            LookupError,
            NameError,
            SyntaxError,
            RuntimeError,
            ReferenceError,
            StopIteration,
            StopAsyncIteration,
            OSError,
        ),
    ):
        return False
    return True
```

## 5.3. 超時控制

### 5.3.1. 使用要求

超時控制用於限制單次節點執行的最大耗時，避免某個節點因為外部服務無響應、網路阻塞或非同步任務卡住而長時間不返回。

需要注意：

1. **版本要求**

   節點級超時控制要求：

   ```text
   langgraph>=1.2
   ```

2. **節點型別要求**

   節點級超時控制僅適用於非同步節點，即使用 **`async def`** 定義的節點。

   同步節點一旦開始執行，通常會阻塞當前執行緒。**`Python`** 程序內缺少一種通用、安全的機制，可以從外部強行終止正在執行的同步函式；如果強行中斷，可能導致資源未釋放、鎖未釋放或副作用處於不一致狀態。因此，**`LangGraph `** 的節點級超時更適合用於非同步節點。對於同步節點，應優先在節點內部使用具體庫提供的超時引數，例如 **`HTTP `** 客戶端、資料庫驅動或 **`SDK`** 自帶的 **`timeout`** 配置。

本課程當前環境為：

```text
langgraph==1.1.2
```

因此不支援該特性，本節只做概念說明。

### 5.3.2. 核心思想

超時控制的核心思想是：

> 為單次節點設定超時時間，執行時長超過超時時間，節點執行失敗，並丟擲超時異常。

在 **`add_node`** 中透過 **`timeout=`** 配置超時策略。

例如：

```python
from langgraph.types import TimeoutPolicy

builder.add_node(
    "call_model",
    call_model,
    timeout=TimeoutPolicy(run_timeout=60)
)
```

這裡的含義是：

* **`call_model`** 節點單次執行最多執行 60 秒。
* 如果超過 60 秒仍未完成，則觸發超時。
* 超時後會丟擲 **`NodeTimeoutError`**。
* 該異常會交給 **`RetryPolicy`** 判斷是否需要重試。
* 如果重試次數耗盡，才會進入錯誤處理邏輯。

### 5.3.3. TimeoutPolicy 簡要說明

**`TimeoutPolicy`** 常見引數包括：

| 引數               | 描述                                                         |
| :----------------- | :----------------------------------------------------------- |
| **`run_timeout`**  | 超時時間，即單次節點執行的最長時間                           |
| **`idle_timeout`** | 節點沒有可觀察進展（如寫狀態、流式輸出等）時的最長空閒時間   |
| **`refresh_on`**   | 空閒時間的重新整理方式，可以是手動重新整理或自動重新整理。預設為自動重新整理，此時寫狀態、流式輸出等都會重新整理 |

本課程環境暫不支援，不展開實操。

感興趣的同學參考官方文件

> https://docs.langchain.com/oss/python/langgraph/fault-tolerance#timeouts

## 5.4. 錯誤處理

### 5.4.1. 使用要求

錯誤處理機制要求：

```text
langgraph>=1.2
```

本課程當前環境為：

```text
langgraph==1.1.2
```

因此不支援該特性，本節只做概念說明。

### 5.4.2. 核心思想

錯誤處理機制用於在節點最終失敗後，執行兜底邏輯。

節點執行失敗時，整體順序如下：

```text
節點執行失敗
    ↓
是否滿足 retry_policy
    ↓
滿足則繼續重試，直到重試次數耗盡，否則直接進行下一步
    ↓
進入 error_handler
    ↓
執行兜底恢復邏輯
```

在 **`add_node`** 中透過 **`error_handler=`** 設定錯誤處理邏輯。

例如：

```python
builder.add_node(
    "call_api",
    call_api,
    retry_policy=RetryPolicy(max_attempts=3),
    error_handler=handle_api_error
)
```

其含義是：

1. **`call_api`** 執行失敗。
2. **`RetryPolicy`** 判斷是否重試。
3. 最多嘗試 3 次。
4. 3 次仍然失敗後，呼叫 **`handle_api_error`**。
5. **`handle_api_error`** 可以返回狀態更新，也可以透過 **`Command`** 路由到其他節點。

錯誤處理適合以下場景：

* API 呼叫失敗後返回兜底結果。
* 遠端服務失敗後切換到備用服務。
* 多步驟業務流程中執行補償邏輯。
* 不希望整個圖因為單個節點失敗而直接終止。

當前環境不支援該特性，不展開實操

參考官方文件

> https://docs.langchain.com/oss/python/langgraph/fault-tolerance#error-handling

## 5.5. 節點快取

### 5.5.1. 什麼是節點快取？

節點快取是指：

> 將節點的歷史執行結果儲存下來，後續當節點收到相同輸入時，不再重複執行節點函式，而是直接返回之前快取的結果。

節點快取主要用於減少重複計算，降低延遲和成本。

例如，某個節點內部需要：

* 呼叫大模型
* 呼叫外部 API
* 查詢遠端資料庫
* 執行復雜計算
* 進行耗時的資料處理

如果相同輸入會多次出現，那麼可以考慮啟用節點快取。

### 5.5.2. 適用場景

節點快取通常適用於同時滿足以下條件的場景：

1. **節點函式具有確定性**

   相同輸入應當產生相同輸出。

   例如：

   ```text
   輸入 A -> 輸出 B
   再次輸入 A -> 仍然輸出 B
   ```

2. **節點執行成本較高**

   例如大模型呼叫、API 請求、複雜計算、耗時查詢等。

3. **相同輸入會重複出現**

   例如多次除錯圖、重複執行相同流程、多個分支複用同一中間結果等。

4. **輸入能夠被快取鍵函式穩定處理**

   快取是以 **鍵值對** 形式儲存的，每個快取都有唯一的 **`Key`**，**快取鍵函式** 用於生成唯一鍵。

   預設情況下，**`CachePolicy`** 使用 **`default_cache_key`** 作為快取鍵函式。後者基於節點輸入呼叫 **`pickle`** 庫的序列化功能生成**快取唯一鍵**。

   使用預設快取鍵函式時，建議輸入儘量使用簡單、穩定、可序列化的資料結構，例如：

   * **`str`**
   * **`int`**
   * **`float`**
   * **`bool`**
   * **`dict`**
   * **`list`**
   * **`tuple`**

   如果節點輸入中包含複雜物件、檔案控制代碼、資料庫連線、模型例項、動態物件等，建議自定義 **`key_func`**，避免快取 **`Key`** 不穩定或無法生成。

### 5.5.3. 基本用法

節點快取需要兩步配置。

#### 第一步：為節點配置 `cache_policy`

在 **`add_node`** 呼叫時，透過 **`cache_policy=`** 設定節點快取策略。

```python
builder.add_node(
    "node_a",
    node_a,
    cache_policy=CachePolicy(ttl=10)
)
```

#### 第二步：編譯圖時啟用快取後端

僅僅為節點配置 **`cache_policy`** 還不夠，還需要在編譯圖時指定快取後端。

例如：

```python
graph = builder.compile(cache=InMemoryCache())
```

其中：

* **`CachePolicy`**：宣告節點是否啟用快取，以及快取策略是什麼。
* **`InMemoryCache`**：宣告快取資料實際儲存在哪裡。

如果只配置 **`cache_policy`**，但編譯圖時沒有傳入 **`cache=`**，快取不會真正生效。

**示例如下**

```python
import time
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.cache.memory import InMemoryCache
from langgraph.types import CachePolicy

from operator import add
from loguru import logger

class EmptyState(TypedDict):
    user: str
    invoke_counts: Annotated[int, add]

def node_a(state: EmptyState) -> EmptyState:
    logger.info("node_a 被呼叫, user: {}", state["user"])
    time.sleep(3) # 模擬耗時操作
    logger.info("node_a 耗時操作執行完畢")

    return {
        "invoke_counts": 1
    }

builder = StateGraph(state_schema=EmptyState)
builder.add_node(
    "node_a",
    node_a,
    cache_policy=CachePolicy(ttl=10)
)
builder.add_edge(START, "node_a")
builder.add_edge("node_a", END)

graph = builder.compile(cache=InMemoryCache())
logger.info("首次呼叫圖")
logger.info("執行結果: {}\n\n", graph.invoke({"user": "小明", "invoke_counts": 0}))
logger.info("相同輸入再次呼叫圖")
logger.info("執行結果: {}\n\n", graph.invoke({"user": "小明", "invoke_counts": 0}))
logger.info("不同輸入再次呼叫圖")
logger.info("執行結果: {}\n\n", graph.invoke({"user": "小花", "invoke_counts": 0}))
logger.info("不同輸入再次呼叫圖")
logger.info("執行結果: {}\n\n", graph.invoke({"user": "小花", "invoke_counts": 2}))
time.sleep(10) # 確保第一次呼叫快取失效
logger.info("10秒後相同輸入再次呼叫圖，此時快取已失效")
logger.info("執行結果: {}", graph.invoke({"user": "小明", "invoke_counts": 0}))

from IPython.display import display
display(graph)
```

執行日誌如下

```
2026-06-01 18:46:22.959 | INFO     | __main__:<module>:33 - 首次呼叫圖
2026-06-01 18:46:22.960 | INFO     | __main__:node_a:15 - node_a 被呼叫, user: 小明
2026-06-01 18:46:25.962 | INFO     | __main__:node_a:17 - node_a 耗時操作執行完畢
2026-06-01 18:46:25.963 | INFO     | __main__:<module>:34 - 執行結果: {'user': '小明', 'invoke_counts': 1}


2026-06-01 18:46:25.964 | INFO     | __main__:<module>:35 - 相同輸入再次呼叫圖
2026-06-01 18:46:25.965 | INFO     | __main__:<module>:36 - 執行結果: {'user': '小明', 'invoke_counts': 1}


2026-06-01 18:46:25.966 | INFO     | __main__:<module>:37 - 不同輸入再次呼叫圖
2026-06-01 18:46:25.967 | INFO     | __main__:node_a:15 - node_a 被呼叫, user: 小花
2026-06-01 18:46:28.968 | INFO     | __main__:node_a:17 - node_a 耗時操作執行完畢
2026-06-01 18:46:28.970 | INFO     | __main__:<module>:38 - 執行結果: {'user': '小花', 'invoke_counts': 1}


2026-06-01 18:46:28.970 | INFO     | __main__:<module>:39 - 不同輸入再次呼叫圖
2026-06-01 18:46:28.971 | INFO     | __main__:node_a:15 - node_a 被呼叫, user: 小花
2026-06-01 18:46:31.973 | INFO     | __main__:node_a:17 - node_a 耗時操作執行完畢
2026-06-01 18:46:31.974 | INFO     | __main__:<module>:40 - 執行結果: {'user': '小花', 'invoke_counts': 3}


2026-06-01 18:46:36.976 | INFO     | __main__:<module>:42 - 11秒後相同輸入再次呼叫圖，此時快取已失效
2026-06-01 18:46:36.977 | INFO     | __main__:node_a:15 - node_a 被呼叫, user: 小明
2026-06-01 18:46:39.979 | INFO     | __main__:node_a:17 - node_a 耗時操作執行完畢
2026-06-01 18:46:39.981 | INFO     | __main__:<module>:43 - 執行結果: {'user': '小明', 'invoke_counts': 1}
```

![image-20260601184654991](images/image-20260601184654991.png)

在該示例中，快取的 **`ttl`** 被設定為 **`10s`**。

快取失效前：

* 相同輸入會命中快取。
* 命中快取時，節點函式不會再次執行。
* 因此不會列印 **`node_a 被呼叫`**。
* 輸入不同則不會命中快取，節點函式仍然會執行。

快取失效後：

* 即使輸入相同，也會再次執行節點函式。
* 執行完成後，會重新寫入快取。

### 5.5.4. 快取策略配置詳解

快取策略透過 **`CachePolicy`** 配置，只有兩個配置項

| 引數           | 描述                                  |
| :------------- | :------------------------------------ |
| **`key_func`** | 根據節點輸入生成快取 **`Key`** 的函式 |
| **`ttl`**      | 快取鍵值對的存活時間，單位為秒        |

#### 5.5.4.1. `key_func`

**`key_func`** 用於根據節點輸入生成唯一的快取 Key。

節點快取本質上是一個 **`K-V`** 快取：

```text
快取 Key -> 節點執行結果
```

當節點再次執行時，LangGraph 會先根據當前輸入計算快取 Key：

* 如果快取 Key 已存在，並且沒有過期，則直接返回快取結果。
* 如果快取 Key 不存在，或者已經過期，則正常執行節點函式，並將結果寫入快取。

預設快取鍵函式是 **`default_cache_key`**。

其核心實現如下：

```python
def default_cache_key(*args: Any, **kwargs: Any) -> str | bytes:
    """Default cache key function that uses the arguments and keyword arguments to generate a hashable key."""
    import pickle

    # protocol 5 strikes a good balance between speed and size
    return pickle.dumps((_freeze(args), _freeze(kwargs)), protocol=5, fix_imports=False)
```

它會把節點輸入引數經過處理後，使用 **`pickle`** 序列化為位元組序列，並將後者作為快取 **`Key`**。

#### 5.5.4.2. `ttl`

**`ttl`** 表示快取的存活時間，單位為秒。

例如：

```python
CachePolicy(ttl=10)
```

表示快取結果最多儲存 10 秒。

如果設定為：

```python
CachePolicy(ttl=None)
```

表示快取不會因為時間原因自動過期。

不過在實際專案中，不建議隨意設定永久快取。

如果節點依賴外部狀態，例如：

* 當前時間
* 遠端 API 資料
* 資料庫查詢結果
* 使用者許可權
* 環境變數
* 模型版本
* 提示詞版本

那麼應該根據業務場景設定合適的 **`ttl`**，或者把這些變數納入快取 Key 的計算邏輯。

## 5.6. 全圖預設配置

### 5.6.1. 使用要求

預設配置功能要求：

```text
langgraph>=1.2
```

本課程當前環境為：

```text
langgraph==1.1.2
```

因此不支援該特性，本節只做概念說明。

### 5.6.2. 核心思想

當多個節點都需要配置相同的執行策略時，如果每個節點都重複配置，繁瑣且耗時。

例如：

```python
builder.add_node(
    "node_a",
    node_a,
    retry_policy=RetryPolicy(max_attempts=3)
)

builder.add_node(
    "node_b",
    node_b,
    retry_policy=RetryPolicy(max_attempts=3)
)

builder.add_node(
    "node_c",
    node_c,
    retry_policy=RetryPolicy(max_attempts=3)
)
```

在較新版本中，可以透過 **`set_node_defaults`** 為所有節點設定預設配置，即**全圖預設配置 `Graph defaults`**。

預設配置可以包括：

* **`retry_policy`**
* **`timeout`**
* **`error_handler`**
* **`cache_policy`**

這樣可以避免在每個 **`add_node`** 中重複相同配置。

本課程環境暫不支援，不展開實操。

參考官方文件

> https://docs.langchain.com/oss/python/langgraph/fault-tolerance#graph-defaults

## 5.7. 小結

本章介紹了 **`LangGraph`** 中節點執行與容錯相關的能力。

總結如下：

| 機制                              | 機制型別         | 作用                       | 當前課程是否重點講解          |
| :-------------------------------- | ---------------- | :------------------------- | :---------------------------- |
| **重試機制 `Retries`**            | 節點容錯機制     | 節點失敗後自動重試         | 是                            |
| **超時設定 `Timeouts`**           | 節點容錯機制     | 限制單次節點執行時間       | 否，要求 **`langgraph>=1.2`** |
| **錯誤處理 `Error Handling`**     | 節點容錯機制     | 重試耗盡後執行兜底邏輯     | 否，要求 **`langgraph>=1.2`** |
| **節點快取 `Node Cache`**         | 節點執行最佳化機制 | 快取節點歷史執行結果       | 是                            |
| **全圖預設配置 `Graph defaults`** | 預設策略配置     | 為所有節點設定預設執行策略 | 否，要求 **`langgraph>=1.2`** |

實際使用時，可以按照以下原則選擇：

1. **臨時性失敗**：優先使用 **`RetryPolicy`**。
2. **外部服務可能卡住**：使用 **`timeout`** 控制單次節點執行時間。
3. **失敗後需要兜底恢復**：使用 **`error_handler`**。
4. **相同輸入重複執行且成本較高**：使用 **`CachePolicy`**。
5. **多個節點使用相同策略**：使用 **`set_node_defaults`** 統一配置。

其中，**重試機制** 和 **節點快取** 是本課程的重點。

