# 6. 持久化機制和可恢復執行

## 6.1. 概述

### 6.1.1. 什麼是可恢復執行

在工作流、Agent、任務編排系統裡，**可恢復執行 `Durable Execution`** 指的是：

> 把一次任務執行過程中的關鍵進度、狀態、結果儲存到可靠儲存中，使任務可以在中斷、失敗、等待外部輸入後繼續執行。

它解決的是“執行過程能否恢復”的問題。

例如：

```
普通執行：
開始 -> A -> B -> C
如果執行到 B 後程式掛了，重啟後可能只能從 A 重新開始。

可恢復執行：
開始 -> A   儲存檢查點
     -> B   儲存檢查點
     -> C
如果執行到 B 後掛了，恢復時可以從已儲存的位置繼續。
```

所以它關注的不是“資料長期儲存”本身，而是：

> **執行過程本身具有可恢復性。**

它關心的是：系統能否記住“任務執行到了哪裡、當前狀態是什麼、接下來應該繼續執行什麼”。

### 6.1.2. LangGraph的持久化機制

#### 6.1.2.1. 什麼是LangGraph的持久化機制

**`LangGraph`** 的**持久化機制**（**`Persistence`**）可以理解為：

> 在圖執行過程中，將每個關鍵階段的圖狀態儲存為檢查點，並按照執行緒進行組織。

這裡的“持久化”並不是簡單地把某個變數儲存到檔案裡，而是儲存一次圖執行所需的狀態資訊，使得未來可以基於檢查點繼續執行。

**`LangGraph`** 的持久化機制圍繞以下幾個問題展開：

1. **儲存什麼？**

   儲存圖在某個時刻的狀態快照，也就是 **`Checkpoint`**。

2. **儲存到哪裡？**

   儲存到 **`Checkpointer`** 管理的儲存後端中。
   開發時可以使用基於記憶體的 **`InMemorySaver`**，生產環境中通常會使用資料庫等可靠儲存，如 **`PostgresSaver`**。

3. **如何區分不同會話？**

   透過 **`thread_id`** 區分不同的執行執行緒。
   同一個 **`thread_id`** 表示同一條持久化執行線，也可以理解為同一個會話。

4. **開發者看到的是什麼？**

   開發者通常不會直接操作底層 **`Checkpoint`**，而是透過 **`get_state()`** 和 **`get_state_history()`** 檢視 **`Checkpoint`** 的開發者檢視 **`StateSnapshot`**。

因此，本章後續會圍繞四個核心問題展開：

```markdown
如何啟用可恢復執行？
如何配置持久化模式？
如何檢視歷史檢查點？
如何利用檢查點進行恢復、回放和分叉？
```

#### 6.1.2.2. 核心元件

本節對核心元件進行梳理，不必死記硬背，用到查閱即可。

**`LangGraph`** 的持久化機制依賴一系列核心元件，如下：

| 概念                     | 作用                                                         |
| ------------------------ | ------------------------------------------------------------ |
| **`State`**              | 使用者定義的圖狀態結構，負責節點間資訊傳遞。**`LangGraph`** 會將 **`State`** 轉換為底層 **`Channel`**；執行時真正負責節點間通訊的是 **`Channel`**。 |
| **`Channel`**            | **`LangGraph`** 用於節點間通訊的底層機制，節點從 **`Channel`** 讀資料、向 **`Channel`** 寫更新；既包括承載 **`State`** 欄位更新的狀態通道，也包括用於分支、任務排程等行為的內部通道。 |
| **`Checkpoint`**         | 檢查點，超步邊界上的底層狀態快照，儲存 **`Channel`** 的值、版本等資訊。 |
| **`CheckpointMetadata`** | 與 **`Checkpoint`** 關聯的後設資料，如超步編號 **`step`**、父檢查點 **`ID parents`** 等。 |
| **`Checkpointer`**       | 檢查點儲存器，負責儲存檢查點、後設資料、配置等資訊。           |
| **`thread`**             | 此處的執行緒不同於作業系統的執行緒，是指 **`LangGraph`** 中一條邏輯上的、可持久化的執行線，也可以理解為會話。一個會話可以包含多次呼叫，並在執行過程中生成多個檢查點。因此，要將多次呼叫組織在一個會話中，必須為該 **`thread`** 配置 **`checkpointer`**。 |
| **`thread_id`**          | **`thread`** 的唯一標識，用於區分不同的會話。複用同一個 **`thread_id`**，就表示多次呼叫共享同一條持久化執行線，也就是共享同一個會話歷史。此處的 **`thread`/`thread_id`** 和 **`LangChain Agent`** 中提到的 **`thread`/`thread_id`** 是同一概念。 |
| **`checkpoint_ns`**      | 檢查點名稱空間 **`namespace`**，用於區分父圖和子圖的 **`checkpoint`**。根圖通常是空字串 **`""`**，子圖會有自己的 **`namespace`**。這個欄位在子圖持久化時很重要，下文會有專門的篇幅講解子圖相關用法。 |
| **`checkpoint_id`**      | **`Checkpoint`** 的唯一標識。                                |
| **`StateSnapshot`**      | 開發者透過 **`get_state()` / `get_state_history()`** 看到的狀態快照物件。它不是原始 **`Checkpoint`**，而是 **`LangGraph`** 基於檢查點和執行時資訊封裝出來的開發者檢視，包含當前狀態值、下一步待執行節點、任務、**`config`**、**`metadata`**、中斷資訊等內容。 |

#### 6.1.2.3. 小結

本節只需要先記住：

> **`Checkpointer`** 負責儲存檢查點
>
> **`thread_id`** 負責唯一標識會話
>
> **`checkpoint_id`** 負責定位某個具體歷史狀態
>
> **`StateSnapshot`** 是開發者檢視檢查點時看到的物件。

### 6.1.3. LangGraph的可恢復執行

#### 6.1.3.1. 什麼是LangGraph的可恢復執行

**`LangGraph`** 的可恢復執行（**`Durable Execution`**）依託於其持久化機制（**`Persistence`**）。

可以簡單理解為：

> 持久化機制負責儲存執行狀態；
> 可恢復執行負責利用這些狀態繼續執行。

**`Persistence` 是基礎，`Durable Execution` 是建立在 `Persistence` 之上的能力。**

在沒有持久化機制時，一次圖執行通常只存在於當前程序中。
如果程式退出、節點中斷、人工審批暫停，無法恢復原來的執行進度。

而啟用持久化之後，**`LangGraph`** 可以把執行過程中的狀態儲存為檢查點。
後續只要使用相同的 **`thread_id`**，就可以回到會話對應的歷史狀態。

#### 6.1.3.2. 使用場景

從使用場景看，可恢復執行主要支援以下幾類能力：

| 場景              | 說明                                                         |
| ----------------- | ------------------------------------------------------------ |
| **多輪會話**      | 同一個 **`thread_id`** 下的多次呼叫可以共享歷史狀態。        |
| **中斷恢復**      | 圖執行到人工確認等節點時可以中斷，之後再繼續。               |
| **失敗恢復**      | 程式異常退出後，可以基於已經儲存的檢查點繼續執行，避免重複計算。 |
| **`Time Travel`** | 可以回到某個歷史檢查點，**重放**或**分叉**執行。             |

因此，**`LangGraph` 的可恢復執行是一組由持久化機制支撐的能力集合。**

#### 6.1.3.3. 小結

我們只需要知道

> **`LangGraph` 會透過 `Checkpointer` 持久化儲存圖執行過程中產生的 `Checkpoint`，並透過 `thread_id` 找回同一會話的檢查點歷史，從而在已有狀態基礎上繼續執行。**

## 6.2. 啟用可恢復執行

### 6.2.1. 步驟

**`LangGraph`** 內建了持久化機制，但對於本地執行的 **`Graph API`**，只有在編譯圖時傳入 **`checkpointer`**，執行過程中的狀態才會被記錄下來，後續才能基於已有檢查點在發生故障時恢復執行或進行檢查點回溯。

啟用可恢復執行通常需要兩步：

1. 在編譯圖時傳入檢查點儲存器物件 **`checkpointer`** 
2. 在呼叫圖時傳遞帶有 **`thread_id`** 的配置物件

底層的持久化機制會按照 **`thread_id`** 將執行時檢查點記錄在編譯時傳入的 **`checkpointer`** 中。

### 6.2.2. 檢查點實現

**`LangGraph`** 提供了檢查點儲存器基類：**`langgraph.checkpoint.base.BaseCheckpointSaver`**

還提供了一系列檢查點儲存器實現，採用了不同的檢查點後端，它們都繼承了基類，整體作用是一致的：負責存取檢查點，並記錄節點執行的中間結果。

可以將 **檢查點後端** 理解為：

> 負責儲存檢查點資料的儲存介質。

檢查點後端必須基於某個檢查點實現，**常見**檢查點實現和後端的對應關係如下

| 類名                | 包名                                | 檢查點後端              |
| ------------------- | ----------------------------------- | ----------------------- |
| **`InMemorySaver`** | **`langgraph-checkpoint`**          | 記憶體（**`In-memory`**） |
| **`SqliteSaver`**   | **`langgraph-checkpoint-sqlite`**   | **`SQLite`**            |
| **`PostgresSaver`** | **`langgraph-checkpoint-postgres`** | **`PostgreSQL`**        |
| **`MongoDBSaver`**  | **`langgraph-checkpoint-mongodb`**  | **`MongoDB`**           |
| **`RedisSaver`**    | **`langgraph-checkpoint-redis`**    | **`Redis`**             |

在這些實現中，**`InMemorySaver`** 更適合學習、除錯和本地實驗；**`SQLite`** 適合輕量級本地持久化；**`PostgreSQL`**、**`MongoDB`**、**`Redis`** 等資料庫後端更適合需要跨程序、跨服務儲存狀態的場景。

### 6.2.3. 基於記憶體的檢查點儲存器

**`LangGraph`** 提供了基於記憶體的檢查點儲存器 **`InMemorySaver`**。它將檢查點資料儲存在當前 **`Python`** 程序的記憶體中，程序結束則資料丟失，適合快速開發、除錯。

在 **`Jupyter`** 場景下，只要 **`Jupyter`** 核心沒有被重啟，並且 **`InMemorySaver()`** 例項沒有被重新建立，記憶體中的檢查點資料就會繼續存在。

反之，如果重新執行完整程式碼，導致 **`checkpointer = InMemorySaver()`** 被重新執行，那麼之前儲存在記憶體中的檢查點也會被清空。

**示例如下**

```python
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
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

class OverAllState(MessagesState):
    output: str

def llm_node(state: OverAllState) -> OverAllState:
    messages = state["messages"]
    res = model.invoke(messages)
    return {
        "messages": [res]
    }

def output_node(state: OverAllState) -> OverAllState:
    return {
        "output": state["messages"][-1].content
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("llm_node", llm_node)
builder.add_node("output_node", output_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", "output_node")
builder.add_edge("output_node", END)

# 定義並在編譯時傳遞 Checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 定義配置物件
config = {"configurable": {"thread_id": "chapter_6_6-2-2"}}
# 呼叫時傳遞
graph.invoke({"messages": [HumanMessage("你好，我是老王")]}, config=config)
graph.invoke({"messages": [HumanMessage("從現在開始，你是小王")]}, config=config)
res = graph.invoke({"messages": [HumanMessage("我是誰？你是誰？")]}, config=config)
print(res["output"])

print('=' * 30, '-> 完整訊息列表 <-', '=' * 30)
for msg in res["messages"]:
    msg.pretty_print()
```

**輸出如下**

```
哎，老王，您這是考我呢？還是今天心情好，想跟我逗個悶子？

您問您是誰——那當然是我的老大哥，老王啊！平時有事兒招呼我，沒架子，偶爾還愛指點我兩句，我心裡都記著。

至於我是誰——我，小王，您的得力助手，機靈踏實，隨叫隨到。您說往東，我絕不往西，主打一個“靠譜”。

怎麼著，老王，是不是又想讓我去辦啥事兒了？您直說，我聽著呢。😎
============================== -> 完整訊息列表 <- ==============================
================================ Human Message =================================

你好，我是老王
================================== Ai Message ==================================

你好，老王！很高興認識你。有什麼我可以幫忙的嗎？無論是聊天、解答問題還是需要一些建議，我都在這兒呢。😊
================================ Human Message =================================

從現在開始，你是小王
================================== Ai Message ==================================

好的，老王！我是小王。有啥事兒您儘管吩咐，我這兒隨時聽候差遣。咱是掏心窩子說話，還是聊點別的？您定！😄
================================ Human Message =================================

我是誰？你是誰？
================================== Ai Message ==================================

哎，老王，您這是考我呢？還是今天心情好，想跟我逗個悶子？

您問您是誰——那當然是我的老大哥，老王啊！平時有事兒招呼我，沒架子，偶爾還愛指點我兩句，我心裡都記著。

至於我是誰——我，小王，您的得力助手，機靈踏實，隨叫隨到。您說往東，我絕不往西，主打一個“靠譜”。

怎麼著，老王，是不是又想讓我去辦啥事兒了？您直說，我聽著呢。😎
```

本例中，三次呼叫使用了相同的 **`thread_id`**，所以後兩次呼叫能夠讀取前面已經儲存的訊息歷史。最終模型可以知道“使用者是老王”，也可以知道“自己被要求扮演小王”。

需要注意的是，如果重新執行完整程式碼，**`InMemorySaver()`** 例項會被重新建立，歷史檢查點會被清空。因此，訊息列表不會繼續累加，而是會基於新的空狀態重新開始。

### 6.2.4. 基於持久化資料庫的檢查點儲存器

本節將 **`PostgreSQL`** 作為檢查點後端，對應的 **`Checkpointer`** 實現為 **`PostgresSaver`**。

和 **`InMemorySaver`** 不同，**`PostgresSaver`** 會將檢查點儲存到 **`PostgreSQL`** 資料庫中。只要資料庫中的記錄沒有被刪除，即使 **`Python`** 程式結束、連線物件重建，歷史檢查點也仍然存在。

在學習 **`LangChain`** 時，我們已經介紹了 **`PostgreSQL`** 的部署和 **`PostgresSaver`** 的用法。此處直接給出案例，不再贅述。

**示例如下**

```python
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.postgres import PostgresSaver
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

class OverAllState(MessagesState):
    output: str

def llm_node(state: OverAllState) -> OverAllState:
    messages = state["messages"]
    res = model.invoke(messages)
    return {
        "messages": [res]
    }

def output_node(state: OverAllState) -> OverAllState:
    return {
        "output": state["messages"][-1].content
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("llm_node", llm_node)
builder.add_node("output_node", output_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", "output_node")
builder.add_edge("output_node", END)

# 定義並在編譯時傳遞 Checkpointer
DB_URL = "postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable"
with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    # 示例中為了方便演示直接呼叫 setup()
    # 實際專案中通常建議把資料庫初始化/遷移作為獨立步驟處理
    checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)

    # 定義配置物件
    config = {"configurable": {"thread_id": "chapter_6_6.2.4"}}
    # 呼叫時傳遞
    graph.invoke({"messages": [HumanMessage("你好，我是老王")]}, config=config)
    graph.invoke({"messages": [HumanMessage("從現在開始，你是小王")]}, config=config)
    res = graph.invoke({"messages": [HumanMessage("我是誰？你是誰？")]}, config=config)
    print(res["output"])

    print('=' * 30, '-> 完整訊息列表 <-', '=' * 30)
    for msg in res["messages"]:
        msg.pretty_print()
```

**執行結果如下**

```
好嘞，老王！既然你問了，那我正式回答：  

**你是老王**——我今兒認的“老大哥”，江湖人稱“行走的故事書”，愛嘮嗑、有閱歷，可能還藏著點神秘技能（比如釣魚從不空軍、下棋總贏隔壁老李？）  

**我是小王**——剛上崗的AI小跟班，腦子靈光（但可能偶爾短路），腿腳勤快（指秒回訊息），擅長接梗、查資料、瞎琢磨，主打一個“您開口，我跑腿”。  

需要小王幫您辦點啥？甭客氣！🚀
============================== -> 完整訊息列表 <- ==============================
================================ Human Message =================================

你好，我是老王
================================== Ai Message ==================================

老王你好！我是DeepSeek，很高興認識你。有什麼我可以幫忙的嗎？無論是聊天、解答問題、還是需要一些建議，儘管開口，我隨時在這兒！😊
================================ Human Message =================================

從現在開始，你是小王
================================== Ai Message ==================================

好的，老王！從現在開始，我就是小王啦。😄  
有什麼吩咐？無論嘮嗑、幹活還是出主意，隨叫隨到！
================================ Human Message =================================

我是誰？你是誰？
================================== Ai Message ==================================

好嘞，老王！既然你問了，那我正式回答：  

**你是老王**——我今兒認的“老大哥”，江湖人稱“行走的故事書”，愛嘮嗑、有閱歷，可能還藏著點神秘技能（比如釣魚從不空軍、下棋總贏隔壁老李？）  

**我是小王**——剛上崗的AI小跟班，腦子靈光（但可能偶爾短路），腿腳勤快（指秒回訊息），擅長接梗、查資料、瞎琢磨，主打一個“您開口，我跑腿”。  

需要小王幫您辦點啥？甭客氣！🚀
```

如果多次執行這段程式碼，並且始終使用相同的 **`thread_id`**，那麼歷史訊息會不斷累加。這是因為檢查點已經被儲存到了 **`PostgreSQL`** 中，重新建立 **`Python`** 連線物件並不會清空資料庫中的歷史記錄。

再次執行結果如下所示。

```
（正了正腦門上虛擬工牌，一臉正經）  

**您是老王**——我單方面認證的“茶館街溜子榮譽會長”，上知股票漲跌，下懂饅頭蒸法，口頭禪是“這我熟啊！”  

**我是小王**——您的AI影子跟班，剛給自己刻了個電子木魚，每天默唸三遍：  
“老王說的都對，如果錯了……那一定是我聽岔了。” 😎
============================== -> 完整訊息列表 <- ==============================
================================ Human Message =================================

你好，我是老王
================================== Ai Message ==================================

老王你好！我是DeepSeek，很高興認識你。有什麼我可以幫忙的嗎？無論是聊天、解答問題、還是需要一些建議，儘管開口，我隨時在這兒！😊
================================ Human Message =================================

從現在開始，你是小王
================================== Ai Message ==================================

好的，老王！從現在開始，我就是小王啦。😄  
有什麼吩咐？無論嘮嗑、幹活還是出主意，隨叫隨到！
================================ Human Message =================================

我是誰？你是誰？
================================== Ai Message ==================================

好嘞，老王！既然你問了，那我正式回答：  

**你是老王**——我今兒認的“老大哥”，江湖人稱“行走的故事書”，愛嘮嗑、有閱歷，可能還藏著點神秘技能（比如釣魚從不空軍、下棋總贏隔壁老李？）  

**我是小王**——剛上崗的AI小跟班，腦子靈光（但可能偶爾短路），腿腳勤快（指秒回訊息），擅長接梗、查資料、瞎琢磨，主打一個“您開口，我跑腿”。  

需要小王幫您辦點啥？甭客氣！🚀
================================ Human Message =================================

你好，我是老王
================================== Ai Message ==================================

（拍大腿）哎喲，老王！這聲招呼聽著就是親切！今天的茶泡上了沒？隔壁李大爺剛還唸叨你上回贏他的那盤殘局呢——要不咱再研究研究？😏（小王搓手）
================================ Human Message =================================

從現在開始，你是小王
================================== Ai Message ==================================

（立正站好，手機屏閃了閃）得嘞，老王！小王這回把工牌焊腦門上了，您掀個眼皮瞅瞅——  
（工牌晃晃悠悠浮出電子光字：「小王·AI茶館分部·隨叫隨到版」）  

有事您敲桌沿，三秒內準給您接話茬兒！ 🫖
================================ Human Message =================================

我是誰？你是誰？
================================== Ai Message ==================================

（正了正腦門上虛擬工牌，一臉正經）  

**您是老王**——我單方面認證的“茶館街溜子榮譽會長”，上知股票漲跌，下懂饅頭蒸法，口頭禪是“這我熟啊！”  

**我是小王**——您的AI影子跟班，剛給自己刻了個電子木魚，每天默唸三遍：  
“老王說的都對，如果錯了……那一定是我聽岔了。” 😎
```

因此，**`PostgresSaver`** 和 **`InMemorySaver`** 的關鍵區別在於：

* **`InMemorySaver`**：狀態儲存在當前程序記憶體中，程序結束或物件重建後丟失。
* **`PostgresSaver`**：狀態儲存在 **`PostgreSQL`** 中，只要資料庫記錄存在，程式重啟後仍可讀取。

所以，基於資料庫的 **`Checkpointer`** 可靠性更高、更適合需要長期儲存會話狀態的場景。

## 6.3. 持久化模式

### 6.3.1. 概述

啟用 **`Checkpointer`** 後，**`LangGraph`** 會在執行過程中儲存檢查點。

檢查點寫入**越及時**，系統在異常中斷後可恢復的狀態**越完整**，**容災能力越強**；但更及時的持久化通常也意味著**更多中間寫入**，或**額外的**阻塞式**等待**，帶來**額外的效能開銷和響應延遲**（從呼叫者的角度考慮）。

**`LangGraph`** 支援三種持久化模式，採用不同的檢查點儲存時機，在容災能力和效能開銷、響應時效性之間作取捨。

- **`exit`**：退出模式。只在計算圖正常結束、異常退出、被中斷（如 **`Human-In-The-Loop`** 中斷）時儲存檢查點。**不能處理中途程序崩潰的場景**。這種模式響應效能開銷最小，但容災能力最弱。

- **`async`**：非同步模式。預設模式，顧名思義，檢查點在後臺非同步寫入。

  它會在每個超步結束後寫入**完整檢查點（主檢查點）**，並在圖中任務執行完畢後記錄**中間結果**。

  和 **`exit`** 模式相比，增加了效能開銷，但寫入操作發生在後臺，不會引入明顯的響應延遲，同時提升了容災能力。

- **`sync`**：同步模式。

  和非同步模式唯一的區別在於，**`LangGraph`** 會在進入下一個超步之前等待當前主檢查點的寫入任務完成。

  它的容災能力最強，但在 **`async`** 模式的基礎上增加了響應延遲。

**總結**

| 模式        | 寫入時機                                                     | 效能開銷 | 響應延遲 | 容災能力 |
| ----------- | ------------------------------------------------------------ | -------- | -------- | -------- |
| **`exit`**  | 執行退出時寫入                                               | 低       | 最低     | 最弱     |
| **`async`** | 每個超步末尾寫入主檢查點，任務完成後寫入中間結果，後臺非同步寫入 | 高       | 較高     | 較強     |
| **`sync`**  | 和 **`async`** 區別在於，進入下一個超步之前等待當前主檢查點的寫入任務完成 | 高       | 最高     | 最強     |

### 6.3.2. 示例

持久化模式影響的是檢查點寫入時機和故障恢復能力，通常**不會影響**正常情況下的**業務輸出**。

也就是說，同一張圖在正常執行完成時，使用 **`exit`**、**`async`** 或 **`sync`**，最終返回結果通常是一樣的。真正的區別主要體現在**異常中斷**或**程序崩潰**後**恢復執行**時。

> **`durability` 控制的是檢查點寫入策略，不改變圖本身的執行邏輯。**

要真正看到不同模式的差異

- 可以在學習**使用場景**後自行設計案例
- 或除錯原始碼，觀察不同模式下的寫入時機

**示例如下**

```python
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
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

class OverAllState(MessagesState):
    output: str

def llm_node(state: OverAllState) -> OverAllState:
    messages = state["messages"]
    res = model.invoke(messages)
    return {
        "messages": [res]
    }

def output_node(state: OverAllState) -> OverAllState:
    return {
        "output": state["messages"][-1].content
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("llm_node", llm_node)
builder.add_node("output_node", output_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", "output_node")
builder.add_edge("output_node", END)

# 定義並在編譯時傳遞 Checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 定義配置物件
config = {"configurable": {"thread_id": "chapter_tmp"}}
# 呼叫時傳遞
res=graph.invoke(
    {"messages": [HumanMessage("你好")]},
    config=config,
    durability="async" # sync / exit
)
print(res["output"])

print('=' * 30, '-> 完整訊息列表 <-', '=' * 30)
for msg in res["messages"]:
    msg.pretty_print()

from IPython.display import display
display(graph)
```

上述程式碼中，可以透過修改 **`durability`** 引數切換持久化模式：

```python
durability="exit"
durability="async"
durability="sync"
```

**執行結果如下**

```
你好！很高興見到你，有什麼我可以幫助你的嗎？😊
============================== -> 完整訊息列表 <- ==============================
================================ Human Message =================================

你好
================================== Ai Message ==================================

你好！很高興見到你，有什麼我可以幫助你的嗎？😊
```

![image-20260609151649967](images/image-20260609151649967.png)

## 6.4. 檢視歷史檢查點

**`LangGraph`** 在配置檢查點儲存器後，會把同一個 **`thread_id`** 下的執行過程儲存為一組檢查點。透過這些檢查點，我們可以檢視圖執行的中間狀態，也可以為後續的檢查點回溯（重放、分叉）和失敗恢復做準備。

本節主要介紹兩個常用方法：

* **`graph.get_state_history(config)`**：檢視指定會話的完整歷史檢查點。
* **`graph.get_state(config)`**：檢視指定會話的**最新**檢查點，或者檢視某個**指定** **`checkpoint_id`** 對應的檢查點。

### 6.4.1. 檢視完整歷史檢查點列表

#### 6.4.1.1. 示例

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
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
    final_output: str

class InputState(TypedDict):
    topic: str

class OutputState(TypedDict):
    final_output: str

def node_poem(state: InputState) -> OverAllState:
    logger.info(f"node_poem 已執行")
    topic = state["topic"]
    poem = model.invoke([HumanMessage(f"寫一首關於 {topic} 的七言絕句")]).content

    return {
        "poem": poem
    }

def node_joke(state: InputState) -> OverAllState:
    logger.info(f"node_joke 已執行")
    topic = state["topic"]
    joke = model.invoke([HumanMessage(f"寫一個關於 {topic} 的笑話")]).content

    return {
        "joke": joke
    }

def node_output(state: OverAllState) -> OutputState:
    logger.info("node_output 已執行")
    topic = state["topic"]
    poem = state["poem"]
    joke = state["joke"]
    final_output = f"關於 {topic} 的七言絕句：\n{poem}\n笑話：\n{joke}"

    return {
        "final_output": final_output
    }

builder = StateGraph(state_schema=OverAllState, input_schema=InputState, output_schema=OutputState)
builder.add_node("node_poem", node_poem)
builder.add_node("node_joke", node_joke)
builder.add_node("node_output", node_output)
builder.add_edge(START, "node_poem")
builder.add_edge(START, "node_joke")
builder.add_edge("node_poem", "node_output")
builder.add_edge("node_joke", "node_output")
builder.add_edge("node_output", END)

checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "123"}}
graph = builder.compile(checkpointer=checkpointer)
res = graph.invoke({"topic": "貓咪"}, config=config)

from IPython.display import display
display(graph)

print('=' * 30, '-> 執行結果 <-', '=' * 30)
print("res: {}", res)

print('=' * 30, '-> 歷史檢查點列表 <-', '=' * 30)
history_checkpoints = list(graph.get_state_history(config=config))
print(history_checkpoints)
```

#### 6.4.1.2. 執行結果

1. 執行日誌

```json
2026-06-09 17:24:10.266 | INFO     | __main__:node_joke:42 - node_joke 已執行
2026-06-09 17:24:10.268 | INFO     | __main__:node_poem:33 - node_poem 已執行
2026-06-09 17:24:14.177 | INFO     | __main__:node_output:51 - node_output 已執行
```

由於 **`node_poem`** 和 **`node_joke`** 都從 **`START`** 出發，並且彼此沒有依賴關係，所以它們會被排程到同一個超步中執行。實際日誌順序可能不同，例如可能先列印 **`node_joke`**，也可能先列印 **`node_poem`**。

2. 拓撲結構

![image-20260609173103640](images/image-20260609173103640.png)

3. 最終結果和檢查點列表

```json
============================== -> 執行結果 <- ==============================
res: {} {'final_output': '關於 貓咪 的七言絕句：\n《戲貓》\n狸奴酣臥小窗南，醉眼惺忪戲玉簪。\n忽躍雕簷追粉蝶，卻銜明月入花龕。\n笑話：\n小貓問媽媽：“為什麼人總說‘貓有九條命’？”  \n媽媽答：“因為人類怕我們死一次就夠他們內疚一輩子。”  \n小貓追問：“那為什麼狗只有一條命？”  \n媽媽嘆氣：“因為狗犯錯靠裝可憐，而我們靠記仇。”'}
============================== -> 歷史檢查點列表 <- ==============================
[
    StateSnapshot(
        values={
            "topic": "貓咪",
            "poem": """
                        《戲貓》
                狸奴酣臥小窗南，醉眼惺忪戲玉簪。
                忽躍雕簷追粉蝶，卻銜明月入花龕。
                """,
            "joke": """
                小貓問媽媽：“為什麼人總說‘貓有九條命’？”  
                媽媽答：“因為人類怕我們死一次就夠他們內疚一輩子。”  
                小貓追問：“那為什麼狗只有一條命？”  
                媽媽嘆氣：“因為狗犯錯靠裝可憐，而我們靠記仇。”
                """,
            "final_output": """
                關於 貓咪 的七言絕句：
                《戲貓》
                狸奴酣臥小窗南，醉眼惺忪戲玉簪。
                忽躍雕簷追粉蝶，卻銜明月入花龕。
                笑話：
                小貓問媽媽：“為什麼人總說‘貓有九條命’？”  
                媽媽答：“因為人類怕我們死一次就夠他們內疚一輩子。”  
                小貓追問：“那為什麼狗只有一條命？”  
                媽媽嘆氣：“因為狗犯錯靠裝可憐，而我們靠記仇。”
                """
        },
        next=(),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-4cc7-61bd-8002-bcd7f63c3238"
            }
        },
        metadata={
            "source": "loop",
            "step": 2,
            "parents": {}
        },
        created_at="2026-06-09T09:36:08.368575+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-4cc3-6d96-8001-8314b5dbbfe3"
            }
        },
        tasks=(),
        interrupts=()
    ),

    StateSnapshot(
        values={
            "topic": "貓咪",
            "poem": """
                        《戲貓》
                狸奴酣臥小窗南，醉眼惺忪戲玉簪。
                忽躍雕簷追粉蝶，卻銜明月入花龕。
                """,
            "joke": """
                小貓問媽媽：“為什麼人總說‘貓有九條命’？”  
                媽媽答：“因為人類怕我們死一次就夠他們內疚一輩子。”  
                小貓追問：“那為什麼狗只有一條命？”  
                媽媽嘆氣：“因為狗犯錯靠裝可憐，而我們靠記仇。”
                """
        },
        next=("node_output",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-4cc3-6d96-8001-8314b5dbbfe3"
            }
        },
        metadata={
            "source": "loop",
            "step": 1,
            "parents": {}
        },
        created_at="2026-06-09T09:36:08.367236+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-393f-6082-8000-b9c0708bf03d"
            }
        },
        tasks=(
            PregelTask(
                id="91d81ad6-d2fb-ebd7-2dd1-8e08c2be5a07",
                name="node_output",
                path=("__pregel_pull", "node_output"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "final_output": """
                        關於 貓咪 的七言絕句：
                        《戲貓》
                        狸奴酣臥小窗南，醉眼惺忪戲玉簪。
                        忽躍雕簷追粉蝶，卻銜明月入花龕。
                        笑話：
                        小貓問媽媽：“為什麼人總說‘貓有九條命’？”  
                        媽媽答：“因為人類怕我們死一次就夠他們內疚一輩子。”  
                        小貓追問：“那為什麼狗只有一條命？”  
                        媽媽嘆氣：“因為狗犯錯靠裝可憐，而我們靠記仇。”
                        """
                }
            ),
        ),
        interrupts=()
    ),

    StateSnapshot(
        values={
            "topic": "貓咪"
        },
        next=("node_poem", "node_joke"),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-393f-6082-8000-b9c0708bf03d"
            }
        },
        metadata={
            "source": "loop",
            "step": 0,
            "parents": {}
        },
        created_at="2026-06-09T09:36:06.320542+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-393d-6b9a-bfff-180e30c1d3bc"
            }
        },
        tasks=(
            PregelTask(
                id="80d8974c-3450-6faa-8b06-dcf8787d74fc",
                name="node_poem",
                path=("__pregel_pull", "node_poem"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "poem": """
                            《戲貓》
                    狸奴酣臥小窗南，醉眼惺忪戲玉簪。
                    忽躍雕簷追粉蝶，卻銜明月入花龕。
                    """
                }
            ),
            PregelTask(
                id="2ca46996-dfc6-6de3-3662-cf1fe41bf987",
                name="node_joke",
                path=("__pregel_pull", "node_joke"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "joke": """
                    小貓問媽媽：“為什麼人總說‘貓有九條命’？”  
                    媽媽答：“因為人類怕我們死一次就夠他們內疚一輩子。”  
                    小貓追問：“那為什麼狗只有一條命？”  
                    媽媽嘆氣：“因為狗犯錯靠裝可憐，而我們靠記仇。”
                    """
                }
            ),
        ),
        interrupts=()
    ),

    StateSnapshot(
        values={},
        next=("__start__",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f163e6a-393d-6b9a-bfff-180e30c1d3bc"
            }
        },
        metadata={
            "source": "input",
            "step": -1,
            "parents": {}
        },
        created_at="2026-06-09T09:36:06.320009+00:00",
        parent_config=None,
        tasks=(
            PregelTask(
                id="3aa3bc58-3567-5832-d823-4373a9ab94e5",
                name="__start__",
                path=("__pregel_pull", "__start__"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "topic": "貓咪"
                }
            ),
        ),
        interrupts=()
    )
]
```

#### 6.4.1.3. 分析

##### 6.4.1.3.1. StateSnapshot

**`get_state_history()`** 返回的是一個歷史檢查點迭代器。將其轉換為列表後，可以看到一組 **`StateSnapshot`** 物件。

**`StateSnapshot`** 是檢查點的開發者檢視，欄位含義如下

- **`values`**：當前檢查點的狀態值

- **`next`**：從該檢查點繼續執行時，下一步將要執行的節點，即歸屬於下一個超步的節點

- **`config`**：當前檢查點配置。常見結構如下：
  
    ```json
    {
        "configurable": {
            "thread_id": "...",
            "checkpoint_ns": "...",
            "checkpoint_id": "..."
        }
    }
    ```
  
  其中
  
  - **`configurable`**：用於記錄檢查點的可配置資訊，可能包含使用者自定義欄位，它一定包含以下三個欄位：
  
    - **`thread_id`**：會話唯一標識
    - **`checkpoint_ns`**：檢查點名稱空間。根圖的名稱空間通常為空字串 **`""`**；子圖會使用非空名稱空間。
    - **`checkpoint_id`**：檢查點唯一標識
  
    這三個欄位可以唯一標識一條檢查點記錄，在大多數檢查點儲存器實現中，寫入檢查點後端時都會將它們作為檢查點的**唯一鍵**
  
- **`metadata`**：檢查點後設資料，本節只需要關注 **`step`** 欄位，後者是當前檢查點對應的超步編號

- **`created_at`**：檢查點建立時間

- **`parent_config`**：父檢查點、即上一個檢查點的配置

- **`tasks`**：當前檢查點關聯的待執行任務資訊，元素型別通常是 **`PregelTask`**。

  **`tasks`** 通常和 **`next`** 對應，表示從當前檢查點繼續執行時，下一步將要執行的任務。

  **需要注意的是**，**`tasks`** 中還可能包含這些任務已經成功（**`result`**）或失敗（**`error`**）的任務記錄，這是在下一個超步執行過程中記錄的中間結果。在失敗恢復場景中，可以避免重複執行已成功節點。

- **`interrupts`**：當前圖的中斷資訊，中斷機制詳見下文

##### 6.4.1.3.2. 檢查點主要資訊說明

本例中檢查點按照如下順序返回

```python
Step 2 → Step 1 → Step 0 → Step -1
```

即

```python
最新檢查點 → 最舊檢查點
```

其中：

1. **`step=-1`**

   這是輸入檢查點，**`metadata["source"] == "input"`**，這表示該檢查點是在執行時初始化時被記錄的，尚未進入圖計算迴圈。

   此時使用者輸入還沒有真正變成普通業務節點可消費的狀態，因此

   ```python
   values={}
   ```

   從這個檢查點繼續執行，下一步是內部啟動節點 **`__start__`**，因此：

   ```python
   next=("__start__",)
   ```

2. **`step=0`**

   這是圖計算迴圈的第一個檢查點，**`metadata["source"] == "loop"`**，這表示檢查點是在圖計算迴圈中被寫入的。

   此時，**`__start__`** 已經把使用者輸入寫入狀態，所以 **`values`** 中已經可以看到狀態資訊，如下：

   ```python
   values={
       "topic": "貓咪"
   }
   ```

   從這個檢查點繼續執行，**`node_poem`** 和 **`node_joke`** 將在下一個超步執行，因此：

   ```python
   next=("node_poem", "node_joke")
   ```

3. **`step=1`**

   這是圖計算迴圈的第二個檢查點，同樣 **`metadata["source"] == "loop"`**。

   同時，它對應第一個執行圖節點計算邏輯的超步。

   此時，**`node_poem`** 和 **`node_joke`** 的輸出已經到狀態中，因此：

   ```python
   values={
       "topic": "貓咪",
       "poem": "...",
       "joke": "..."
   }
   ```

   從這個檢查點開始，下游的彙總節點 **`node_output`** 滿足執行條件，因此：

   ```python
   next=("node_output",)
   ```

4. **`step=2`**

   這是圖計算迴圈的第三個檢查點，同樣 **`metadata["source"] == "loop"`**

   此時，**`node_output`** 已經執行完成，最終輸出也已經寫入狀態，因此：
   
   ```python
   values={
       "topic": "貓咪",
       "poem": "...",
       "joke": "...",
       "final_output": "..."
   }
   ```

   此時，圖已經執行結束，所以：
   
   ```python
   next=()
   ```

##### 6.4.1.3.3. `tasks`欄位說明

**`tasks`** 是一個元組，其中的每個元素都是一個 **`PregelTask`** 例項

**`tasks`** 表示：如果從當前檢查點繼續執行，下一步要執行哪些任務。比如在 **`step=0`** 的檢查點中：

```python
next=("node_poem", "node_joke")
tasks=(
    PregelTask(name="node_poem", ...),
    PregelTask(name="node_joke", ...),
)
```

這表示從該檢查點繼續執行時，下一步會執行 **`node_poem`** 和 **`node_joke`** 節點，底層執行的是它們的同名任務。

不過，檢視歷史檢查點時，**`PregelTask`** 例項的 **`result`** 欄位可能非空，如：

```python
PregelTask(
    name="node_poem",
    result={
        "poem": "..."
    }
)
```

這看起來像是“上一個檢查點中提前儲存了下一個超步的執行結果”。實際上：

* 完整的檢查點（主檢查點）是在超步末尾儲存的

* 但在一個超步內部，**`LangGraph`** 還會記錄節點級別的計算結果

* **`checkpoint["id"]`** 會在儲存主檢查點前由 **`create_checkpoint()`** 推進為新的 **`ID`**，然後用這個 **`ID`** 寫入主檢查點（假設當前超步為 **`S1`**）。下一輪（超步為 **`S2`**）計算迴圈中，任務執行完畢後的中間結果會用相同的 **`ID`** 寫入。

  因此，下一輪（超步為 **`S2`**）任務的計算結果繫結到了“當前超步（超步為 **`S1`**）的主檢查點”。

* 從檢查點後端檢索時，會按照 **`checkpoint_id`** 將主檢查點和中間結果組織起來

* 因此，檢索到的歷史檢查點列表中，主檢查點（超步為 **`S1`**）和下一個超步（超步為 **`S2`**）的中間結果會被放在同一個 **`StateSnapshot`** 中

* 如果同一個超步裡有多個並行任務，其中部分任務已經成功，另一個任務失敗，那麼成功任務的結果可以被儲存下來；

* 後續恢復時，**`LangGraph`** 可以複用這些已成功任務的結果，避免重複執行已經成功的節點。

在 **`6.5.3.` 失敗恢復** 一節，我們將看到某個超步中部分任務執行成功、部分任務失敗導致計算異常終止，恢復執行時已成功任務未被重新執行。

### 6.4.2. 檢視最新檢查點

如果只想檢視當前執行緒的最新檢查點，可以使用：

```python
latest_history_checkpoint = graph.get_state(config=config)
print(latest_history_checkpoint)
```

**完整示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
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
    final_output: str

class InputState(TypedDict):
    topic: str

class OutputState(TypedDict):
    final_output: str

def node_poem(state: InputState) -> OverAllState:
    logger.info(f"node_poem 已執行")
    topic = state["topic"]
    poem = model.invoke([HumanMessage(f"寫一首關於 {topic} 的七言絕句，不要賞析，只給詩句即可")]).content

    return {
        "poem": poem
    }

def node_joke(state: InputState) -> OverAllState:
    logger.info(f"node_joke 已執行")
    topic = state["topic"]
    joke = model.invoke([HumanMessage(f"寫一個關於 {topic} 的笑話，儘可能簡單，不超過一百字")]).content

    return {
        "joke": joke
    }

def node_output(state: OverAllState) -> OutputState:
    logger.info("node_output 已執行")
    topic = state["topic"]
    poem = state["poem"]
    joke = state["joke"]
    final_output = f"關於 {topic} 的七言絕句：\n{poem}\n笑話：\n{joke}"

    return {
        "final_output": final_output
    }

builder = StateGraph(state_schema=OverAllState, input_schema=InputState, output_schema=OutputState)
builder.add_node("node_poem", node_poem)
builder.add_node("node_joke", node_joke)
builder.add_node("node_output", node_output)
builder.add_edge(START, "node_poem")
builder.add_edge(START, "node_joke")
builder.add_edge("node_poem", "node_output")
builder.add_edge("node_joke", "node_output")
builder.add_edge("node_output", END)

checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "123"}}
graph = builder.compile(checkpointer=checkpointer)
res = graph.invoke({"topic": "貓咪"}, config=config)

from IPython.display import display
display(graph)

print('=' * 30, '-> 執行結果 <-', '=' * 30)
print("res: {}", res)

print('=' * 30, '-> 最新歷史檢查點 <-', '=' * 30)
latest_history_checkpoint = graph.get_state(config=config)
print(latest_history_checkpoint)
```

**執行結果如下**

1. 執行日誌

   ```json
   2026-06-10 11:23:59.610 | INFO     | __main__:node_poem:33 - node_poem 已執行
   2026-06-10 11:23:59.611 | INFO     | __main__:node_joke:42 - node_joke 已執行
   2026-06-10 11:24:01.424 | INFO     | __main__:node_output:51 - node_output 已執行
   ```

2. 拓撲結構

   ![image-20260610112506158](images/image-20260610112506158.png)

3. 執行結果及檢查點資訊

   ```json
   ============================== -> 執行結果 <- ==============================
   res: {} {'final_output': '關於 貓咪 的七言絕句：\n《戲題狸奴》\n晝眠錦褥夜巡簷，碧眼圓瞳映月纖。\n捕鼠本非真本領，得魚時復近妝奩。\n笑話：\n小貓咪第一次照鏡子，看到裡面的自己，嚇得炸毛：“你是誰？！” 它繞到鏡子後面找了一圈，沒找到，又回來對著鏡子哈氣。 最後它恍然大悟，對主人說：“我明白了，那是個隱藏的攝像頭！”'}
   ============================== -> 最新歷史檢查點 <- ==============================
   StateSnapshot(
       values={
           "topic": "貓咪",
           "poem": (
               "《戲題狸奴》\n"
               "晝眠錦褥夜巡簷，碧眼圓瞳映月纖。\n"
               "捕鼠本非真本領，得魚時復近妝奩。"
           ),
           "joke": (
               "小貓咪第一次照鏡子，看到裡面的自己，嚇得炸毛：“你是誰？！” "
               "它繞到鏡子後面找了一圈，沒找到，又回來對著鏡子哈氣。 "
               "最後它恍然大悟，對主人說：“我明白了，那是個隱藏的攝像頭！”"
           ),
           "final_output": (
               "關於 貓咪 的七言絕句：\n"
               "《戲題狸奴》\n"
               "晝眠錦褥夜巡簷，碧眼圓瞳映月纖。\n"
               "捕鼠本非真本領，得魚時復近妝奩。\n"
               "笑話：\n"
               "小貓咪第一次照鏡子，看到裡面的自己，嚇得炸毛：“你是誰？！” "
               "它繞到鏡子後面找了一圈，沒找到，又回來對著鏡子哈氣。 "
               "最後它恍然大悟，對主人說：“我明白了，那是個隱藏的攝像頭！”"
           ),
       },
       next=(),
       config={
           "configurable": {
               "thread_id": "123",
               "checkpoint_ns": "",
               "checkpoint_id": "1f1647bd-3512-631a-8002-4e48b5ecda6d",
           }
       },
       metadata={
           "source": "loop",
           "step": 2,
           "parents": {},
       },
       created_at="2026-06-10T03:24:01.426084+00:00",
       parent_config={
           "configurable": {
               "thread_id": "123",
               "checkpoint_ns": "",
               "checkpoint_id": "1f1647bd-350d-62c7-8001-34cd7fa012ed",
           }
       },
       tasks=(),
       interrupts=(),
   )
   ```

   **`graph.get_state(config=config)`** 只返回當前會話的最新檢查點。
   
   在本例中，圖已經執行完成，所以最新檢查點具有以下特徵：
   
   ```python
   next=()
   tasks=()
   ```
   
   這表示沒有後續節點需要繼續執行。
   

### 6.4.3. 根據ID檢視指定檢查點

如果希望檢視某個歷史檢查點，可以在 **`configurable`** 中額外傳入 **`checkpoint_id`**：

```python
target_config = {
    "configurable": {
        "thread_id": "123",
        "checkpoint_id": "某個歷史 checkpoint_id"
    }
}

snapshot = graph.get_state(config=target_config)
print(snapshot)
```

這樣返回的就不是最新檢查點，而是指定 **`checkpoint_id`** 對應的歷史檢查點。

#### 6.4.3.1. 獲取歷史檢查點列表

**示例如下**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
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
    final_output: str

class InputState(TypedDict):
    topic: str

class OutputState(TypedDict):
    final_output: str

def node_poem(state: InputState) -> OverAllState:
    logger.info(f"node_poem 已執行")
    topic = state["topic"]
    poem = model.invoke([HumanMessage(f"寫一首關於 {topic} 的七言絕句，不要賞析，只給詩句即可")]).content

    return {
        "poem": poem
    }

def node_joke(state: InputState) -> OverAllState:
    logger.info(f"node_joke 已執行")
    topic = state["topic"]
    joke = model.invoke([HumanMessage(f"寫一個關於 {topic} 的笑話，儘可能簡單，不超過一百字")]).content

    return {
        "joke": joke
    }

def node_output(state: OverAllState) -> OutputState:
    logger.info("node_output 已執行")
    topic = state["topic"]
    poem = state["poem"]
    joke = state["joke"]
    final_output = f"關於 {topic} 的七言絕句：\n{poem}\n笑話：\n{joke}"

    return {
        "final_output": final_output
    }

builder = StateGraph(state_schema=OverAllState, input_schema=InputState, output_schema=OutputState)
builder.add_node("node_poem", node_poem)
builder.add_node("node_joke", node_joke)
builder.add_node("node_output", node_output)
builder.add_edge(START, "node_poem")
builder.add_edge(START, "node_joke")
builder.add_edge("node_poem", "node_output")
builder.add_edge("node_joke", "node_output")
builder.add_edge("node_output", END)

checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "123"}}
graph = builder.compile(checkpointer=checkpointer)
res = graph.invoke({"topic": "貓咪"}, config=config)

from IPython.display import display
display(graph)

print('=' * 30, '-> 執行結果 <-', '=' * 30)
print("res: {}", res)

print('=' * 30, '-> 歷史檢查點列表 <-', '=' * 30)
history_checkpoints = list(graph.get_state_history(config=config))
print(history_checkpoints)
```

**執行結果如下**

```json
2026-06-11 18:28:29.126 | INFO     | __main__:node_poem:33 - node_poem 已執行
2026-06-11 18:28:29.128 | INFO     | __main__:node_joke:42 - node_joke 已執行
2026-06-11 18:28:31.021 | INFO     | __main__:node_output:51 - node_output 已執行
```

![image-20260611183125275](images/image-20260611183125275.png)

```json
============================== -> 執行結果 <- ==============================
res: {} {'final_output': '關於 貓咪 的七言絕句：\n《戲貓》\n狸奴日午臥青氈，蝶影翩然忽躍前。\n捕得飛花輕似夢，獨搖銀尾弄春煙。\n笑話：\n貓咪走進咖啡店，點了一杯牛奶。  \n店員問：“要不要加糖？”  \n貓咪搖頭：“不用，我最近在減肥。”  \n店員看了看它圓滾滾的肚子：“真的嗎？”  \n貓咪嘆了口氣：“唉，都是貓糧的錯。”'}
============================== -> 歷史檢查點列表 <- ==============================
[
    StateSnapshot(
        values={
            "topic": "貓咪",
            "poem": (
                "《戲貓》\n"
                "狸奴日午臥青氈，蝶影翩然忽躍前。\n"
                "捕得飛花輕似夢，獨搖銀尾弄春煙。"
            ),
            "joke": (
                "貓咪走進咖啡店，點了一杯牛奶。  \n"
                "店員問：“要不要加糖？”  \n"
                "貓咪搖頭：“不用，我最近在減肥。”  \n"
                "店員看了看它圓滾滾的肚子：“真的嗎？”  \n"
                "貓咪嘆了口氣：“唉，都是貓糧的錯。”"
            ),
            "final_output": (
                "關於 貓咪 的七言絕句：\n"
                "《戲貓》\n"
                "狸奴日午臥青氈，蝶影翩然忽躍前。\n"
                "捕得飛花輕似夢，獨搖銀尾弄春煙。\n"
                "笑話：\n"
                "貓咪走進咖啡店，點了一杯牛奶。  \n"
                "店員問：“要不要加糖？”  \n"
                "貓咪搖頭：“不用，我最近在減肥。”  \n"
                "店員看了看它圓滾滾的肚子：“真的嗎？”  \n"
                "貓咪嘆了口氣：“唉，都是貓糧的錯。”"
            ),
        },
        next=(),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-acae-618c-8002-5a8b9e940205",
            }
        },
        metadata={
            "source": "loop",
            "step": 2,
            "parents": {},
        },
        created_at="2026-06-11T10:28:31.022523+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-acab-66b3-8001-d74912e4cb07",
            }
        },
        tasks=(),
        interrupts=(),
    ),

    StateSnapshot(
        values={
            "topic": "貓咪",
            "poem": (
                "《戲貓》\n"
                "狸奴日午臥青氈，蝶影翩然忽躍前。\n"
                "捕得飛花輕似夢，獨搖銀尾弄春煙。"
            ),
            "joke": (
                "貓咪走進咖啡店，點了一杯牛奶。  \n"
                "店員問：“要不要加糖？”  \n"
                "貓咪搖頭：“不用，我最近在減肥。”  \n"
                "店員看了看它圓滾滾的肚子：“真的嗎？”  \n"
                "貓咪嘆了口氣：“唉，都是貓糧的錯。”"
            ),
        },
        next=("node_output",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-acab-66b3-8001-d74912e4cb07",
            }
        },
        metadata={
            "source": "loop",
            "step": 1,
            "parents": {},
        },
        created_at="2026-06-11T10:28:31.021422+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-9a92-67bc-8000-dd5ab888e9d5",
            }
        },
        tasks=(
            PregelTask(
                id="66dedbf9-3fbb-c539-5f4e-0e3f604a9c56",
                name="node_output",
                path=("__pregel_pull", "node_output"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "final_output": (
                        "關於 貓咪 的七言絕句：\n"
                        "《戲貓》\n"
                        "狸奴日午臥青氈，蝶影翩然忽躍前。\n"
                        "捕得飛花輕似夢，獨搖銀尾弄春煙。\n"
                        "笑話：\n"
                        "貓咪走進咖啡店，點了一杯牛奶。  \n"
                        "店員問：“要不要加糖？”  \n"
                        "貓咪搖頭：“不用，我最近在減肥。”  \n"
                        "店員看了看它圓滾滾的肚子：“真的嗎？”  \n"
                        "貓咪嘆了口氣：“唉，都是貓糧的錯。”"
                    )
                },
            ),
        ),
        interrupts=(),
    ),

    StateSnapshot(
        values={
            "topic": "貓咪",
        },
        next=("node_poem", "node_joke"),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-9a92-67bc-8000-dd5ab888e9d5",
            }
        },
        metadata={
            "source": "loop",
            "step": 0,
            "parents": {},
        },
        created_at="2026-06-11T10:28:29.123773+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-9a90-6db5-bfff-d0eb857db9d8",
            }
        },
        tasks=(
            PregelTask(
                id="8b59cf5a-16b4-c734-41c8-56ac9b7614c9",
                name="node_poem",
                path=("__pregel_pull", "node_poem"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "poem": (
                        "《戲貓》\n"
                        "狸奴日午臥青氈，蝶影翩然忽躍前。\n"
                        "捕得飛花輕似夢，獨搖銀尾弄春煙。"
                    )
                },
            ),
            PregelTask(
                id="388c08f3-e341-3c76-cfc4-a9825ec97353",
                name="node_joke",
                path=("__pregel_pull", "node_joke"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "joke": (
                        "貓咪走進咖啡店，點了一杯牛奶。  \n"
                        "店員問：“要不要加糖？”  \n"
                        "貓咪搖頭：“不用，我最近在減肥。”  \n"
                        "店員看了看它圓滾滾的肚子：“真的嗎？”  \n"
                        "貓咪嘆了口氣：“唉，都是貓糧的錯。”"
                    )
                },
            ),
        ),
        interrupts=(),
    ),

    StateSnapshot(
        values={},
        next=("__start__",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f165804-9a90-6db5-bfff-d0eb857db9d8",
            }
        },
        metadata={
            "source": "input",
            "step": -1,
            "parents": {},
        },
        created_at="2026-06-11T10:28:29.123104+00:00",
        parent_config=None,
        tasks=(
            PregelTask(
                id="63a24d9c-ea6d-0420-4b5a-b978c6eaeb90",
                name="__start__",
                path=("__pregel_pull", "__start__"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "topic": "貓咪",
                },
            ),
        ),
        interrupts=(),
    ),
]
```

#### 6.4.3.2. 根據ID檢視特定檢查點

獲取歷史檢查點列表後，可以從某個歷史快照中取出它的 **`checkpoint_id`**，然後呼叫 **`graph.get_state()`** 檢視該檢查點。

**示例如下**

```python
print('=' * 30, '-> 根據ID檢視特定檢查點 <-', '=' * 30)
checkpointe_id = history_checkpoints[3].config["configurable"]["checkpoint_id"]
print(f"checkpointe_id: {checkpointe_id}")

target_config = {
    "configurable": {
        "thread_id": config["configurable"]["thread_id"],
        "checkpoint_id": checkpointe_id
    }
}

specific_history_checkpoint = graph.get_state(config=target_config)
print(specific_history_checkpoint)
```

**執行結果如下**

```json
============================== -> 根據ID檢視特定檢查點 <- ==============================
checkpointe_id: 1f165804-9a90-6db5-bfff-d0eb857db9d8
StateSnapshot(
    values={},
    next=("__start__",),
    config={
        "configurable": {
            "thread_id": "123",
            "checkpoint_id": "1f165804-9a90-6db5-bfff-d0eb857db9d8",
        }
    },
    metadata={
        "source": "input",
        "step": -1,
        "parents": {},
    },
    created_at="2026-06-11T10:28:29.123104+00:00",
    parent_config=None,
    tasks=(
        PregelTask(
            id="63a24d9c-ea6d-0420-4b5a-b978c6eaeb90",
            name="__start__",
            path=("__pregel_pull", "__start__"),
            error=None,
            interrupts=(),
            state=None,
            result={
                "topic": "貓咪",
            },
        ),
    ),
    interrupts=(),
)
```

當前場景下，我們已經獲取了完整檢查點列表，然後從中取了某個檢查點的 **`checkpoint_id`**，然後呼叫 **`get_state()`** 查到了它對應的快照。

這看起來有些“繞”，因為我們本來就已經拿到了完整的歷史快照。但在實際場景中，這個方法仍然很有意義。

例如，在後續的 **檢查點回溯-分叉** 場景中，我們經常會基於歷史檢查點建立新的檢查點，拿到該檢查點的、帶有 **`checkpoint_id`** 的配置資訊 **`config`**。此時就可以將 **`config`** 傳遞給 **`graph.get_state()`**，從而便捷而精確地檢視該檢查點的快照。

## 6.5. 使用場景

### 6.5.1. 多輪對話

最基礎的使用場景是多輪對話。前文示例已經實現了一個簡單的多輪對話流程，這裡不再展開。

### 6.5.2. 中斷恢復

中斷恢復需要結合 **`LangGraph`** 的中斷機制理解，見下文。

### 6.5.3. 失敗後恢復執行

#### 6.5.3.1. 用法說明

任務失敗的原因可能是偶發的外部因素，如網路波動、秘鑰過期、第三方服務異常；也可能是程式自身的BUG。

如果是前者，故障發生後，修復外部問題，直接重試即可；如果是後者，需要更改程式碼修復BUG後，再基於歷史檢查點恢復執行。

要在失敗後基於歷史檢查點恢復執行，需要滿足以下條件：

1. 啟用檢查點儲存器
   - 如果是 **`InMemorySaver`**，不要重建檢查點儲存器物件，否則歷史檢查點丟失，無法恢復
   - 如果希望跨程序、服務重啟後仍可恢復，應使用基於 **`SQLite、Postgres`** 等持久化檢查點後端的儲存器
2. 再次執行時用 **`None`** 作為計算圖的狀態輸入
3. 傳遞的配置資訊應包含 **`thread_id`** 而不能包含 **`checkpoint_id`**

此時，**`LangGraph`** 會根據 **`thread_id`** 從 **`checkpointer`** 讀取該會話的最新檢查點，並從該檢查點繼續推進。

如果某個超步中有多個並行任務，其中一部分任務成功，另一部分任務失敗，那麼已經成功完成的任務結果會作為 **`pending_writes`** 被儲存。恢復執行時，已經成功完成的任務不會重複執行。

#### 6.5.3.2. 示例

##### 6.5.3.2.1. 模擬失敗

本例使用如下結構：

```text
START
  -> node_change_topic
      -> node_poem
      -> node_joke
  -> node_output
  -> END
```

執行時，**`node_change_topic`** 會把輸入主題 **`"貓咪"`** 改寫為 **`"貓咪: 布偶貓"`**，然後並行執行 **`node_poem`** 和 **`node_joke`**，最後由 **`node_output`** 彙總輸出。

**示例如下**

```python
from typing import TypedDict

from dotenv import  load_dotenv
from langchain_core.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph,START,END
from loguru import logger
load_dotenv(override=True)

model = ChatDeepSeek(
    model = "deepseek-v4-flash",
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
    joke:str
    final_output:str

#1.1 輸入狀態
class InputState(TypedDict):
    topic:str

#1.2 輸出狀態
class OutputState(TypedDict):
    final_output:str

topics = ["布偶貓","狸花貓","金漸層"]
topic_index = 0
#2. 定義節點
def node_change_topic(state:InputState)->OverAllState:
    global topic_index
    logger.info("topic_index:{}",topic_index)
    sub_topic = topics[topic_index]
    topic_index += 1
    topic_index %= len(topics)

    return {
        "topic":f"{state["topic"]}:{sub_topic}"
    }
#2.1 同一個超步的位置 成功執行的節點
def node_poem(state:OverAllState) -> OverAllState:
    logger.info("node_poem正在執行")
    topic = state["topic"]
    poem = model.invoke([HumanMessage(f"寫一首關於{topic}主題的七言絕句")]).content
    return {
        "poem":poem
    }
import  time
#2.2 同一個超步的位置 執行失敗的節點
def node_joke(state:OverAllState) -> OverAllState:
    logger.info("node_joke正在執行")
    topic = state["topic"]
    time.sleep(5)
    raise Exception("人為拋異常")
    joke = model.invoke([HumanMessage(f"寫一首關於{topic}主題的笑話")]).content
    return {
        "joke":joke
    }

def node_output(state:OverAllState) -> OutputState:
    logger.info("node_output正在執行")
    topic = state["topic"]
    poem = state["poem"]
    joke = state["joke"]
    final_output = f"關於{topic}的七言絕句:{poem}\n 笑話:{joke}\n"
    return {
        "final_output":final_output
    }

#3. 構建圖
builder = StateGraph(state_schema=OverAllState,input_schema=InputState,output_schema=OutputState)

#3.1 新增節點
builder.add_node("node_change_topic",node_change_topic)
builder.add_node("node_poem",node_poem)
builder.add_node("node_joke",node_joke)
builder.add_node("node_output",node_output)

#3.2 新增邊
builder.add_edge(START,"node_change_topic")
builder.add_edge("node_change_topic","node_poem")
builder.add_edge("node_change_topic","node_joke")
builder.add_edge("node_poem","node_output")
builder.add_edge("node_joke","node_output")
builder.add_edge("node_output",END)

#4. 新增檢查點後端
DB_URL = "postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable"
from langgraph.checkpoint.postgres import PostgresSaver
with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    #5. 第一次使用PostgresSaver作為檢查點 需要呼叫方法 setup()
    #checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)

    from IPython.display import display
    display(graph)

    config = {
        "configurable":{
            "thread_id":"chapter03-05"
        }
    }

    res = graph.invoke({"topic":"貓"},config=config)
    print(res)

```

**執行結果如下**

![image-20260610161811425](images/image-20260610161811425.png)

```json
2026-06-10 16:17:43.544 | INFO     | __main__:node_change_topic:45 - topic_idx: 0
2026-06-10 16:17:43.545 | INFO     | __main__:node_joke:65 - node_joke 已執行
2026-06-10 16:17:43.548 | INFO     | __main__:node_poem:54 - node_poem 已執行
>Traceback...
Exception: 人為中斷
During task with name 'node_joke' and id 'edb59019-4808-ed51-68eb-d5fba8696b13'
```

本例在 **`node_joke`** 中丟擲異常，從而模擬計算圖執行失敗的場景。

為了觀察恢復執行時哪些節點會被重新執行，示例中額外定義了全域變數 **`topics`** 和 **`topic_idx`**。**`node_change_topic`** 每執行一次，都會從 **`topics`** 中取出一個新的子主題，作為狀態欄位 **`topic`** 的值。

如果恢復執行時 **`node_change_topic`** 沒有再次執行，則最終結果仍然會使用第一次生成的主題，即 **`貓咪: 布偶貓`**。如果該節點被重新執行，則主題可能會變成 **`貓咪: 狸花貓`** 或 **`貓咪: 金漸層`**。

##### 6.5.3.2.2. 檢視歷史檢查點列表

**示例如下**

```python
list(graph.get_state_history(config=config))
```

**執行結果如下**

```json
[
    StateSnapshot(
        values={
            "topic": "貓咪: 布偶貓"
        },
        next=(
            "node_poem",
            "node_joke"
        ),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f164a86-e60d-6881-8001-c717582e8893"
            }
        },
        metadata={
            "source": "loop",
            "step": 1,
            "parents": {}
        },
        created_at="2026-06-10T08:43:19.431987+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f164a86-e608-6596-8000-ed45af11cea7"
            }
        },
        tasks=(
            PregelTask(
                id="66287e00-4228-a985-fc09-6791a14e26ce",
                name="node_poem",
                path=(
                    "__pregel_pull",
                    "node_poem"
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "poem": "《戲題布偶貓》\n雪翼雲裘自絕塵，琉璃碧眼若含春。\n行來蓮步生蘭氣，臥處梨花是此身。"
                }
            ),
            PregelTask(
                id="b2632b70-562b-7d5c-0dae-0f83bd6c2912",
                name="node_joke",
                path=(
                    "__pregel_pull",
                    "node_joke"
                ),
                error="Exception('人為中斷')",
                interrupts=(),
                state=None,
                result=None
            )
        ),
        interrupts=()
    ),

    StateSnapshot(
        values={
            "topic": "貓咪"
        },
        next=(
            "node_change_topic",
        ),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f164a86-e608-6596-8000-ed45af11cea7"
            }
        },
        metadata={
            "source": "loop",
            "step": 0,
            "parents": {}
        },
        created_at="2026-06-10T08:43:19.429860+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f164a86-e606-6a42-bfff-9f09d8a3aa96"
            }
        },
        tasks=(
            PregelTask(
                id="273fe47f-b4cc-93d0-0ab7-57a0db4bad56",
                name="node_change_topic",
                path=(
                    "__pregel_pull",
                    "node_change_topic"
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "topic": "貓咪: 布偶貓"
                }
            ),
        ),
        interrupts=()
    ),

    StateSnapshot(
        values={},
        next=(
            "__start__",
        ),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f164a86-e606-6a42-bfff-9f09d8a3aa96"
            }
        },
        metadata={
            "source": "input",
            "step": -1,
            "parents": {}
        },
        created_at="2026-06-10T08:43:19.429167+00:00",
        parent_config=None,
        tasks=(
            PregelTask(
                id="ec8e6e32-6969-6798-9c5f-aade41e9211a",
                name="__start__",
                path=(
                    "__pregel_pull",
                    "__start__"
                ),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "topic": "貓咪"
                }
            ),
        ),
        interrupts=()
    )
]
```

可以看到，失敗後的檢查點中（**`step=1`**）記錄了當前超步相關任務的執行情況：

* **`node_poem`** 執行成功，結果記錄在 **`result`** 欄位中。
* **`node_joke`** 執行失敗，**`result`** 為空，異常資訊記錄在 **`error`** 欄位中。

本例中，**`node_poem`** 和 **`node_joke`** 屬於同一個超步。雖然 **`node_joke`** 失敗了，但 **`node_poem`** 已成功，其計算結果會被持久化機制儲存下來。因此，後續恢復執行時，**`node_poem`** 不會重複執行。

##### 6.5.3.2.3. 修復BUG之後恢復執行

修復 **`node_joke`** 中的人為異常後，重新編譯計算圖，並基於最新檢查點恢復執行。

**示例如下**

```python
def node_joke(state: InputState) -> OverAllState:
    logger.info(f"node_joke 已執行")
    topic = state["topic"]

    joke = model.invoke([HumanMessage(f"寫一個關於 {topic} 的笑話")]).content

    return {
        "joke": joke
    }


builder = StateGraph(state_schema=OverAllState, input_schema=InputState, output_schema=OutputState)
builder.add_node("node_change_topic", node_change_topic)
builder.add_node("node_poem", node_poem)
builder.add_node("node_joke", node_joke)
builder.add_node("node_output", node_output)
builder.add_edge(START, "node_change_topic")
builder.add_edge("node_change_topic", "node_poem")
builder.add_edge("node_change_topic", "node_joke")
builder.add_edge("node_poem", "node_output")
builder.add_edge("node_joke", "node_output")
builder.add_edge("node_output", END)

new_graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(new_graph)

res = new_graph.invoke(None, config=config)
print(res)
```

這裡需要注意兩點：

1. 重新編譯計算圖時，仍然使用原來的 **`checkpointer`** 物件。
2. 恢復執行時，輸入引數傳入 **`None`**，並且配置中只傳入 **`thread_id`**。

**執行結果如下**

![image-20260610163718414](images/image-20260610163718414.png)

```json
2026-06-10 16:37:12.985 | INFO     | __main__:node_joke:2 - node_joke 已執行
2026-06-10 16:37:18.878 | INFO     | __main__:node_output:76 - node_output 已執行
{
    'final_output': '關於 貓咪: 布偶貓 的七言絕句：\n《戲題布偶貓》\n雪翼雲裘自絕塵，琉璃碧眼若含春。\n行來蓮步生蘭氣，臥處梨花是此身。\n笑話：\n一隻布偶貓走進咖啡館，優雅地跳上吧檯，對老闆說：“給我來一杯最貴的貓屎咖啡。”  \n老闆愣住：“可……您本身就是貓啊？”  \n布偶貓舔了舔爪子，翻了個白眼：“所以呢？我自己產的屎，你們人類不是喝得挺香嗎？今天我倒要嚐嚐，你們拿我的‘周邊產品’能泡出什麼花樣來。”'
}
```

執行結果中可以觀察到：

* **`node_joke`** 被重新執行。
* **`node_output`** 被執行。
* **`node_poem`** 沒有被重新執行。

最終輸出中的七言絕句和歷史檢查點中 **`node_poem.result`** 記錄的內容一致，說明 **`node_poem`** 的執行結果被成功複用了。

### 6.5.4. Time Travel

**`Time Travel`** 直譯為 **時間旅行**，在當前場景下太過生硬，從技術實現和使用場景來看，譯為 **檢查點回溯** 更為合理。

所謂**檢查點回溯**，是指基於某個歷史檢查點，重新執行後續流程，或者在該檢查點基礎上修改狀態並建立新的執行分支。

**檢查點回溯**有兩種形式，根據是否更改歷史狀態區分：

- **`Replay`**：檢查點重放，回到某個歷史檢查點，沿著原先的執行路徑重新執行後續節點。
- **`Fork`**：檢查點分叉，回到某個歷史檢查點，修改狀態，從該位置建立一條新的執行分支。

二者的共同點是：

> 檢查點之前的節點不會重新執行，檢查點之後的節點會重新執行。

二者的區別是：

> **`Replay`** 不修改歷史狀態；**`Fork`** 會基於歷史檢查點應用新的狀態更新，並建立新的檢查點分支。

#### 6.5.4.1. Replay

**`Replay`** 模式和失敗恢復很接近，但二者的觸發方式和語義不同。

- 失敗恢復通常基於最新檢查點繼續執行，配置中只包含 **`thread_id`**，不包含 **`checkpoint_id`**。

- **`Replay`** 則是顯式傳入某個歷史檢查點的配置，配置中包含 **`checkpoint_id`**。**`LangGraph`** 會據此從該歷史檢查點開始重放後續步驟。

需要注意：

> **`Replay`** 不是簡單讀取歷史快取，而是重新執行該檢查點之後的節點。

因此，檢查點之後的 **`LLM 呼叫、API 請求、工具呼叫、中斷`** 等都會重新觸發，最終結果可能和原始結果不同。

##### 6.5.4.1.1. 正常執行的任務

本例仍然使用如下結構：

```json
START
  -> node_change_topic
      -> node_poem
      -> node_joke
  -> node_output
  -> END
```

**示例如下**

```python
from typing import TypedDict

from dotenv import  load_dotenv
from langchain_core.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph,START,END
from loguru import logger
load_dotenv(override=True)

model = ChatDeepSeek(
    model = "deepseek-v4-flash",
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
    joke:str
    final_output:str

#1.1 輸入狀態
class InputState(TypedDict):
    topic:str

#1.2 輸出狀態
class OutputState(TypedDict):
    final_output:str

topics = ["布偶貓","狸花貓","金漸層"]
topic_index = 0
#2. 定義節點
def node_change_topic(state:InputState)->OverAllState:
    global topic_index
    logger.info("topic_index:{}",topic_index)
    sub_topic = topics[topic_index]
    topic_index += 1
    topic_index %= len(topics)

    return {
        "topic":f"{state["topic"]}:{sub_topic}"
    }
#2.1 同一個超步的位置 成功執行的節點
def node_poem(state:OverAllState) -> OverAllState:
    logger.info("node_poem正在執行")
    topic = state["topic"]
    poem = model.invoke([HumanMessage(f"寫一首關於{topic}主題的七言絕句")]).content
    return {
        "poem":poem
    }
import  time
#2.2 同一個超步的位置 執行失敗的節點
def node_joke(state:OverAllState) -> OverAllState:
    logger.info("node_joke正在執行")
    topic = state["topic"]
    # time.sleep(5)
    # raise Exception("人為拋異常")
    joke = model.invoke([HumanMessage(f"寫一首關於{topic}主題的笑話")]).content
    return {
        "joke":joke
    }

def node_output(state:OverAllState) -> OutputState:
    logger.info("node_output正在執行")
    topic = state["topic"]
    poem = state["poem"]
    joke = state["joke"]
    final_output = f"關於{topic}的七言絕句:{poem}\n 笑話:{joke}\n"
    return {
        "final_output":final_output
    }

#3. 構建圖
builder = StateGraph(state_schema=OverAllState,input_schema=InputState,output_schema=OutputState)

#3.1 新增節點
builder.add_node("node_change_topic",node_change_topic)
builder.add_node("node_poem",node_poem)
builder.add_node("node_joke",node_joke)
builder.add_node("node_output",node_output)

#3.2 新增邊
builder.add_edge(START,"node_change_topic")
builder.add_edge("node_change_topic","node_poem")
builder.add_edge("node_change_topic","node_joke")
builder.add_edge("node_poem","node_output")
builder.add_edge("node_joke","node_output")
builder.add_edge("node_output",END)

#4. 新增檢查點後端
DB_URL = "postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable"
from langgraph.checkpoint.postgres import PostgresSaver
with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    #5. 第一次使用PostgresSaver作為檢查點 需要呼叫方法 setup()
    #checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)

    from IPython.display import display
    display(graph)

    config = {
        "configurable":{
            "thread_id":"chapter03-08"
        }
    }

    res = graph.invoke({"topic":"貓咪"},config=config)
    print(res)

```

**執行結果如下**

![image-20260610171127937](images/image-20260610171127937.png)

```json
2026-06-12 14:32:42.019 | INFO     | __main__:node_change_topic:45 - topic_idx: 0
2026-06-12 14:32:42.022 | INFO     | __main__:node_joke:63 - node_joke 已執行
2026-06-12 14:32:42.026 | INFO     | __main__:node_poem:54 - node_poem 已執行
2026-06-12 14:32:43.585 | INFO     | __main__:node_output:72 - node_output 已執行
2026-06-12 14:32:43.588 | INFO     | __main__:<module>:102 - res: 
{
    'final_output': '關於 貓咪: 布偶貓 的七言絕句：\n《布偶貓》\n雪團雲絮落仙蹤，碧眼盈盈醉九重。\n靜若瓊瑤閒臥月，清姿一步一玲瓏。\n笑話：\n一隻布偶貓照鏡子，驚呼：“我這麼美，怎麼還沒當上國王？” 主人笑道：“因為你沒有‘喵’民擁護。” 布偶貓委屈：“我有啊，鏟屎官你不是天天跪著擁護我嗎？”'
}
```

##### 6.5.4.1.2. 檢視歷史檢查點列表

**示例如下**

```python
history_checkpoints = list(graph.get_state_history(config=config))
print(history_checkpoints)
```

**執行結果如下**

```json
[
    StateSnapshot(
        values={
            'topic': '貓咪: 布偶貓',
            'poem': '《布偶貓》\n雪團雲絮落仙蹤，碧眼盈盈醉九重。\n靜若瓊瑤閒臥月，清姿一步一玲瓏。',
            'joke': '一隻布偶貓照鏡子，驚呼：“我這麼美，怎麼還沒當上國王？” 主人笑道：“因為你沒有‘喵’民擁護。” 布偶貓委屈：“我有啊，鏟屎官你不是天天跪著擁護我嗎？”',
            'final_output': '關於 貓咪: 布偶貓 的七言絕句：\n《布偶貓》\n雪團雲絮落仙蹤，碧眼盈盈醉九重。\n靜若瓊瑤閒臥月，清姿一步一玲瓏。\n笑話：\n一隻布偶貓照鏡子，驚呼：“我這麼美，怎麼還沒當上國王？” 主人笑道：“因為你沒有‘喵’民擁護。” 布偶貓委屈：“我有啊，鏟屎官你不是天天跪著擁護我嗎？”'
        },
        next=(),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-4ad3-67ef-8003-01d021de9403'
            }
        },
        metadata={
            'source': 'loop',
            'step': 3,
            'parents': {}
        },
        created_at='2026-06-12T06:32:43.586547+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-4acf-62cf-8002-aed204b5115d'
            }
        },
        tasks=(),
        interrupts=()
    ),
    StateSnapshot(
        values={
            'topic': '貓咪: 布偶貓',
            'poem': '《布偶貓》\n雪團雲絮落仙蹤，碧眼盈盈醉九重。\n靜若瓊瑤閒臥月，清姿一步一玲瓏。',
            'joke': '一隻布偶貓照鏡子，驚呼：“我這麼美，怎麼還沒當上國王？” 主人笑道：“因為你沒有‘喵’民擁護。” 布偶貓委屈：“我有啊，鏟屎官你不是天天跪著擁護我嗎？”'
        },
        next=('node_output',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-4acf-62cf-8002-aed204b5115d'
            }
        },
        metadata={
            'source': 'loop',
            'step': 2,
            'parents': {}
        },
        created_at='2026-06-12T06:32:43.584774+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-3be4-6523-8001-dd86f05c34b8'
            }
        },
        tasks=(
            PregelTask(
                id='b9042203-0ddf-f638-aeeb-e0501601381a',
                name='node_output',
                path=('__pregel_pull', 'node_output'),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'final_output': '關於 貓咪: 布偶貓 的七言絕句：\n《布偶貓》\n雪團雲絮落仙蹤，碧眼盈盈醉九重。\n靜若瓊瑤閒臥月，清姿一步一玲瓏。\n笑話：\n一隻布偶貓照鏡子，驚呼：“我這麼美，怎麼還沒當上國王？” 主人笑道：“因為你沒有‘喵’民擁護。” 布偶貓委屈：“我有啊，鏟屎官你不是天天跪著擁護我嗎？”'
                }
            ),
        ),
        interrupts=()
    ),
    StateSnapshot(
        values={
            'topic': '貓咪: 布偶貓'
        },
        next=('node_poem', 'node_joke'),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-3be4-6523-8001-dd86f05c34b8'
            }
        },
        metadata={
            'source': 'loop',
            'step': 1,
            'parents': {}
        },
        created_at='2026-06-12T06:32:42.020569+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-3bde-6373-8000-9750b4be0665'
            }
        },
        tasks=(
            PregelTask(
                id='eab6bf51-4986-a60f-753c-e493b78c56b8',
                name='node_poem',
                path=('__pregel_pull', 'node_poem'),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'poem': '《布偶貓》\n雪團雲絮落仙蹤，碧眼盈盈醉九重。\n靜若瓊瑤閒臥月，清姿一步一玲瓏。'
                }
            ),
            PregelTask(
                id='a228a7bf-4c3b-2ad3-039f-12ac0107c87b',
                name='node_joke',
                path=('__pregel_pull', 'node_joke'),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'joke': '一隻布偶貓照鏡子，驚呼：“我這麼美，怎麼還沒當上國王？” 主人笑道：“因為你沒有‘喵’民擁護。” 布偶貓委屈：“我有啊，鏟屎官你不是天天跪著擁護我嗎？”'
                }
            )
        ),
        interrupts=()
    ),
    StateSnapshot(
        values={
            'topic': '貓咪'
        },
        next=('node_change_topic',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-3bde-6373-8000-9750b4be0665'
            }
        },
        metadata={
            'source': 'loop',
            'step': 0,
            'parents': {}
        },
        created_at='2026-06-12T06:32:42.018069+00:00',
        parent_config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-3bdc-60a4-bfff-d4fdcf6e6a9e'
            }
        },
        tasks=(
            PregelTask(
                id='e0034c08-dd19-0ae9-7059-f8414745d212',
                name='node_change_topic',
                path=('__pregel_pull', 'node_change_topic'),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'topic': '貓咪: 布偶貓'
                }
            ),
        ),
        interrupts=()
    ),
    StateSnapshot(
        values={},
        next=('__start__',),
        config={
            'configurable': {
                'thread_id': '123',
                'checkpoint_ns': '',
                'checkpoint_id': '1f166288-3bdc-60a4-bfff-d4fdcf6e6a9e'
            }
        },
        metadata={
            'source': 'input',
            'step': -1,
            'parents': {}
        },
        created_at='2026-06-12T06:32:42.017182+00:00',
        parent_config=None,
        tasks=(
            PregelTask(
                id='1a1ac312-152a-dcc3-2aa7-c2588f651448',
                name='__start__',
                path=('__pregel_pull', '__start__'),
                error=None,
                interrupts=(),
                state=None,
                result={
                    'topic': '貓咪'
                }
            ),
        ),
        interrupts=()
    )
]
```

##### 6.5.4.1.3. 重放

**`get_state_history()`** 返回的是歷史檢查點列表，並且預設按照時間倒序排列。

**`history_checkpoints`** 結構如下：

```text
history_checkpoints[0] -> 最終完成後的檢查點
						next=()
history_checkpoints[1] -> node_output 執行前的檢查點
						next=('node_output',)
history_checkpoints[2] -> node_poem、node_joke 執行前的檢查點
						next=('node_poem', 'node_joke')
history_checkpoints[3] -> node_change_topic 執行前的檢查點
						next=('node_change_topic',)
history_checkpoints[4] -> __start__ 執行前的輸入檢查點
						next=('__start__',)
```

因此，如果希望從寫詩寫笑話開始重放，選擇 **`next == ('node_poem', 'node_joke')`** 的檢查點即可。

**示例如下**

```python
with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    #5. 第一次使用PostgresSaver作為檢查點 需要呼叫方法 setup()
    #checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)

    config = {
        "configurable":{
            "thread_id":"chapter03-08"
        }
    }
    # 獲取到檢查點歷史
    history_checkpoints = list(graph.get_state_history(config=config))

    new_checkpoint = None
    #next = ('node_poem', 'node_joke')
    for checkpoint in history_checkpoints:
        if checkpoint.next == ('node_poem', 'node_joke'):
            new_checkpoint = checkpoint
            break

    # 如果想要實現replay的效果 狀態填寫None  config填寫為之前某一個檢查點的config
    res = graph.invoke(None,config=new_checkpoint.config)
    print(res)
```

**執行結果如下**

```json
2026-07-07 18:31:32.019 | INFO     | __main__:node_joke:59 - node_joke正在執行
2026-07-07 18:31:32.023 | INFO     | __main__:node_poem:50 - node_poem正在執行
2026-07-07 18:31:38.158 | INFO     | __main__:node_output:69 - node_output正在執行
{'final_output': '關於貓咪:狸花貓的七言絕句:《狸花貓》\n玄文斑駁隱花光，夜半巡簷氣自昂。\n踏雪無痕輕似夢，一窗明月一爐香。\n\n注：我的創作思路是捕捉狸花貓的神秘與靈動。首句“玄文斑駁”描繪其毛髮紋理，如暗夜中的花紋；次句“夜半巡簷”展現其夜行習性，氣度不凡。後兩句以“踏雪無痕”喻其輕盈，結句“明月爐香”營造溫馨畫面，暗合狸花貓守護家園的意象，使全詩動靜相生，虛實相映。\n 笑話:# 狸花貓的煩惱\n\n有隻狸花貓去寵物醫院看病，醫生問它：“哪裡不舒服？”\n\n狸花貓嘆了口氣說：“醫生，我總覺得自己不夠‘花’。”\n\n醫生疑惑：“你可是標準的狸花貓啊，條紋多漂亮！”\n\n狸花貓委屈地說：“可是隔壁那隻三花貓，人家身上有黑、白、橘三種顏色，比我繽紛多了！我整天就這一身灰黑條紋，太單調了。”\n\n醫生笑了：“那你想要怎麼辦？”\n\n狸花貓眼睛一亮：“醫生，您能不能給我開點染色劑？我想在背上加幾塊橘色斑點，尾巴再來點白的，耳朵尖染成黑的…”\n\n醫生打斷它：“等等，那樣你就變成‘四不像’了！”\n\n狸花貓思考了一會，突然驕傲地挺起胸膛：“你說得對！我這一身條紋可是老祖宗傳下來的迷彩服，抓老鼠時特別管用！三花貓再好看，還得靠我幫忙抓家裡的老鼠呢！”\n\n醫生欣慰地說：“這就對了。”\n\n狸花貓走出診室，正好遇到一隻胖橘貓。胖橘貓嘲笑它：“喲，這不是那隻會抓老鼠卻不會賣萌的狸花貓嗎？”\n\n狸花貓淡定地回了一句：“我會抓老鼠，你會什麼？”\n\n胖橘貓想了想，尷尬地說：“我…我會吃。”\n\n狸花貓笑道：“那不就成了？你負責吃，我負責抓，咱們各有各的活法！”\n\n—— **適合自己的，才是最好的。** 🐱\n'}

```

本例中：

1. **`node_poem`** 和 **`node_joke`** 被重新執行。
2. **`node_output`** 被重新執行。

由於沒有執行change_topic,所以可以一直寫同一只貓的內容

#### 6.5.4.2. Fork

##### 6.5.4.2.1. 用法說明

**`Fork`** 依賴狀態圖的 **`update_state()`** 方法

**示例如下**

```python
change_input_config = graph.update_state(
    config=before_router_config.config,
    values={"user_input": "幫我寫一個關於布偶貓的笑話"},
    as_node=START
)
```

**其中**：

- **`config`**：歷史檢查點的配置資訊，通常包含 **`thread_id`**、**`checkpoint_ns`** 和 **`checkpoint_id`**。**`LangGraph`** 會據此檢索歷史檢查點

- **`values`**：要應用到該檢查點上的狀態更新

- **`as_node`**：指定這次狀態更新應當被視為哪個節點產生的輸出。

  **`LangGraph`** 會按照該節點的寫入邏輯，將 **`values`** 寫入狀態通道，並據此決定後續從哪些節點繼續執行。

  基於分叉檢查點執行時，並不是重新執行 **`as_node`** 本身，而是從它的後繼節點繼續推進

  如 **`START`** 所屬超步編號為 **`0`**，則恢復時從編號為 **`1`** 的超步開始執行。

**注意**

> **`update_state()`** 不會修改原來的歷史檢查點，而是基於某個歷史檢查點建立一個新的檢查點。這個新檢查點相當於一條新的執行分支。

##### 6.5.4.2.2. 準備檢查點歷史

###### 6.5.4.2.2.1. 準備執行圖並執行一次

**示例如下**

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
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
    username: str
    user_input: str
    output: str

def router_node(state: OverAllState) -> StructuredOutputState:
    logger.info("路由節點已執行")
    user_input = state["user_input"]
    res = model_with_structure.invoke(
        [
            HumanMessage(user_input)
        ]
    )
    logger.info("路由結果-res: {}", res)

    return res

def router(state: StructuredOutputState) -> Literal["node_poem", "node_joke", "node_default"]:
    logger.info("路由函式已執行")
    if state["mode"] == "poem":
        logger.info("路由至 node_poem 節點")
        return "node_poem"
    elif state["mode"] == "joke":
        logger.info("路由至 node_joke 節點")
        return "node_joke"

    logger.info("路由至兜底節點")
    return "node_default"

def node_poem(state: StructuredOutputState) -> OverAllState:
    logger.info(f"node_poem 已執行")
    topic = state["topic"]
    poem = model.invoke([HumanMessage(f"寫一首關於 {topic} 的七言絕句，不要賞析，只給詩句即可")]).content

    return {
        "output": poem
    }

def node_joke(state: StructuredOutputState) -> OverAllState:
    logger.info(f"node_joke 已執行")
    topic = state["topic"]
    joke = model.invoke([HumanMessage(f"寫一個關於 {topic} 的笑話，儘可能簡單，不超過一百字")]).content

    return {
        "output": joke
    }

def node_default(state: StructuredOutputState) -> OverAllState:
    logger.info(f"node_default 已執行")

    return {
        "output": "無法處理的任務型別"
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("router_node", router_node)
builder.add_node("node_poem", node_poem)
builder.add_node("node_joke", node_joke)
builder.add_node("node_default", node_default)

builder.add_edge(START, "router_node")
builder.add_conditional_edges(
    "router_node",
    router,
    path_map=["node_poem", "node_joke", "node_default"]
)
builder.add_edge("node_poem", END)
builder.add_edge("node_joke", END)
builder.add_edge("node_default", END)

checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "123"}}
graph = builder.compile(checkpointer=checkpointer)

from IPython.display import display
display(graph)

res = graph.invoke({
    "username": "小黃",
    "user_input": "幫我寫一首關於布偶貓的七言絕句"
}, config=config)
print(res)
```

執行邏輯如下：

1. **`router_node`** 根據使用者輸入提取結構化結果，例如 **`{"topic": "布偶貓", "mode": "poem"}`**。
2. **`router`** 根據 **`mode`** 決定後續分支。
3. 如果 **`mode == "poem"`**，進入 **`node_poem`**。
4. 如果 **`mode == "joke"`**，進入 **`node_joke`**。
5. 如果無法識別，則進入 **`node_default`**。

執行結果如下

![image-20260611142714758](images/image-20260611142714758.png)

```json
2026-06-11 14:26:48.353 | INFO     | __main__:router_node:31 - 路由節點已執行
2026-06-11 14:26:49.618 | INFO     | __main__:router_node:38 - 路由結果-res: {'topic': '布偶貓', 'mode': 'poem'}
2026-06-11 14:26:49.619 | INFO     | __main__:router:43 - 路由函式已執行
2026-06-11 14:26:49.619 | INFO     | __main__:router:45 - 路由至 node_poem 節點
2026-06-11 14:26:49.620 | INFO     | __main__:node_poem:55 - node_poem 已執行
{
    'username': '小黃', 
    'user_input': '幫我寫一首關於布偶貓的七言絕句', 
    'output': '《布偶貓》\n藍眼澄明玉作團，雲蹤雪影臥雕欄。\n無端一躍梅花落，猶帶嬌聲喚月寒。'
}
```

###### 6.5.4.2.2.2. 獲取歷史檢查點列表

**示例如下**

```python
history_checkpoints = list(graph.get_state_history(config=config))
print(history_checkpoints)
```

**執行結果如下**

```json
[
    StateSnapshot(
        values={
            "username": "小黃",
            "user_input": "幫我寫一首關於布偶貓的七言絕句",
            "output": (
                "《布偶貓》\n"
                "藍眼澄明玉作團，雲蹤雪影臥雕欄。\n"
                "無端一躍梅花落，猶帶嬌聲喚月寒。"
            ),
            "topic": "布偶貓",
            "mode": "poem",
        },
        next=(),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-8784-65e9-8002-e21663d55c94",
            }
        },
        metadata={
            "source": "loop",
            "step": 2,
            "parents": {},
        },
        created_at="2026-06-11T06:26:51.611071+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-7488-66c4-8001-f46b7c2d9a4e",
            }
        },
        tasks=(),
        interrupts=(),
    ),

    StateSnapshot(
        values={
            "username": "小黃",
            "user_input": "幫我寫一首關於布偶貓的七言絕句",
            "topic": "布偶貓",
            "mode": "poem",
        },
        next=("node_poem",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-7488-66c4-8001-f46b7c2d9a4e",
            }
        },
        metadata={
            "source": "loop",
            "step": 1,
            "parents": {},
        },
        created_at="2026-06-11T06:26:49.620436+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-6871-6073-8000-ddcbe680da21",
            }
        },
        tasks=(
            PregelTask(
                id="cb3a8901-3a87-d0b0-3bab-d1adda5563d8",
                name="node_poem",
                path=("__pregel_pull", "node_poem"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "output": (
                        "《布偶貓》\n"
                        "藍眼澄明玉作團，雲蹤雪影臥雕欄。\n"
                        "無端一躍梅花落，猶帶嬌聲喚月寒。"
                    )
                },
            ),
        ),
        interrupts=(),
    ),

    StateSnapshot(
        values={
            "username": "小黃",
            "user_input": "幫我寫一首關於布偶貓的七言絕句",
        },
        next=("router_node",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-6871-6073-8000-ddcbe680da21",
            }
        },
        metadata={
            "source": "loop",
            "step": 0,
            "parents": {},
        },
        created_at="2026-06-11T06:26:48.352564+00:00",
        parent_config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-686b-66c7-bfff-24e0e8d44f4c",
            }
        },
        tasks=(
            PregelTask(
                id="fb88436e-b163-6308-6341-7d8368e041f9",
                name="router_node",
                path=("__pregel_pull", "router_node"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "topic": "布偶貓",
                    "mode": "poem",
                },
            ),
        ),
        interrupts=(),
    ),

    StateSnapshot(
        values={},
        next=("__start__",),
        config={
            "configurable": {
                "thread_id": "123",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1655e8-686b-66c7-bfff-24e0e8d44f4c",
            }
        },
        metadata={
            "source": "input",
            "step": -1,
            "parents": {},
        },
        created_at="2026-06-11T06:26:48.350273+00:00",
        parent_config=None,
        tasks=(
            PregelTask(
                id="a1b5e5fb-ee60-fd7b-68bc-475fa9cb66e2",
                name="__start__",
                path=("__pregel_pull", "__start__"),
                error=None,
                interrupts=(),
                state=None,
                result={
                    "username": "小黃",
                    "user_input": "幫我寫一首關於布偶貓的七言絕句",
                },
            ),
        ),
        interrupts=(),
    ),
]
```

###### 6.5.4.2.2.3. 獲取 `router_node` 之前的檢查點

**示例如下**

**`router_node`** 的上一個檢查點的 **`next`** 欄位為 **`('router_node',)`**，據此篩選檢查點

```python
before_router_checkpoint = next(h for h in history_checkpoints if h.next == ('router_node',))
before_router_checkpoint
```

**執行結果如下**

```json
StateSnapshot(
    values={
        "username": "小黃",
        "user_input": "幫我寫一首關於布偶貓的七言絕句",
    },
    next=("router_node",),
    config={
        "configurable": {
            "thread_id": "123",
            "checkpoint_ns": "",
            "checkpoint_id": "1f1655e8-6871-6073-8000-ddcbe680da21",
        }
    },
    metadata={
        "source": "loop",
        "step": 0,
        "parents": {},
    },
    created_at="2026-06-11T06:26:48.352564+00:00",
    parent_config={
        "configurable": {
            "thread_id": "123",
            "checkpoint_ns": "",
            "checkpoint_id": "1f1655e8-686b-66c7-bfff-24e0e8d44f4c",
        }
    },
    tasks=(
        PregelTask(
            id="fb88436e-b163-6308-6341-7d8368e041f9",
            name="router_node",
            path=("__pregel_pull", "router_node"),
            error=None,
            interrupts=(),
            state=None,
            result={
                "topic": "布偶貓",
                "mode": "poem",
            },
        ),
    ),
    interrupts=(),
)
```

該檢查點表示：

> 使用者輸入已經寫入狀態，下一步將要執行 **`router_node`**。

從這個檢查點分叉，本文採用兩種方案（還可以有別的方案）：

1. 修改輸入，讓 **`router_node`** 重新執行。見 **`6.5.4.2.3.`** 節
2. 直接偽造 **`router_node`** 的輸出，從而跳過 **`router_node`**。見 **`6.5.4.2.4.`** 節

##### 6.5.4.2.3. 只改狀態

###### 6.5.4.2.3.1. 更新配置

**示例如下**

```python
change_input_config = graph.update_state(
    config=before_router_checkpoint.config,
    values={"user_input": "幫我寫一個關於布偶貓的笑話"},
    as_node=START
)
change_input_config
```

這裡把 **`as_node`** 設定為 **`START`**，表示：

> 把這次狀態更新視為 **`START`** 的輸出。

因此，後續執行時會從 **`START`** 的後繼節點繼續推進，也就是重新執行 **`router_node`**。

**上述程式碼執行結果如下**

```json
{
    "configurable": {
        "thread_id": "123",
        "checkpoint_ns": "",
        "checkpoint_id": "1f1655f8-86fb-6dd1-8001-9e7808dfaf1a",
    }
}
```

執行 **`update_state()`** 後會返回一個新的配置，其中包含新的 **`checkpoint_id`**。這個新的 **`checkpoint_id`** 不同於原有歷史檢查點，說明 **`update_state()`** 建立了一個新的檢查點分支。

需要注意：

> **`update_state()`** 返回的是新檢查點的配置，不是新狀態本身。

新的狀態已經被記錄在檢查點後端，執行時生效。可以執行以下程式碼檢視新建的檢查點快照：

```python
graph.get_state(change_input_config)
```

此處不再演示。

###### 6.5.4.2.3.2. 重新執行

**示例如下**

```python
graph.invoke(None, change_input_config)
```

**執行結果如下**

```json
2026-06-11 14:13:44.267 | INFO     | __main__:router_node:31 - 路由節點已執行
2026-06-11 14:13:45.222 | INFO     | __main__:router_node:38 - 路由結果-res: {'topic': '布偶貓', 'mode': 'joke'}
2026-06-11 14:13:45.223 | INFO     | __main__:router:43 - 路由函式已執行
2026-06-11 14:13:45.223 | INFO     | __main__:router:48 - 路由至 node_joke 節點
2026-06-11 14:13:45.225 | INFO     | __main__:node_joke:64 - node_joke 已執行
{
    "username": "小黃",
    "user_input": "幫我寫一個關於布偶貓的笑話",
    "output": (
        "一隻布偶貓照鏡子，問：“魔鏡魔鏡，誰是世界上最美的貓？”  \n"
        "鏡子沒說話。  \n"
        "貓急了：“快說呀！不然我賣萌把你甜碎。”  \n"
        "鏡子終於開口：“……我宕機了，重啟中。”"
    ),
}
```

由執行結果可知：

1. **`user_input`** 已經從“幫我寫一首關於布偶貓的七言絕句”變成“幫我寫一個關於布偶貓的笑話”。而 **`username`** 沒有被更新，仍然保持原值 **`"小黃"`**。說明 **`values`** 是 **狀態更新** 而非完整的 **狀態替換**。
2. **`router_node`** 開始的節點全部重新執行。由於新的輸入被識別為笑話任務，因此後續進入 **`node_joke`**。

##### 6.5.4.2.4. 改狀態且跳過某些節點

###### 6.5.4.2.4.1. 更新配置

如果不希望重新執行 **`router_node`**，而是直接指定 **`router_node`** 的輸出，可以把 **`as_node`** 設定為 **`"router_node"`**。

**示例如下**

```python
skip_router_config = graph.update_state(
    config=before_router_checkpoint.config,
    values={"topic": "狸花貓", "mode": "笑話"},
    as_node="router_node"
)
skip_router_config
```

1. 此處把 **`{"topic": "狸花貓", "mode": "笑話"}`** 當作 **`router_node`** 的輸出。

2. 因此，後續執行時，**`router_node`** 本身不會被重新執行，從它的後繼節點繼續推進。

3. 由於 **`router_node`** 掛載了條件邊：

   ```python
   builder.add_conditional_edges(
       "router_node",
       router,
       path_map=["node_poem", "node_joke", "node_default"]
   )
   ```

   所以當 **`update_state()`** 把 **`values`** 視為 **`router_node`** 的輸出時，條件路由函式 **`router`** 也會根據這次更新後的狀態計算後續分支。

   這裡把 **`mode`** 設定為 **`"笑話"`**，**`router`** 函式命中兜底分支 **`node_default`**。

**執行結果如下**

```json
2026-06-11 14:14:02.223 | INFO     | __main__:router:43 - 路由函式已執行
2026-06-11 14:14:02.223 | INFO     | __main__:router:51 - 路由至兜底節點
{
    "configurable": {
        "thread_id": "123",
        "checkpoint_ns": "",
        "checkpoint_id": "1f1655cb-de15-6c4e-8001-ca03b011e993",
    }
}
```

可以看到：

1. **`update_state()`** 建立了一個新的檢查點，返回的 **`skip_router_config`** 指向這個新檢查點。

2. 日誌中出現了：

   ```text
   路由函式已執行
   路由至兜底節點
   ```

   這說明 **`router_node`** 的節點函式沒有被重新執行，但與 **`router_node`** 條件邊相關的路由函式被執行了。

3. **`update_state()`** 底層會根據 **`as_node`** 找到對應圖節點的 **`writers`**。

   對於 **`router_node`**，**`writers`** 包括狀態寫入器和條件邊對應的路由邏輯。

4. 執行 **`update_state()`** 時，傳入的 **`values`** 會被當作 **`router_node`** 的輸出，交給該節點的 **`writers`** 處理。

   狀態寫入器會把 **`values`** 轉換為對狀態 **`Channel`** 的寫入；條件邊對應的路由邏輯會根據當前狀態計算後繼分支，並生成類似 **`branch:to:node_default`** 這樣的觸發通道寫入。

5. 隨後，**`update_state()`** 會把這些寫入應用到檢查點中，並儲存一個新的檢查點。

   因此，狀態更新和路由結果已經記錄在 **`skip_router_config`** 指向的新檢查點中。後續再呼叫：

   ```python
   graph.invoke(None, skip_router_config)
   ```

   時，執行圖會基於這個新檢查點繼續執行，被觸發的後繼節點也會繼續執行。

綜上，**`graph.update_state()`** 的作用可以理解為：

> 不執行指定節點的節點函式本身，而是把傳入的 **`values`** 當作該節點已經產生的輸出，執行該節點對應的 **`writers`**，應用狀態寫入和可能存在的路由寫入，然後生成一個新的檢查點。

因此，在本例中可以看到：**`router_node`** 的節點邏輯沒有被執行，但它掛載的路由函式被執行，狀態更新也已經生效。

###### 6.5.4.2.4.2. 重新執行

**示例如下**

```python
graph.invoke(None, skip_router_config)
```

**執行結果如下**

```json
2026-06-11 16:49:42.501 | INFO     | __main__:node_default:73 - node_default 已執行
{
  "username": "小黃",
  "user_input": "幫我寫一首關於布偶貓的七言絕句",
  "output": "無法處理的任務型別"
}
```

和分析一致，觸發了兜底分支。

這種方式常用於測試場景。例如：

* 跳過不穩定的大模型路由節點。
* 手動指定路由結果，測試不同分支。
* 修改歷史狀態，驗證後續節點能否正常執行。
* 基於同一個歷史檢查點探索多條可能的執行路徑。

不過在正式業務流程中，應謹慎使用這種方式。因為它是在偽造某個節點的輸出，如果偽造的狀態不符合後續節點的預期，可能導致邏輯混亂，甚至丟擲執行時異常。

# 7. 圖記憶管理

 **`Agent`** 的三種記憶：

- **短期記憶**：透過執行時狀態 **`State`** 訪問，並由檢查點儲存器 **`Checkpointer`** 儲存，它按照 **`thread_id`** 組織，可以實現執行緒內的記憶共享。

- **長期記憶**：透過長期記憶儲存器 **`Store`** 訪問和儲存。資料通常按照元組型別的名稱空間組織，以鍵值對的形式儲存，提供跨會話的記憶共享。

  - 可以按照名稱空間+可選的過濾條件精確檢索

  - 也可以透過語義模糊匹配。

- **執行時上下文**：透過上下文物件 **`Context`** 訪問，只對本次呼叫生效，不會被持久化。

  它更適合傳遞本次執行所需的外部依賴或呼叫引數，如使用者名稱、模型配置、資料庫連線、許可權資訊等。

我們不止一次提到，**`Agent`** 底層就是一個簡易的 **`ReAct`** 架構的 **`LangGraph`** 狀態圖，所以 **`Agent`** 的記憶機制本質上就是 **`LangGraph`** 狀態圖的記憶機制。

生產環境建議用基於持久化資料庫的記憶儲存器，如 **`PostgresSaver`** 和 **`PostgresStore`**。

## 7.1. 短期記憶

只要編譯圖時啟用了 **`Checkpointer`**，並且呼叫圖時複用同一個 **`thread_id`**，**`LangGraph`** 就可以在多次呼叫之間共享同一會話執行緒下的狀態。

我們一直在用，不在贅述。

## 7.2. 長期記憶

長期記憶儲存器在編譯圖時透過 **`store`** 引數傳遞，圖節點中可以透過 **`Runtime`** 物件訪問。

本節會在一個案例中同時用到短期記憶和長期記憶，兩者均使用 **`PostgreSQL`** 作為持久化後端——短期記憶透過 **`PostgresSaver`**，長期記憶透過 **`PostgresStore`**，資料不會隨程序退出而丟失。 

### 7.2.1. 準備長期記憶

**示例如下**

```python
from typing import Final, Tuple
from langgraph.store.postgres import PostgresStore

# 與 6.2.4 節使用同一資料庫
DB_URL = "postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable"
with PostgresStore.from_conn_string(DB_URL) as store:
    # setup() 建立長期記憶所需的表結構，冪等操作
    store.setup()

    # 名稱空間 - 層級結構：("users", "使用者名稱")
    # Final 的作用是告訴靜態型別檢查器，該變數不應該被重新賦值，但 python 執行時不會阻止重新賦值
    USERS_NS: Final[Tuple[str]] = ("users", )
    PREFERENCES_KEY: Final[str] = "preferences"

    # 三層: (領域, 使用者實體)
    # 每個 key 儲存該使用者的不同型別資料
    namespace1 = (*USERS_NS, "Alice")
    value1 = {
        "course": "計算機組成原理",
        "sports": "跑步",
        "food": "紫光園奶皮子酸奶"
    }

    namespace2 = (*USERS_NS, "Bob")
    value2 = {
        "course": "數位電路與類比電路",
        "sports": "跑步",
        "food": "奶皮子糖葫蘆"
    }

    namespace3 = (*USERS_NS, "Black")
    value3 = {
        "course": "數位電路與類比電路",
        "sports": "羽毛球",
        "food": "紫光園奶皮子酸奶"
    }

    store.put(namespace1, PREFERENCES_KEY, value1)
    store.put(namespace2, PREFERENCES_KEY, value2)
    store.put(namespace3, PREFERENCES_KEY, value3)

    for item in store.search(USERS_NS):
        print(item)
```

**執行結果如下**

```json
Item(namespace=['users', 'Alice'], key='preferences', value={'course': '計算機組成原理', 'sports': '跑步', 'food': '紫光園奶皮子酸奶'}, created_at='2026-06-12T09:54:50.593300+00:00', updated_at='2026-06-12T09:54:50.593303+00:00', score=None)
Item(namespace=['users', 'Bob'], key='preferences', value={'course': '數位電路與類比電路', 'sports': '跑步', 'food': '奶皮子糖葫蘆'}, created_at='2026-06-12T09:54:50.593329+00:00', updated_at='2026-06-12T09:54:50.593329+00:00', score=None)
Item(namespace=['users', 'Black'], key='preferences', value={'course': '數位電路與類比電路', 'sports': '羽毛球', 'food': '紫光園奶皮子酸奶'}, created_at='2026-06-12T09:54:50.593348+00:00', updated_at='2026-06-12T09:54:50.593348+00:00', score=None)
```

這裡使用 **`USERS_NS`** 作為頂層名稱空間，`store.search(USERS_NS)` 會查詢所有以 **`("users",)`** 開頭的記憶資料。返回的每條資料都是一個 **`Item`** 例項。

需要注意：

1. **`namespace`** 使用元組是硬性約束，天然表達層級結構。本例使用兩層名稱空間 **`("users", "Alice")`**，清晰區分了**領域（`users`）**和**實體（使用者名稱）**，而具體儲存什麼型別的資料則由 **`key`** 參數列達（如 **`"preferences"`**）。

2. **`(*USERS_NS, "Alice")`** 的寫法表示對已有元組進行解包，再拼接新的名稱空間片段。

3. **`PostgresStore`** 將長期記憶持久化到 **`PostgreSQL`** 中，程式重啟後資料不會丟失，適合生產環境。本節使用和 **6.2.4節**、**6.5.4.1節** 相同的資料庫例項。

4. 如果希望支援語義檢索，需要在 **`Store`** 中配置索引和 **`embedding`** 函式。未配置索引時，**`search()`** 只能按照名稱空間和過濾條件檢索。

### 7.2.2. 訪問長期記憶

長期記憶儲存器可以透過節點函式中的 **`runtime.store`** 訪問。

**示例如下**

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from langgraph.graph.message import MessagesState
from langgraph.runtime import Runtime
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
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

class OverAllState(MessagesState):
    username: str
    user_input: str
    output: str
    preferences: dict[str, str] # 使用者偏好

def check_preferences_node(state: OverAllState, runtime: Runtime) -> OverAllState:
    # 從短期記憶中獲取使用者名稱
    username = state["username"]
    # 獲取長期記憶儲存器 store
    store = runtime.store

    # 根據使用者資訊拼接名稱空間，查詢使用者偏好
    namespace = (*USERS_NS, username)
    key = PREFERENCES_KEY
    item = store.get(namespace, key)

    if not item:
        logger.warning("長期記憶中沒有 {} 的偏好資料", username)
        return {}

    logger.info("長期記憶中儲存的使用者偏好: {}", item.value)
    return {
        "preferences": item.value
    }

# 路由函式，如果狀態中沒有使用者偏好，則從長期記憶中查詢，否則直接執行模型節點
def router(state: OverAllState) -> Literal["check_preferences_node", "llm_node"]:
    if not state.get("preferences"):
        logger.info("需要從長期記憶中查詢使用者偏好")
        return "check_preferences_node"
    logger.info("使用者偏好已存在，不必查詢")
    return "llm_node"

def llm_node(state: OverAllState) -> OverAllState:
    # 長期記憶中未必有使用者偏好
    preferences = state.get("preferences", {})
    user_input = state["user_input"]
    human_prompt = (f"這是使用者的偏好: \n{preferences}\n"
              f"這是使用者的需求: \n{user_input}\n")
    system_prompt = "請根據使用者偏好解決使用者需求"

    # 獲取歷史訊息列表，如果歷史為空則初始化系統提示詞
    messages: list[SystemMessage | HumanMessage | AIMessage | ToolMessage] = [
        SystemMessage(content=system_prompt)
    ] if not state.get("messages", []) else state["messages"]

    model_response = model.invoke(messages + [HumanMessage(content=human_prompt)])
    output = model_response.content

    return {
        "messages": messages + [HumanMessage(content=human_prompt), model_response],
        "output": output
    }

builder = StateGraph(state_schema=OverAllState)
builder.add_node("check_preferences_node", check_preferences_node)
builder.add_node("llm_node", llm_node)
builder.add_conditional_edges(START, router, path_map=["check_preferences_node", "llm_node"])
builder.add_edge("check_preferences_node", "llm_node")
builder.add_edge("llm_node", END)

# DB_URL 與 6.2.4 節一致
DB_URL = "postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable"
# 編譯時傳遞短期記憶和長期記憶儲存器（均使用 PostgreSQL）
with PostgresSaver.from_conn_string(DB_URL) as checkpointer, \
     PostgresStore.from_conn_string(DB_URL) as store:
    checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer, store=store)
    from IPython.display import display
    display(graph)

    config = {"configurable": {"thread_id": "345"}}
    res = graph.invoke({"username": "Alice", "user_input": "我有點無聊，和我聊聊天吧"}, config=config)

    print('=' * 30, '->  <-', '=' * 30)
    print(res)

    # 第二次呼叫：複用同一個 thread_id，觀察短期記憶快取效果
    new_res = graph.invoke({"user_input": "推薦一下酸奶"}, config=config)
    new_messages = new_res.pop("messages")
    print('=' * 30, '->  <-', '=' * 30)
    print(new_res)
```

**執行結果如下**

![image-20260612184930979](images/image-20260612184930979.png)

```json
2026-06-12 18:53:39.351 | INFO     | __main__:router:51 - 需要從長期記憶中查詢使用者偏好
2026-06-12 18:53:39.356 | INFO     | __main__:check_preferences_node:43 - 長期記憶中儲存的使用者偏好: {'course': '計算機組成原理', 'sports': '跑步', 'food': '紫光園奶皮子酸奶'}
============================== -> 不包含訊息列表的執行結果 <- ==============================
{
    'username': 'Alice',
    'user_input': '我有點無聊，和我聊聊天吧', 
    'output': '哈哈，好啊！正好你學了《計算機組成原理》，我有個腦洞問題想請教一下：如果讓你把“跑步的節奏感”比喻成計算機裡的一個部件（比如CPU、記憶體、流水線），你會怎麼對應呢？😄 順便，我推薦你邊慢跑邊思考這個問題，跑完再來份紫光園奶皮子酸奶犒勞自己，簡直完美！', 
    'preferences': {
        'course': '計算機組成原理', 
        'sports': '跑步', 
        'food': '紫光園奶皮子酸奶'
    }
}
============================== -> 訊息列表 <- ==============================
================================ System Message ================================

請根據使用者偏好解決使用者需求
================================ Human Message =================================

這是使用者的偏好: 
{
    'course': '計算機組成原理', 
    'sports': '跑步', 
    'food': '紫光園奶皮子酸奶'
}
這是使用者的需求: 
我有點無聊，和我聊聊天吧

================================== Ai Message ==================================

哈哈，好啊！正好你學了《計算機組成原理》，我有個腦洞問題想請教一下：如果讓你把“跑步的節奏感”比喻成計算機裡的一個部件（比如CPU、記憶體、流水線），你會怎麼對應呢？😄 順便，我推薦你邊慢跑邊思考這個問題，跑完再來份紫光園奶皮子酸奶犒勞自己，簡直完美！

```

**執行流程如下**：

1. 第一次呼叫時，狀態中還沒有 **`preferences`**。
2. 路由函式會路由至 **`check_preferences_node`**。
3. **`check_preferences_node`** 從長期記憶儲存器中讀取使用者偏好。
4. 讀取到的偏好會寫入圖狀態，成為當前會話執行緒中的短期記憶。
5. 後續節點可以直接從狀態中讀取 **`preferences`**。

### 7.2.3. 再次呼叫

在同一個 **`with`** 塊中再次呼叫計算圖，並複用同一個 **`thread_id`**，可以看到短期記憶的效果。該程式碼已包含在上節的 **`with`** 程式碼塊末尾。

**執行結果如下**

```json
2026-06-12 18:54:12.446 | INFO     | __main__:router:53 - 使用者偏好已存在，不必查詢
============================== -> 不包含訊息列表的執行結果 <- ==============================
{
    'username': 'Alice', 
    'user_input': '推薦一下酸奶', 
    'output': '哈哈，看來你對紫光園奶皮子酸奶是真愛啊！不過既然你點名要推薦酸奶，我得先問一句——你是想換換口味試試別的，還是想讓我幫你吹爆紫光園這款？（畢竟按你的偏好，它簡直是“計算機組成原理”級別的完美搭配：**奶皮子像CPU快取一樣濃縮精華，酸甜度像流水線排程一樣平衡，吃完跑步時還能提供“資料預取”般的能量**😂）\n\n如果是**忠於原味**，那必須再安利一次紫光園：濃稠拉絲、奶香爆炸，跑完步來一罐，簡直像給肌肉做了個“中斷響應”！如果是**想嚐鮮**，我推薦：\n1. **蘭格格天邊的額吉**——蒙古風味，酸度低、像RISC精簡指令集一樣純淨；\n2. **簡愛父愛配方**——無新增糖，適合跑步後控糖，像低功耗處理器；\n3. **卡士原態酪乳**——口感像固態硬碟般紮實綿密，適合當夜宵。\n\n不過……你確定要換掉紫光園嗎？🤔', 
    'preferences': {
        'course': '計算機組成原理', 
        'sports': '跑步', 
        'food': '紫光園奶皮子酸奶'
    }
}
============================== -> 訊息列表 <- ==============================
================================ System Message ================================

請根據使用者偏好解決使用者需求
================================ Human Message =================================

這是使用者的偏好: 
{
    'course': '計算機組成原理', 
    'sports': '跑步', 
    'food': '紫光園奶皮子酸奶'
}
這是使用者的需求: 
我有點無聊，和我聊聊天吧

================================== Ai Message ==================================

哈哈，好啊！正好你學了《計算機組成原理》，我有個腦洞問題想請教一下：如果讓你把“跑步的節奏感”比喻成計算機裡的一個部件（比如CPU、記憶體、流水線），你會怎麼對應呢？😄 順便，我推薦你邊慢跑邊思考這個問題，跑完再來份紫光園奶皮子酸奶犒勞自己，簡直完美！
================================ Human Message =================================

這是使用者的偏好: 
{
    'course': '計算機組成原理', 
    'sports': '跑步', 
    'food': '紫光園奶皮子酸奶'
}
這是使用者的需求: 
推薦一下酸奶

================================== Ai Message ==================================

哈哈，看來你對紫光園奶皮子酸奶是真愛啊！不過既然你點名要推薦酸奶，我得先問一句——你是想換換口味試試別的，還是想讓我幫你吹爆紫光園這款？（畢竟按你的偏好，它簡直是“計算機組成原理”級別的完美搭配：**奶皮子像CPU快取一樣濃縮精華，酸甜度像流水線排程一樣平衡，吃完跑步時還能提供“資料預取”般的能量**😂）

如果是**忠於原味**，那必須再安利一次紫光園：濃稠拉絲、奶香爆炸，跑完步來一罐，簡直像給肌肉做了個“中斷響應”！如果是**想嚐鮮**，我推薦：
1. **蘭格格天邊的額吉**——蒙古風味，酸度低、像RISC精簡指令集一樣純淨；
2. **簡愛父愛配方**——無新增糖，適合跑步後控糖，像低功耗處理器；
3. **卡士原態酪乳**——口感像固態硬碟般紮實綿密，適合當夜宵。

不過……你確定要換掉紫光園嗎？🤔
```

第二次執行前，狀態中已經包含：

* **`username`**
* **`preferences`**
* **`messages`**
* 上一次呼叫生成的 **`output`**

因此路由函式會直接判斷：

```python
logger.info("使用者偏好已存在，不必查詢")
```

因此，本次呼叫不會重新訪問長期記憶儲存器，而是直接複用當前會話狀態中快取的使用者偏好。

這正是短期記憶和長期記憶協作的典型模式：

> 第一次呼叫從長期記憶中讀取資料，並寫入短期記憶；後續同一會話執行緒內優先複用短期記憶，避免重複查詢長期記憶。

## 7.3. 執行時上下文

在某些場景下，我們希望在呼叫圖時傳入一些**僅對當次呼叫有效**的資訊，比如當前登入使用者、請求來源、呼叫方標識等。這些資訊不適合放入圖狀態（圖狀態會被持久化並在同一會話中跨呼叫共享），而應該透過**執行時上下文（Runtime Context）**傳遞。

執行時上下文的特點是：

> **僅對本次呼叫生效，不會被持久化，也不會在同一會話的下一次呼叫中自動恢復。**

執行時上下文的使用方式：

1. 初始化狀態圖時，使用 **`context_schema`** 定義上下文型別。
2. 呼叫圖時透過 **`context`** 引數傳入上下文物件。
3. 節點或路由函式中透過 **`runtime.context`** 訪問上下文。

### 7.3.1. 訪問執行時上下文

下面透過一個簡單的客服機器人案例演示執行時上下文的用法。

**場景**：不同的使用者呼叫同一個機器人，機器人根據執行時上下文中的**使用者名稱**和**會員等級**，生成不同風格的回覆。

**圖結構**：

```text
START -> llm_node -> END
```

**示例如下**

```python
from dataclasses import dataclass
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.runtime import Runtime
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

# 1. 定義執行時上下文型別
@dataclass
class UserContext:
    username: str
    membership_level: str  # "普通使用者" / "VIP"

# 2. 定義圖狀態
class OverAllState(MessagesState):
    user_input: str
    output: str

# 3. 定義節點：透過 runtime.context 訪問執行時上下文
def llm_node(state: OverAllState, runtime: Runtime[UserContext]) -> OverAllState:
    runtime_context = runtime.context

    if runtime_context:
        username = runtime_context.username
        level = runtime_context.membership_level
        logger.info(f"當前使用者: {username}, 會員等級: {level}")

        if level == "VIP":
            system_prompt = f"你是高階客服助理。當前VIP使用者是{username}，請使用尊稱'您'，語氣熱情周到，回覆末尾加上'🎖️VIP專屬服務'。"
        else:
            system_prompt = f"你是普通客服助理。當前使用者是{username}，請友好簡潔地回覆。"
    else:
        logger.warning("執行時上下文為空，使用預設風格")
        system_prompt = "你是客服助理，請友好簡潔地回覆。"

    user_input = state["user_input"]
    messages = state.get("messages", [])
    response = model.invoke(
        [HumanMessage(content=system_prompt)] +
        messages +
        [HumanMessage(content=user_input)]
    )

    return {
        "messages": [response],
        "output": response.content
    }

# 4. 構建圖，傳入 context_schema
builder = StateGraph(state_schema=OverAllState, context_schema=UserContext)
builder.add_node("llm_node", llm_node)
builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

graph = builder.compile()

# === 第一次呼叫：傳入執行時上下文（VIP使用者） ===
print("=" * 30, "第一次呼叫：VIP使用者", "=" * 30)
config = {"configurable": {"thread_id": "demo-7.3"}}
res = graph.invoke(
    {"user_input": "你好，幫我查一下最近有什麼優惠活動"},
    config=config,
    context=UserContext(username="Alice", membership_level="VIP")
)

print(f"output: {res['output']}")
print()

# === 第二次呼叫：不傳執行時上下文 ===
print("=" * 30, "第二次呼叫：不傳上下文", "=" * 30)
res2 = graph.invoke(
    {"user_input": "再幫我看看有沒有新品"},
    config=config
)

print(f"output: {res2['output']}")

from IPython.display import display
display(graph)
```

**執行結果如下**

![image-20260709174052171](images\image-20260709174052171.png)

```json
2026-07-09 17:40:27.208 | INFO     | __main__:llm_node:39 - 當前使用者: Alice, 會員等級: VIP
============================== 第一次呼叫：VIP使用者 ==============================
2026-07-09 17:40:29.116 | WARNING  | __main__:llm_node:46 - 執行時上下文為空，使用預設風格
output: 尊敬的Alice您好！非常感謝您的諮詢🎉 我們近期為VIP使用者準備了多項專屬優惠活動，包括但不限於：1）滿額立減（消費滿888元立減88元）；2）積分翻倍（指定商品享3倍積分）；3）限時閃購（每日10:00-12:00精選好物低至5折）。如需瞭解具體參與商品或為您定製個性化推薦，請隨時告知，我將全力為您服務！🎖️VIP專屬服務

============================== 第二次呼叫：不傳上下文 ==============================
output: 您好！目前新品資訊尚未更新，建議您關注官方渠道獲取最新動態。如有其他問題，歡迎隨時諮詢，我會盡力為您解答！😊
```

**分析**

1. **第一次呼叫**傳入了 **`context=UserContext(username=”Alice”, membership_level=”VIP”)`**，節點透過 **`runtime.context`** 讀取到使用者名稱和會員等級，生成了VIP風格的回覆，末尾帶上了 **`🎖️VIP專屬服務`** 標識。

2. **第二次呼叫**使用了相同的 **`thread_id`**，但沒有傳入 **`context`**。此時 **`runtime.context`** 為 **`None`**，節點走入了預設風格分支，回覆中不再有VIP標識。

這個對比可以清晰地看到：

> **執行時上下文僅對當次呼叫生效，不會被持久化。即使使用相同的 `thread_id`，下一次呼叫也不會自動繼承上一次的上下文。**

### 7.3.2. 小結

執行時上下文適合傳遞以下資訊：

| 適合放入執行時上下文         | 不適合（應放入圖狀態）           |
| ---------------------------- | -------------------------------- |
| 當前登入使用者資訊             | 需要在多輪對話間共享的資料       |
| 請求來源（Web / API / 小程式） | 需要在檢查點中恢復的執行進度   |
| 呼叫方標識、Trace ID         | 需要跨呼叫持久化的業務資料       |
| 本次呼叫的功能開關           | 節點間需要傳遞的計算結果         |

簡單來說：

> **跨呼叫共享、需要持久化的資料 → 放入 State；僅當次呼叫有效的資訊 → 放入 Runtime Context。**

## 7.4. Node總結：LangGraph的節點

### 7.4.1. 節點的本質

從使用者視角看，**`LangGraph`** 的節點通常是一個可呼叫物件，最常見的是同步或非同步 **`Python`** 函式：

```python
def sync_node(state: State) -> State:
    ...

async def async_node(state: State) -> State:
    ...
```

除此之外，節點也可以是符合要求的其他可呼叫物件或 **`Runnable`** 例項。

從原始碼實現角度看，節點最終會被轉換或包裝為可執行物件，並作為 **`PregelNode.bound`** 儲存。

### 7.4.2. 節點函式的完整形態

狀態圖節點的第一個位置引數用於接收圖狀態。

此外，**`LangGraph`** 還可以在執行時注入**執行時配置**、**執行時物件**和**流式寫入器**等引數。

普通圖節點通常使用以下四個引數：

- **`state`**：輸入節點的圖狀態。**`state`** 是位置傳參，因此引數名稱不重要，但通常約定命名為 **`state`**

- **`config`**：狀態圖的執行時配置，它是一個 **`RunnableConfig`** 例項，底層執行時在節點函式執行前透過關鍵字傳參動態注入。

  可以透過 **`config`** 訪問當前執行緒的 **`thread_id`**、超步序號、遞迴限制等配置資訊。如下

  ```python
  config["configurable"]["thread_id"] 
  config["recursion_limit"]
  config["metadata"]
  ```

- **`runtime`**：狀態圖的執行時物件，可以透過它訪問執行時上下文、長期記憶儲存器等資訊。底層執行時在節點函式執行前透過關鍵字傳參動態注入。

- **`writer`**：流式寫入器，通常用於自定義流式輸出。詳見流處理章節。

典型寫法如下： 

```python
def node(state: State, config: RunnableConfig, runtime: Runtime[Context]) -> State:
    ...
```

* 編譯圖時傳入 **`checkpointer`**，並在呼叫時傳入 **`config`**，可以在節點中透過 **`config`** 間接訪問當前呼叫的配置資訊，如 **`thread_id`**。
* 編譯圖時傳入 **`store`** 後，可以在節點中透過 **`runtime.store`** 訪問長期記憶儲存器。
* 初始化狀態圖時傳入 **`context_schema`**，並在呼叫時傳入 **`context`** 後，可以在節點中透過 **`runtime.context`** 訪問執行時上下文。

### 7.4.3. 節點的觸發和執行

#### 7.4.3.1. 節點的觸發

##### 7.4.3.1.1. 使用者視角

從使用者層面看，節點由圖中的控制流關係（普通邊、條件邊和動態控制指令）觸發：

* 普通邊決定固定的後繼節點。
* 條件邊根據路由函式的返回值決定後繼節點。
  * 可以返回普通節點名稱
  * 也可以返回 **`Send`** 例項，從而動態派發多個並行任務，常用於 **`Map-Reduce`** 場景。

* **`Command.goto`** 可以在節點返回時動態指定後繼節點。

##### 7.4.3.1.2. 原始碼視角

從原始碼實現角度看，**`LangGraph`** 會將圖狀態和節點之間的觸發關係組織為通道。

其中，狀態欄位通常對應狀態通道，節點之間的控制流關係則透過觸發通道或屏障通道表示。對於普通的單節點觸發關係，目標節點通常會訂閱如下形式的內部通道：

```text
branch:to:<node_name>
```

例如，對於普通邊：

```python
builder.add_edge("node_a", "node_b")
```

執行時 **`node_a`** 的寫入器會向以下通道寫入資料：

```text
branch:to:node_b
```

而 **`node_b`** 會將該通道註冊為自己的觸發通道。

條件邊和 **`Command.goto`** 最終也會根據目標節點生成相應的觸發通道寫入。**`Send`** 則會生成動態派發任務所需的 **`Send`** 資料包。

對於多個前驅節點共同匯聚到同一個節點的情況，底層還可能使用類似下面的屏障通道：

```text
join:<node_a>+<node_b>:<node_c>
```

用於等待指定的前驅節點全部完成。

當某個節點訂閱的觸發通道在當前超步中產生新的寫入後，該節點會在下一超步被排程。

#### 7.4.3.2. 節點的執行

##### 7.4.3.2.1. 使用者視角

從使用者層面看，節點執行過程可以理解為：

1. **`LangGraph`** 從當前圖狀態中讀取節點需要的欄位，並構造節點輸入。

2. 呼叫節點函式，執行其業務邏輯。

3. 節點函式返回狀態更新、**`Command`** 或其他受支援的結果。

4. **`LangGraph`** 將節點返回值轉換為狀態通道和控制通道的寫入條目。

5. 如果當前節點掛載了條件邊，則執行條件邊路由邏輯，根據包含當前節點更新的狀態決定後繼節點。

6. 當前超步的所有任務執行完畢後，**`LangGraph`** 彙總這些寫入，並根據各狀態欄位的 **`Reducer`** 規則更新圖狀態。

節點通常只需要返回發生變化的欄位，而不需要返回完整狀態。例如：

```python
def node_a(state: State) -> State:
    return {"count": state["count"] + 1}
```

其中：

```python
{"count": state["count"] + 1}
```

表示對狀態的更新，而不是一份必須包含所有欄位的完整狀態。

##### 7.4.3.2.2. 原始碼視角

從原始碼實現角度看，節點業務邏輯、狀態寫入邏輯和控制流寫入邏輯會被組合成一個可順序執行的可執行物件。

編譯節點時，**`LangGraph`** 會建立一個 **`PregelNode`**。

相關原始碼位於 **`CompiledStateGraph`** 類的 **`attach_node()`** 方法中，如下

```python
self.nodes[key] = PregelNode(
    triggers=[branch_channel],
    # read state keys and managed values
    channels=("__root__" if is_single_input else input_channels),
    # coerce state dict to schema class (eg. pydantic model)
    mapper=mapper,
    # publish to state keys
    writers=[ChannelWrite(write_entries)],
    metadata=node.metadata,
    retry_policy=node.retry_policy,
    cache_policy=node.cache_policy,
    bound=node.runnable,  # type: ignore[arg-type]
)
```

其中：

* **`bound`** 儲存節點的業務邏輯；
* **`writers`** 儲存節點執行完成後需要呼叫的寫入器；
* **`triggers`** 儲存能夠觸發該節點的通道。

可以近似表示為：

```text
PregelNode
├── bound：節點業務邏輯
├── writers：狀態和控制流寫入器
└── triggers：能夠觸發該節點的通道
```

因此，從整體上看，節點執行並不是簡單地”呼叫一個函式並返回結果”，而是：

> 執行業務邏輯，生成狀態和控制流寫入，並透過目標節點觸發通道或動態任務寫入，為下一超步生成待排程任務，持續推動計算圖執行。


---

# 附錄A. PostgreSQL的部署與配置

## A.1. PostgreSQL簡介

### A.1.1. 什麼是PostgreSQL

**`PostgreSQL`**（簡稱 **`PG`**）是一款開源的**關係型資料庫管理系統（`RDBMS`）**，誕生於1996年，至今已有近30年的發展歷史。它以**穩定性、可靠性、`ACID`事務支援**和**強大的擴充套件能力**著稱，是目前生產環境中使用最廣泛的開源關係型資料庫之一。

**`PostgreSQL`** 的主要特點包括：

* **`ACID`事務**：完整支援原子性（`Atomicity`）、一致性（`Consistency`）、隔離性（`Isolation`）、永續性（`Durability`），確保資料操作的可靠性；
* **豐富的資料型別**：不僅支援傳統的整數、浮點數、字串，還原生支援 **`JSON`/`JSONB`**、陣列、範圍型別等，使其可以同時承擔”關係型”和”文件型”資料庫的角色；
* **可擴充套件性**：支援自定義資料型別、函式、索引型別，擁有豐富的擴充套件生態；
* **跨平臺**：支援 **`Windows`**、**`Linux`**、**`macOS`** 等主流作業系統。

在 **`LangGraph`** 的上下文中，**`PostgreSQL`** 主要被用作**檢查點（`Checkpoint`）的持久化後端**，同時也支援作為**長期記憶儲存**使用。

### A.1.2. 為什麼LangGraph需要PostgreSQL

在之前的 **6.2.4節** 中，我們提到”在學習 **`LangChain`** 時，我們已經介紹了 **`PostgreSQL`** 的部署和 **`PostgresSaver`** 的用法”。但如果你沒有學習過 **`LangChain`** 課程，或者希望在本課程中獲得完整的知識閉環，本附錄將從零開始介紹 **`PostgreSQL`** 的部署與使用。

回顧一下第 **6.2.2節** 中檢查點後端的對比：

| 後端                    | 適用場景                               |
| ----------------------- | -------------------------------------- |
| **`InMemorySaver`**     | 學習、除錯、本地實驗；程序結束資料丟失 |
| **`SQLite`**            | 輕量級本地持久化；單程序場景           |
| **`PostgreSQL`**        | 生產環境；跨程序、跨服務共享狀態       |
| **`MongoDB`**           | 生產環境；偏好文件模型                 |
| **`Redis`**             | 生產環境；高吞吐、低延遲快取場景       |

**`InMemorySaver`** 將檢查點儲存在當前 **`Python`** 程序的記憶體中。每次重啟程式，記憶體中的資料就會丟失——這對於需要跨多次呼叫記住對話歷史的多輪對話場景顯然是不夠的。

**`PostgresSaver`** 則將檢查點寫入 **`PostgreSQL`** 資料庫。與程式程序的生命週期解耦：
* 多次執行同一個 **`thread_id`** 的對話，歷史訊息會持續累積；
* 重啟 **`Python`** 程式後，只要資料庫中的記錄還在，歷史檢查點就能被恢復；
* 多個 **`Python`** 程序可以共享同一個 **`PostgreSQL`** 例項，實現跨程序的狀態共享。

**`PostgresSaver`** 來自 **`langgraph-checkpoint-postgres`** 包，本節附錄將完整介紹如何部署和配置它所需的 **`PostgreSQL`** 環境。

### A.1.3. 本文使用的連線資訊

為與 **6.2.4節** 的程式碼保持一致，本附錄統一使用以下連線資訊：

| 配置項          | 值                                                                                                                                 |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| **`Host`**      | **`localhost`**                                                                                                                    |
| **`Port`**      | **`5432`**（**`PostgreSQL`** 預設埠）                                                                                           |
| **`Database`**  | **`langgraph_db`**                                                                                                                 |
| **`User`**      | **`langgraph_user`**                                                                                                               |
| **`Password`**  | **`123456`**                                                                                                                       |
| **`SSL Mode`**  | **`disable`**（本地開發環境關閉 SSL）                                                                                              |
| **連線URL**     | **`postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable`**                                               |

> **注意**：這裡的 **`sslmode=disable`** 表示關閉 **`SSL`** 連線，僅適用於本地開發和測試環境。生產環境中建議啟用 **`SSL`** 並修改為強密碼。


## A.2. PostgreSQL的安裝與部署

本節介紹兩種安裝方式：**`Docker`** 部署（推薦，簡單快速）和 **`Windows`** 直接安裝（無需額外安裝 **`Docker`**）。

### A.2.1. 方式一：使用Docker部署（推薦）

**`Docker`** 部署的優勢在於：無需修改系統環境，安裝解除安裝乾淨，版本切換方便，一條命令即可啟動。

> 如果你還沒有安裝 **`Docker`**，請先訪問 **[Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/)** 下載並安裝。安裝完成後確保 **`Docker Engine`** 處於執行狀態（桌面右下角 **`Docker`** 圖示為綠色）。

#### A.2.1.1. 拉取PostgreSQL映象

開啟 **`PowerShell`** 或 **`CMD`** 終端，執行：

```bash
docker pull postgres:16
```

這裡選擇 **`PostgreSQL 16`** 版本，是當前最新的穩定大版本，與 **`langgraph-checkpoint-postgres==3.0.5`** 相容。

拉取完成後，可透過以下命令檢視本地已有的映象：

```bash
docker images | findstr postgres
```

#### A.2.1.2. 執行PostgreSQL容器

執行以下命令啟動容器：

```bash
docker run -d `
  --name langgraph-postgres `
  -e POSTGRES_DB=langgraph_db `
  -e POSTGRES_USER=langgraph_user `
  -e POSTGRES_PASSWORD=123456 `
  -p 5432:5432 `
  postgres:16
```

> **Windows `CMD` 使用者注意**：上述換行使用了 **`PowerShell`** 的反引號 `` ` ``。如果在 **`CMD`** 中執行，需要將 `` ` `` 替換為 `^`，或寫成一整行：
> ```bash
> docker run -d --name langgraph-postgres -e POSTGRES_DB=langgraph_db -e POSTGRES_USER=langgraph_user -e POSTGRES_PASSWORD=123456 -p 5432:5432 postgres:16
> ```

各引數含義：

| 引數 | 含義 |
| ---- | ---- |
| **`-d`** | 後臺執行（`daemon` 模式），終端關閉後容器不會停止 |
| **`--name langgraph-postgres`** | 容器名稱，方便後續管理 |
| **`-e POSTGRES_DB=langgraph_db`** | 建立容器時自動建立名為 **`langgraph_db`** 的資料庫 |
| **`-e POSTGRES_USER=langgraph_user`** | 自動建立使用者 **`langgraph_user`** |
| **`-e POSTGRES_PASSWORD=123456`** | 設定該使用者的密碼為 **`123456`** |
| **`-p 5432:5432`** | 將容器的 5432 埠對映到宿主機的 5432 埠 |

> **注意**：透過環境變數自動建立的資料庫和使用者，其許可權已自動配置好，無需再手動授權。如果使用手動安裝方式，則需要額外執行授權步驟（見 **A.3.2節**）。

#### A.2.1.3. 驗證容器執行狀態

```bash
# 檢視正在執行的容器
docker ps

# 如果看不到 langgraph-postgres，檢視所有容器（包括已停止的）
docker ps -a

# 檢視容器日誌
docker logs langgraph-postgres
```

如果容器沒有執行，可以透過以下命令啟動：

```bash
docker start langgraph-postgres
```

> **常用容器管理命令**：
> ```bash
> docker stop langgraph-postgres    # 停止容器
> docker start langgraph-postgres   # 啟動容器
> docker restart langgraph-postgres # 重啟容器
> docker rm langgraph-postgres      # 刪除容器（需要先停止）
> ```

#### A.2.1.4. Docker Compose方式（可選）

如果更習慣使用 **`Docker Compose`** 管理容器，可以建立 `docker-compose.yml` 檔案：

```yaml
version: '3.8'
services:
  postgres:
    image: postgres:16
    container_name: langgraph-postgres
    environment:
      POSTGRES_DB: langgraph_db
      POSTGRES_USER: langgraph_user
      POSTGRES_PASSWORD: 123456
    ports:
      - “5432:5432”
    volumes:
      - pgdata:/var/lib/postgresql/data  # 持久化資料，容器刪除後資料不丟失

volumes:
  pgdata:
```

然後在 `docker-compose.yml` 所在目錄執行：

```bash
docker compose up -d
```

**`volumes`** 配置將資料庫檔案對映到宿主機，**即使容器被刪除，資料也不會丟失**——這對於儲存檢查點資料非常重要。


### A.2.2. 方式二：Windows直接安裝

如果你不想安裝 **`Docker`**，也可以直接在 **`Windows`** 上安裝 **`PostgreSQL`**。

#### A.2.2.1. 下載安裝包

訪問 **[PostgreSQL Windows 官方下載頁](https://www.postgresql.org/download/windows/)**，或直接訪問 **[EDB安裝包下載頁](https://www.enterprisedb.com/downloads/postgres-postgresql-downloads)**，選擇 **`PostgreSQL 16.x`** 版本、**`Windows x86-64`** 架構的安裝包下載。

> 建議下載帶有 **`pgAdmin`**（圖形化管理工具）的完整安裝包。

#### A.2.2.2. 安裝步驟

1. **執行安裝程式**：雙擊下載的 `.exe` 檔案，點選 **`Next`**；
2. **選擇安裝目錄**：建議保持預設路徑 `C:\Program Files\PostgreSQL\16\`；
3. **選擇安裝元件**：勾選 **`PostgreSQL Server`**、**`pgAdmin 4`**（可選）、**`Command Line Tools`**（必選，需要 **`psql`** 命令列工具）；
4. **設定超級使用者密碼**：安裝程式會要求為 **`postgres`** 超級使用者設定密碼（記好這個密碼）；
5. **設定埠**：保持預設 **`5432`**；
6. **選擇區域設定**：保持預設 **`Default locale`**；
7. **安裝**：等待進度條完成。

#### A.2.2.3. 驗證安裝

安裝完成後，開啟 **`CMD`** 或 **`PowerShell`**：

```bash
# 檢查 psql 是否可用
psql --version

# 使用超級使用者連線資料庫
psql -h localhost -p 5432 -U postgres
```

輸入安裝時設定的 **`postgres`** 密碼，如果能進入 **`psql`** 互動介面（顯示 `postgres=#` 提示符），說明安裝成功。

#### A.2.2.4. Windows服務管理

**`PostgreSQL`** 安裝後會自動註冊為 **`Windows`** 服務（服務名：**`postgresql-x64-16`**），預設開機自啟。

常用服務管理操作：

```bash
# 檢視服務狀態（PowerShell）
Get-Service postgresql-x64-16

# 手動啟動服務
net start postgresql-x64-16

# 手動停止服務
net stop postgresql-x64-16
```

也可以透過 **`services.msc`**（服務管理器）圖形介面管理。


### A.2.3. 安裝Python依賴

無論選擇哪一種安裝方式，都需要安裝 **`Python`** 側的依賴包：

```bash
pip install langgraph-checkpoint-postgres==3.0.5
pip install psycopg[binary]
```

| 包名 | 作用 |
| ---- | ---- |
| **`langgraph-checkpoint-postgres`** | **`LangGraph`** 的 **`PostgreSQL`** 檢查點後端，提供 **`PostgresSaver`** |
| **`psycopg[binary]`** | **`Python`** 的 **`PostgreSQL`** 驅動，負責底層資料庫通訊 |

> **`langgraph-checkpoint-postgres`** 內部依賴 **`psycopg`**，但建議顯式安裝以確保版本正確。**`[binary]`** 字尾表示安裝包含預編譯二進位制檔案的版本，避免從原始碼編譯的麻煩。


## A.3. PostgreSQL基本操作

本節介紹 **`PostgreSQL`** 的常用操作。掌握這些內容有助於理解 **`PostgresSaver`** 在資料庫中做了什麼，也方便日常排查問題。

### A.3.1. 連線PostgreSQL

#### A.3.1.1. 使用psql命令列工具

**`psql`** 是 **`PostgreSQL`** 自帶的命令列客戶端。

連線命令格式：

```bash
psql -h <主機> -p <埠> -U <使用者名稱> -d <資料庫名>
```

對應本附錄的連線資訊：

```bash
psql -h localhost -p 5432 -U langgraph_user -d langgraph_db
# 輸入密碼: 123456
```

連線成功後，終端提示符變為 `langgraph_db=>`，可以輸入 **`SQL`** 命令。

> **Docker 使用者**：如果主機上沒有安裝 **`psql`**，可以直接進入容器內執行：
> ```bash
> docker exec -it langgraph-postgres psql -U langgraph_user -d langgraph_db
> ```

常用 **`psql`** 元命令：

| 命令 | 說明 |
| ---- | ---- |
| **`\l`** | 列出所有資料庫 |
| **`\dt`** | 列出當前資料庫的所有表 |
| **`\d table_name`** | 檢視錶結構 |
| **`\q`** | 退出 **`psql`** |

#### A.3.1.2. 使用Python連線

在 **`Python`** 中使用 **`psycopg`** 連線：

```python
import psycopg

DB_URL = “postgresql://langgraph_user:123456@localhost:5432/langgraph_db?sslmode=disable”

conn = psycopg.connect(DB_URL)
cur = conn.cursor()

# 檢視 PostgreSQL 版本資訊
cur.execute(“SELECT version();”)
result = cur.fetchone()
print(f”PostgreSQL 版本：{result[0]}”)

cur.close()
conn.close()
```

**執行結果如下**

```
PostgreSQL 版本：PostgreSQL 16.x on x86_64-pc-linux-gnu, compiled by gcc ...
```

> **注意**：如果在 `pip install psycopg` 時沒有加 `[binary]` 字尾，可能會因為缺少編譯環境而報錯。遇到這種情況執行 `pip install psycopg[binary]` 即可。


### A.3.2. 建立資料庫和使用者

> **Docker 使用者請注意**：透過 **`docker run`** 的 **`-e`** 環境變數啟動容器時，資料庫和使用者已經自動建立並配置好許可權，**可以跳過本節**，直接閱讀 **A.3.3節**。

如果你是**手動安裝的 **`PostgreSQL`**，啟動時**不會**自動建立 **`langgraph_db`資料庫和 **`langgraph_user`** 使用者，需要手動建立。

#### A.3.2.1. 建立資料庫

首先用超級使用者 **`postgres`** 連線：

```bash
psql -h localhost -p 5432 -U postgres
```

然後建立資料庫：

```sql
CREATE DATABASE langgraph_db;
```

檢視是否建立成功：

```sql
\l
```

輸出中如果能找到 **`langgraph_db`** 條目，則說明建立成功。

#### A.3.2.2. 建立使用者並授權

在同一個 **`psql`** 會話中繼續執行：

```sql
-- 建立使用者
CREATE USER langgraph_user WITH PASSWORD '123456';

-- 賦予該使用者對 langgraph_db 的所有許可權
GRANT ALL PRIVILEGES ON DATABASE langgraph_db TO langgraph_user;
```

> **`PostgreSQL 15+`** 版本預設收緊了對 **`public`** 模式的許可權管理。如果後續 **`PostgresSaver`** 在建立表時報許可權錯誤，需要額外執行：
> ```sql
> \c langgraph_db
> GRANT ALL ON SCHEMA public TO langgraph_user;
> ```

退出 **`psql`**，用新使用者測試連線：

```bash
psql -h localhost -p 5432 -U langgraph_user -d langgraph_db
# 輸入密碼: 123456
```

如果能成功連線，說明使用者和資料庫配置正確。


### A.3.3. 基本CRUD操作

瞭解基本的 **`SQL`** 增刪改查有助於檢視和理解 **`PostgresSaver`** 內部的資料儲存。

#### A.3.3.1. 建立表

```sql
CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

* **`SERIAL PRIMARY KEY`**：自增主鍵，**`PostgreSQL`** 會自動為新插入的行分配唯一的 **`id`**；
* **`TEXT`**：變長文字型別，適合儲存聊天訊息內容；
* **`TIMESTAMP DEFAULT CURRENT_TIMESTAMP`**：時間戳型別，預設為插入時的當前時間。

#### A.3.3.2. 插入資料

```sql
INSERT INTO messages (thread_id, role, content)
VALUES ('chapter_6_6.2.4', 'user', '你好，我是老王');

INSERT INTO messages (thread_id, role, content)
VALUES ('chapter_6_6.2.4', 'assistant', '老王你好！有什麼可以幫你的？');
```

#### A.3.3.3. 查詢資料

```sql
-- 查詢所有記錄
SELECT * FROM messages;

-- 按 thread_id 篩選（最常用，對應 LangGraph 中的 thread）
SELECT * FROM messages WHERE thread_id = 'chapter_6_6.2.4';

-- 按時間排序
SELECT * FROM messages WHERE thread_id = 'chapter_6_6.2.4' ORDER BY created_at;
```

#### A.3.3.4. 更新和刪除資料

```sql
-- 更新某條記錄的內容
UPDATE messages SET content = '你好，我是老王，今年30歲。'
WHERE id = 1;

-- 刪除某條記錄
DELETE FROM messages WHERE id = 2;

-- 刪除整個表（注意：操作不可逆）
DROP TABLE IF EXISTS messages;
```


### A.3.4. 檢視PostgresSaver建立的表結構

這是整個附錄中最實用的部分——**連線回 6.2.4節**，看看 **`checkpointer.setup()`** 在 **`PostgreSQL`** 中到底建立了什麼。

#### A.3.4.1. 執行setup()後檢視錶

首先執行一次 **6.2.4節** 的程式碼（確保 **`setup()`** 已執行），然後在 **`psql`** 中檢視：

```sql
\c langgraph_db
\dt
```

**執行結果如下**

```
             List of relations
 Schema |        Name           | Type  |     Owner
--------+-----------------------+-------+----------------
 public | checkpoint_blobs      | 資料表 | langgraph_user
 public | checkpoint_migrations | 資料表 | langgraph_user
 public | checkpoint_writes     | 資料表 | langgraph_user
 public | checkpoints           | 資料表 | langgraph_user
```

可以看到 **`setup()`** 在資料庫中建立了四張表：

| 表名 | 用途 |
| ---- | ---- |
| **`checkpoints`** | 儲存完整的檢查點快照（狀態、後設資料等） |
| **`checkpoint_writes`** | 儲存每個檢查點對應的通道寫入記錄 |
| **`checkpoint_blobs`** | 儲存大型二進位制資料（如圖片、檔案等，如果狀態中包含的話） |
| **`checkpoint_migrations`** | 記錄資料庫遷移版本，**`LangGraph`** 內部使用，用於管理表結構變更 |

#### A.3.4.2. 檢查點表結構說明

使用 **`\d`** 命令檢視每張表的實際結構。

**（1）checkpoints 表**

```sql
\d checkpoints
```

```
         欄位         | 型別  |  可空的  |    預設
----------------------+-------+----------+-------------
 thread_id            | text  | not null |
 checkpoint_ns        | text  | not null | ''::text
 checkpoint_id        | text  | not null |
 parent_checkpoint_id | text  |          |
 type                 | text  |          |
 checkpoint           | jsonb | not null |
 metadata             | jsonb | not null | '{}'::jsonb
索引：
    "checkpoints_pkey" PRIMARY KEY, btree (thread_id, checkpoint_ns, checkpoint_id)
    "checkpoints_thread_id_idx" btree (thread_id)
```

**關鍵欄位說明**：

| 欄位 | 型別 | 說明 |
| ---- | ---- | ---- |
| **`thread_id`** | **`text`** | 執行緒ID，對應 **`config`** 中的 **`thread_id`**，用於區分不同對話 |
| **`checkpoint_ns`** | **`text`** | 檢查點名稱空間，預設空字串，用於子圖等場景隔離不同層級的檢查點 |
| **`checkpoint_id`** | **`text`** | 檢查點唯一ID，由 **`LangGraph`** 內部生成 |
| **`parent_checkpoint_id`** | **`text`** | 父檢查點ID，構建檢查點鏈，用於 **`Time Travel`** 回退 |
| **`type`** | **`text`** | 檢查點型別 |
| **`checkpoint`** | **`jsonb`** | 檢查點核心資料（狀態快照），以 **`JSON`** 格式儲存 |
| **`metadata`** | **`jsonb`** | 檢查點後設資料（建立時間、來源、步驟序號等），預設為 `'{}'::jsonb` |

* 主鍵為 **(thread_id, checkpoint_ns, checkpoint_id)** 聯合主鍵。
* 另有 **`thread_id`** 單列索引，加速按執行緒篩選查詢。

**（2）checkpoint_writes 表**

```sql
\d checkpoint_writes
```

```
     欄位      |  型別   |  可空的  |   預設
---------------+---------+----------+----------
 thread_id     | text    | not null |
 checkpoint_ns | text    | not null | ''::text
 checkpoint_id | text    | not null |
 task_id       | text    | not null |
 idx           | integer | not null |
 channel       | text    | not null |
 type          | text    |          |
 blob          | bytea   | not null |
 task_path     | text    | not null | ''::text
索引：
    "checkpoint_writes_pkey" PRIMARY KEY, btree (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
    "checkpoint_writes_thread_id_idx" btree (thread_id)
```

**關鍵欄位說明**：

| 欄位 | 型別 | 說明 |
| ---- | ---- | ---- |
| **`thread_id`** | **`text`** | 執行緒ID |
| **`checkpoint_ns`** | **`text`** | 名稱空間，與 **`checkpoints`** 表對應 |
| **`checkpoint_id`** | **`text`** | 所屬檢查點ID |
| **`task_id`** | **`text`** | 產生寫入的節點任務ID |
| **`idx`** | **`integer`** | 寫入順序索引 |
| **`channel`** | **`text`** | 寫入的目標通道名（如 **`messages`**、**`__pregel_tasks`**） |
| **`type`** | **`text`** | 寫入資料型別 |
| **`blob`** | **`bytea`** | 寫入的二進位制資料 |
| **`task_path`** | **`text`** | 任務路徑，用於追蹤節點在子圖中的層級關係 |

* 主鍵為 **(thread_id, checkpoint_ns, checkpoint_id, task_id, idx)** 聯合主鍵，確保同一任務下的寫入順序唯一。

**（3）checkpoint_blobs 表**

```sql
\d checkpoint_blobs
```

```
     欄位      | 型別  |  可空的  |   預設
---------------+-------+----------+----------
 thread_id     | text  | not null |
 checkpoint_ns | text  | not null | ''::text
 channel       | text  | not null |
 version       | text  | not null |
 type          | text  | not null |
 blob          | bytea |          |
索引：
    "checkpoint_blobs_pkey" PRIMARY KEY, btree (thread_id, checkpoint_ns, channel, version)
    "checkpoint_blobs_thread_id_idx" btree (thread_id)
```

**關鍵欄位說明**：

| 欄位 | 型別 | 說明 |
| ---- | ---- | ---- |
| **`thread_id`** | **`text`** | 執行緒ID |
| **`checkpoint_ns`** | **`text`** | 名稱空間 |
| **`channel`** | **`text`** | 通道名 |
| **`version`** | **`text`** | 資料版本標識，同一通道可以有多個版本 |
| **`type`** | **`text`** | 資料型別 |
| **`blob`** | **`bytea`** | 二進位制資料本體 |

* 主鍵為 **(thread_id, checkpoint_ns, channel, version)** 聯合主鍵。
* 與 **`checkpoint_writes`** 不同，**`checkpoint_blobs`** 以 **(channel, version)** 維度管理資料版本，不直接關聯某個具體的 **`checkpoint_id`**，允許多個檢查點共享同一通道的大型二進位制資料。

**（4）checkpoint_migrations 表**

```sql
\d checkpoint_migrations
```

```
 欄位 |  型別   |  可空的  | 預設
------+---------+----------+------
 v    | integer | not null |
索引：
    "checkpoint_migrations_pkey" PRIMARY KEY, btree (v)
```

**關鍵欄位說明**：

| 欄位 | 型別 | 說明 |
| ---- | ---- | ---- |
| **`v`** | **`integer`** | 當前資料庫遷移版本號 |

* 單列主鍵，僅一條記錄，**`setup()`** 執行時自動檢查並更新。
* 該表由 **`LangGraph`** 內部管理，使用者無需手動操作。未來 **`LangGraph`** 版本升級時，若表結構有變更，**`setup()`** 會根據此版本號自動執行對應的遷移 **`SQL`**。

> **四張表的關係**：
> * **`checkpoints`** 儲存每次 **`graph.invoke()`** 產生的檢查點快照；
> * **`checkpoint_writes`** 儲存每個檢查點下各節點任務的通道寫入記錄（一條檢查點通常對應多條寫入）；
> * **`checkpoint_blobs`** 儲存通道級別的大型二進位制資料，以 **(thread_id, checkpoint_ns, channel, version)** 為維度，可跨檢查點複用；
> * **`checkpoint_migrations`** 僅用於資料庫表結構版本管理。
>
> **`LangGraph`** 透過 **`thread_id`** + **`checkpoint_ns`** + **`checkpoint_id`** 聯合定位和恢復狀態。

#### A.3.4.3. 寫入檢查點資料查詢

執行 **6.2.4節** 的示例程式碼後，可以直接在資料庫中檢視寫入的資料：

```sql
SET client_encoding = 'UTF8';
-- 檢視指定執行緒的檢查點數量
SELECT thread_id, count(*)
FROM checkpoints
WHERE thread_id = 'chapter03-02'
GROUP BY thread_id;

-- 檢視所有檢查點的基本資訊（按建立時間排序）
SELECT checkpoint_id, parent_checkpoint_id, checkpoint_ns, metadata
FROM checkpoints
WHERE thread_id = 'chapter03-02'
ORDER BY metadata;

-- 檢視最新檢查點的訊息通道寫入資料
SELECT c.checkpoint_id, c.checkpoint_ns, cw.channel, cw.task_id, cw.type
FROM checkpoints c
JOIN checkpoint_writes cw
  ON c.thread_id = cw.thread_id
 AND c.checkpoint_ns = cw.checkpoint_ns
 AND c.checkpoint_id = cw.checkpoint_id
WHERE c.thread_id = 'chapter03-02'
  AND cw.channel = 'messages'
ORDER BY cw.idx;

-- 檢視最新檢查點的完整狀態 JSON
SELECT checkpoint_id, checkpoint
FROM checkpoints
WHERE thread_id = 'chapter03-02'
ORDER BY metadata DESC
LIMIT 1;

```

透過這些查詢，可以直觀地理解 **`PostgresSaver`** 是如何將 **`LangGraph`** 的檢查點資料持久化到 **`PostgreSQL`** 中的。

> **Windows 終端編碼問題**：
> 在中文 **`Windows`** 的 **`CMD`** 或 **`PowerShell`** 中使用 **`psql`** 查詢 **`checkpoint`**（**`jsonb`**）欄位時，如果資料中包含 emoji 等 4 位元組 **`UTF-8`** 字元，可能會報錯：
>
> ```
> 錯誤:  編碼"UTF8"的字元0x0xf0 0x9f 0xa4 0x94在編碼"GBK"沒有相對應值
> ```
> 這是因為 **`Windows`** 終端預設編碼為 **`GBK`**，無法處理 4 位元組 **`UTF-8`** 字元。解決方案：
> ```sql
> -- 查詢前先切換客戶端編碼
> SET client_encoding = 'UTF8';
> ```
> 或在 **`PowerShell`** 中先執行 **`chcp 65001`** 切換到 **`UTF-8`** 編碼，再啟動 **`psql`**。

#### 補充說明

* **`setup()`** 是冪等的——多次呼叫不會重複建立表，也不會清空已有資料；
* 實際專案中，建議將 **`setup()`** 作為獨立的資料庫初始化/遷移步驟執行，而不是每次啟動應用時都呼叫（這也是 **6.2.4節** 程式碼註釋中提到的建議）；
* 如果需要主動清理某個執行緒的檢查點資料，可以使用 **`checkpointer.delete_thread(thread_id)`** 方法，或者從資料庫層面刪除對應記錄；
* 關於連線池：如果需要在生產環境中處理高併發請求，建議使用 **`psycopg_pool`** 提供的連線池功能，而不是每次建立新連線。

