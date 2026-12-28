# CompanyPolicyRAG · 企业制度智能问答 + 合规审核 + MCP 工具调度

同一个代码库里装了三个子系统，共用一套 RAG 底座：

| | 系统一：企业制度智能问答 | 系统二：合规审核多 Agent 平台 | 系统三：MCP 工具调度 Agent |
|---|---|---|---|
| 输入 | 员工的一句话问题 | 一张待审的单据 | 一句话混合需求，例如「帮我请下周三的年假」 |
| 输出 | 一段可读的答案 | 一个可执行的决定 + 可追溯的依据 | 若干次工具调用，最终落到一次办事结果 |
| 核心 | 三级分流（FAQ → 混合检索 → 生成） | LangGraph 编排 + 确定性规则引擎 | function calling 多轮调度 + MCP 工具层 |
| 代码 | `rag_qa/` `mysql_qa/` `rag_api.py` | `audit_agent/` | `mcp_agent/` |
| 依赖 | Milvus + MySQL + Redis + BGE + LLM | 可零依赖运行（纯规则 + 本地条款检索） | 可零依赖运行（SQLite + 规则引擎），可选接 LLM |

问答解决「制度写了什么」，审核解决「这张单子合不合规」。后者是在前者之上长出来的，但两者对确定性的要求完全不同——这也是第二套系统存在的理由。

第三个子系统 `mcp_agent/` 不重复造能力：它把前两个系统的能力封装成 9 个 MCP 工具，交给模型按需调度。「帮我请下周三的年假」这种既要查制度、又要查余额、还要落单的混合需求，固定流程图接不住。

三者之间不是并列关系：问答与审核提供「确定答案」，MCP 层负责把答案串成一次办事流程。审核规则只实现一次，三个入口共用。

## 演示视频

**系统二 · 审核平台**（69 秒）

[▶ 从一张报销单到一份审核报告](docs/demo_policy_audit.mp4)

覆盖完整链路：场景选择 → 7 个节点依次执行 → 风险分裁决 → 人工复核中断与恢复 → 结构化报告。
无需 Milvus、无需大模型即可复现（`AUDIT_LLM=0` `AUDIT_VECTOR=0` 的零依赖模式）。

**系统三 · MCP 工具调度**（67 秒）

[▶ 一句话触发四次工具调用](docs/demo_mcp_agent.mp4)

覆盖：9 个工具清单 → 模型自己排调用顺序 → 两个只读工具取数与查余额 → 写操作挂起等人工批准 → 落库返回单号 → 换一个问法走另一条工具链。
离线 planner 模式录制，无需 API key。

---

# 一、企业制度智能问答系统

## 1.1 它解决什么问题

制度和员工之间隔着一层人。请假怎么算、报销要哪些材料、密码多久换一次，这类问题每天被重复问，答的人累、问的人等。

知识源是三份制度加一份手册：

| 文档 | 覆盖内容 |
|---|---|
| 员工手册.md | 考勤作息、假期、薪酬福利、行为规范 |
| 费用报销管理制度.md | 差旅、招待、补贴、票据、审批层级 |
| 考勤管理制度.md | 迟到早退、补卡、请假、加班 |
| IT与信息安全规范.md | 账号密码、终端、数据外传、变更、开源协议 |

外加 `policy_faq.csv` 里 65 条高频问答。

## 1.2 架构：先便宜、再贵

```mermaid
flowchart TD
    U[用户提问] --> FE[前端 static/index.html]
    FE --> WS[WebSocket /api/stream]

    WS --> G{问候语检测}
    G -- 命中 --> GREET[直接返回]
    G -- 未命中 --> CLS[BERT 意图分类<br/>bert-company-query-classifier]

    CLS -- 通用知识 --> DIRECT[直接调 DeepSeek<br/>不检索]
    CLS -- 专业咨询 --> FAQ[jieba + BM25 + Softmax]

    FAQ --> TH{相似度 >= 0.85?}
    TH -- 命中 --> ANS[返回标准答案<br/>65 条制度 FAQ]
    TH -- 未命中 --> SEL

    subgraph RAG[检索增强层]
        SEL[四策略路由] --> S1[直接检索]
        SEL --> S2[回溯改写]
        SEL --> S3[子查询拆解]
        SEL --> S4[HyDE]
        S1 & S2 & S3 & S4 --> EMB[BGE-M3 编码<br/>dense + sparse]
        EMB --> MIL[Milvus hybrid_search<br/>WeightedRanker 1.0 : 0.7]
        MIL --> RER[父子块回填<br/>300 字子块 / 1200 字父块]
        RER -->|父块 > 3| RK[BGE-Reranker 精排]
    end

    RK --> P[拼装 Prompt<br/>检索结果 + 最近 5 轮对话]
    P --> LLM[DeepSeek 流式生成]
    LLM --> OUT[逐 token 返回]
    OUT --> MEM[(MySQL 会话记忆<br/>Redis 缓存 TTL 180s)]
```

绝大多数流量止步在 FAQ 层，只有真正需要跨段落推理的问题才走到 LLM——这是延迟和成本能压下来的关键。

## 1.3 关键设计取舍

这一节是重点，也是面试最常被追问的地方。

### 为什么用父子块，而不是固定长度切分

制度条款经常跨段。子块切 300 字能保证检索精度，但检索到的子块往往缺上下文。

做法：父块 1200 字、子块 300 字、重叠 50 字；写 Milvus 时把整段父块正文塞进子块的 `parent_content`。命中子块后按 `parent_id` 去重、回填父块。

代价是存储放大（每个子块都带一份父块全文），收益是召回内容的完整性——一个**用存储换生成质量**的显式取舍。

### 为什么稠密 + 稀疏双路，而不是只做向量检索

纯向量检索对专有名词、缩写、条款编号很不敏感。

做法：BGE-M3 一次前向同时产出 dense 与 sparse，Milvus 里写两个字段、建两个索引（标量 `IVF_FLAT nlist=128 / IP`，稀疏 `SPARSE_INVERTED_INDEX`），检索时两路各取 `nprobe=10`，用 `WeightedRanker(1.0, 0.7)` 融合后取 top-6。

稠密权重给到 1.0 的原因：中文问句的表达变体太多，语义召回比字面匹配更重要；稀疏那一路主要用来兜住条款编号和专有名词。

### 为什么精排要加条件

召回阶段看的是 query 和 chunk 的独立性，精排看的是两者的**交互**，准得多但慢得多。

所以只在回填后父块**超过 3 个**时才触发 `bge-reranker-large`，否则直接返回。多数问题在这一步零开销。

### 为什么要做多策略查询改写

口语化问题是 RAG 掉点最多的地方。四种策略由 LLM 在 `strategy_selector` 里判定：

| 策略 | 适用 | 做法 |
|---|---|---|
| 直接检索 | 问题本身清晰 | 原样检索 |
| 回溯改写 | 多轮对话里的指代（"那它呢"） | 结合历史补全成独立问题 |
| 子查询拆解 | 一句话问了两件事 | 拆成多个子问题分别检索 |
| HyDE | 问题太短、太抽象 | 先生成假设答案再检索 |

失败时统一降级为「直接检索」——改写本身不能成为新的故障点。

### 为什么用 BERT 做意图分类，而不是让 LLM 判断

LLM 判断一次要几百毫秒到几秒，而这是**每个请求都要走的前置判断**。

做法：用 `policy_generic_500.json`（500 条通用 / 专业标注数据，另有 1830 条扩充集）微调 `bert-base-chinese` 二分类，`max_length=128`，本地推理毫秒级。

代价也要说清楚：合成数据的分布比真实流量单一，留出集指标会明显偏好，所以这个模型只承担"要不要检索"的分流，不承担任何业务判断。

## 1.4 接口

由 `rag_api.py` 提供，`uvicorn rag_api:app --port 8000` 启动。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面（`static/index.html`） |
| POST | `/api/create_session` | 创建会话 |
| POST | `/api/query` | 同步问答（只走 FAQ 层，未命中返回 `is_streaming=true`） |
| WS | `/api/stream` | 完整链路流式问答 |
| GET | `/api/history/{session_id}` | 拉历史（最近 5 轮） |
| DELETE | `/api/history/{session_id}` | 清历史 |
| GET | `/api/sources` | 可选制度范围 |
| GET | `/health` | 健康检查 |

---

# 二、合规审核多 Agent 平台

把「查制度」升级成「按制度判单据」。

只新增 `audit_agent/` 一个包：**一个 7 节点的 LangGraph 审核图 + 一套 19 条可执行规则的确定性引擎**。单据进来后输出的是「结论 + 违规明细 + 制度依据 + 整改建议」，而不是一段话。

## 2.1 为什么问答系统干不了这件事

两者要求根本不同：

| | 制度问答 | 单据审核 |
|---|---|---|
| 输入 | 自然语言问题 | 半结构化单据（金额、日期、城市、审批节点） |
| 输出 | 一段可读的答案 | 一个可执行的决定（通过 / 人工复核 / 驳回） |
| 要求 | 说得对 | **同输入必须同结论**，且能追溯到条款 |

第二列要求的是确定性，而 LLM 天然给不了确定性。这是本项目所有设计的起点。

## 2.2 架构

```mermaid
flowchart TB
    IN[单据文本] --> S[supervisor_router<br/>场景判定]
    S --> P[parse_document<br/>LLM 结构化抽取 + 正则兜底]
    P --> R[retrieve_clauses<br/>按场景 source_filter 检索条款]

    R -->|Send 按 SceneSpec.dimensions 扇出| D1[judge_dimension<br/>amount]
    R --> D2[judge_dimension<br/>timeliness]
    R --> D3[judge_dimension<br/>invoice]
    R --> D4[judge_dimension<br/>approval]

    D1 & D2 & D3 & D4 --> A[assess_and_decide<br/>规则引擎汇总 → 风险分 → 决定]

    A -->|pass| G[generate_report]
    A -->|manual_review / reject| H[human_review<br/>interrupt 挂起]
    H -->|Command resume| G

    G --> OUT[结论 + 违规明细 + 条款依据 + 整改建议]
```

三个场景的维度数不同（报销 4 维、考勤 3 维、IT 2 维），所以扇出分支数不是写死的，而是由 `SceneSpec.dimensions` 决定——新增场景只需注册规则集与维度，不改图结构。

## 2.3 关键设计取舍

### 为什么是「规则引擎 + LLM」而不是纯 LLM 判定

纯 LLM 判单据有三个绕不过去的问题：同一张单跑两次结论可能不一样、改一条制度要重新调 prompt、出了问题无法向审计解释。

所以做了明确分工：

| 谁 | 负责什么 | 为什么 |
|---|---|---|
| 规则引擎（纯 Python） | 金额上限、时限、票据要素、审批层级、密码策略等**硬约束** | 确定性、可复现、改制度只改一条规则 |
| LLM | 语义补充：事由与发票内容是否相符、是否拆分报销规避额度 | 这类事只能靠语义理解 |

裁决逻辑固化在 `assess_violations` 里，不经过模型：

```
SEVERITY_WEIGHT = {high: 40, medium: 20, low: 10}
risk_score = min(100, Σ 违规权重)

high 存在 或 risk_score >= 60  → reject
medium 存在 或 risk_score >= 20 → manual_review
其余                            → pass
```

LLM 在这里唯一的产物是 `extra_findings`，会被转换成 `LLM-{DIM}-{NN}` 编号的软性发现，参与打分但不能单独决定放行。

### 规则怎么组织

19 条规则分布在 6 个判定维度上：

| 场景 | 规则数 | 维度 |
|---|---|---|
| 费用报销 | 9（EXP-AMT-01~04 / EXP-TIME-01 / EXP-INV-01 / EXP-APP-01~02 / EXP-BAN-01） | amount · timeliness · invoice · approval |
| 考勤异常 | 4（ATT-TIME-01~03 / ATT-APP-01） | attendance · timeliness · approval |
| IT 权限 | 6（IT-SEC-01~05 / IT-APP-01） | security · approval |

规则是 `dataclass(frozen=True)`，一条长这样：

```python
Rule(
    rule_id="EXP-AMT-01",
    dimension="amount",
    severity="high",
    basis="《费用报销管理制度》第三章 第七条",   # 条款出处，直接进报告
    checker=check_hotel_price,                  # (fields) -> list[dict]
)
```

阈值全部可查、不藏在 prompt 里，例如：一线 4 城住宿 500/晚、二线 30 城 400/晚、其他 300/晚；招待费人均分 100/200/300 三档且单次超 1000 需事前申请；差旅结束 7 个工作日内报销、跨年可延至次年 1/15；迟到 30/60/120 分钟分级，单次超 120 记旷工半天。

`checker` 只接收解析后的字段、返回违规列表，不碰 LLM、不碰数据库，可以单独跑单测——这是规则引擎和模型解耦的实际收益。

### Send 扇出的一个坑：payload 不能传全量 state

`dispatch_dimensions` 里每个分支只传 4 个键：

```python
Send("judge_dimension", {
    "scene": state["scene"],
    "active_dimension": dim,
    "document_fields": state["document_fields"],
    "relevant_clauses": state["relevant_clauses"],
})
```

原因是 `dimension_results` / `violations` / `trace` 三个字段用了 `Annotated[list, operator.add]` 做归约。如果把全量 state 塞进 Send，并行分支会把彼此的中间列表一起带过来，归约后出现重复违规、风险分翻倍。只传分支真正需要的东西，归约才是干净的。

### 为什么人工复核用 interrupt，而不是「再调一次接口」

高风险单据要挂起等人。朴素做法是存一份中间结果、人处理完再重新走一遍流程，等于每次都重跑 7 个节点。

这里用 `interrupt()` + `Command(resume=...)`，配合 `MemorySaver` 按 `thread_id` 保存现场：复核人只提交意见，图从挂起点继续，前序节点的解析结果和检索结果都还在。

代价写在「已知限制」里：`MemorySaver` 是进程内存储，重启即丢。

### 检索为什么做成可插拔

审核链路对检索的依赖比问答弱——大不了降级成本地条款匹配，但不能因此整条链路不可用。

`retrieval.search_clauses()` 是唯一入口，用一个环境变量切换：

- `AUDIT_VECTOR=1` → 复用问答层的 `VectorStore.hybrid_search_with_rerank()`，用 `source_filter` 把范围限定在当前场景的制度文档
- 否则 / 向量库异常 → 本地降级：把制度 Markdown 按 `##` 章节、`###` 条款切分（`lru_cache(8)` 缓存），用中文 bigram 打分，`score = |Q∩C| / sqrt(|Q|)`

这个分数没有 IDF、没有长度归一，粗暴但够用，换来的是「没有 Milvus 也能演示和回归测试」。

### 降级与兜底清单

- LLM 不可用 → `AUDIT_LLM=0` 走纯正则解析，链路仍能跑通
- 向量库不可用 → 自动降级本地条款检索
- 解析置信度低 → 标记缺失字段，报告里列出来让人看
- 高风险 → 强制人工复核，不自动放行

---

# 三、MCP 工具调度 Agent

前两个系统各有一条固定链路：问题进来走检索，单据进来走审核图。链路本身没问题，问题是它只覆盖「查」和「判」。

## 3.1 它解决什么问题

「帮我请下周三的年假」一句话里有三件事：请假制度怎么算、这个人还剩几天年假、申请单怎么落库。用流程图表达这种组合，要么把所有分支连成一张没人维护的网，要么漏连一条就出错。

这一层换的做法是：把前两个系统的能力封装成 9 个工具，交给模型按需调用。制度检索、FAQ 匹配、员工档案、假期余额、差旅标准、单据审核在系统一、二里都已经存在，这里不重复实现判定逻辑，只换调用方式。

唯一需要注意的是规则不能有两份。`audit_document` 直接调度 `audit_agent` 的规则引擎——`parse_document → judge_dimension → assess_and_decide` 这三个函数本来就是审核图的节点，本身不依赖 langgraph，也不依赖 Milvus 与模型。19 条规则只有一份实现，Streamlit 演示页、FastAPI 接口、MCP 工具三个入口共用。工具侧只补了一层「自由文本 → 标准单据字段」的抽取，把「住宿 620 元一晚，杭州」这类口语描述翻译成 `住宿单价: 620`、`出差城市: 杭州`，判定仍全部交给引擎。

说清楚：这不是第三个 demo。前两个系统产出的价值是「有确定答案」，这一层产出的价值是「把确定答案串成一次办事流程」。工具没变，新的是调度。

## 3.2 架构

```mermaid
flowchart TD
    FE[React 控制台<br/>Vite :5174] --SSE--> API[FastAPI 网关 :8018]
    API --> P[Planner<br/>多轮 function calling 循环]
    P --> R[ToolRunner<br/>读写分流]
    R --写操作--> A[approval_required<br/>挂起等 POST /api/approve]
    A --确认放行--> R
    R -- "MCP_TRANSPORT" --> E{执行层}
    E -- "inproc" --> T[9 个工具<br/>tools.call_tool]
    E -- "stdio / http" --> C[MCP Client<br/>ClientSession 长期会话]
    C --> S[MCP Server :8019<br/>stdio 子进程 / streamable-http]
    S --> T
    T --> DB[(SQLite data/hr.db<br/>员工 / 余额 / 申请单 / 差旅标准)]
    T --> K[4 份制度 + 65 条 FAQ<br/>只读引用]

    X[外部 MCP 客户端] -- "stdio / streamable-http" --> S
```

- **两条 planner 路径**。有 `DEEPSEEK_API_KEY` 走 `LLMPlanner`：DeepSeek function calling，最多 6 轮，同一轮返回的多个工具用 `asyncio.gather` 并发执行；没有 key 走 `OfflinePlanner`：关键词规则直接排出工具序列。LLM 抛异常时也降级到离线 planner，前端会先收到一条 `error` 说明原因，不会白屏。
- **写操作先挂起**。`submit_request` / `cancel_request` 在执行前发 `approval_required` 事件，然后 `await` 一个 `asyncio.Event`，最长等 300 秒。用户点了同意才真正落库；超时或拒绝都返回结构化的 `tool_result`，模型读得到失败原因。
- **三条传输，一份工具注册表**。`MCP_TRANSPORT` 决定工具调用走哪条链路：`inproc`（默认，进程内直调 `tools.call_tool`）、`stdio`（`stdio_client` 起 `python -m mcp_agent.mcp_server` 子进程）、`http`（连 `127.0.0.1:8019/mcp`）。后两条走真实 MCP 协议，`ClientSession` 建一条长期会话复用连接，不是每次调用起一个进程。三条路径共用同一份 `tools.TOOL_SPECS` 与 `tools.call_tool`，`mcp_server.py` 只是把同一批函数再包一层协议——换传输不改工具实现，MCP 侧、`/api/tools`、function calling 三处描述也不会漂移。
- **MCP 挂了就降级**。建连或调用抛异常时执行层切到 `inproc`，把原因塞进一条 `status` 事件推给前端，请求本身照常返回，不会 500。降级只发生一次，之后的调用都走进程内。
- **SSE 带心跳**。planner 在独立 task 里跑，主协程每 15 秒补一条 `: ping` 注释行，等人工确认的那几分钟里连接不会被代理判成空闲。

## 3.3 9 个工具

| 工具 | 类型 | 参数 | 作用 |
|---|---|---|---|
| `search_policy` | 读 | query, top_k | 4 份制度里检索条款，返回条款号与原文片段 |
| `search_faq` | 读 | query, top_k | 65 条 FAQ 模糊匹配，给标准答案 |
| `get_employee` | 读 | keyword | 按工号或姓名查档案 |
| `get_leave_balance` | 读 | employee_id | 年假、病假、调休余额 |
| `query_expense_limit` | 读 | city_tier, category | 城市分档的住宿、餐补、交通、招待上限 |
| `list_requests` | 读 | employee_id, status | 列申请单及状态 |
| `audit_document` | 读 | text, scene | 复用审核平台 19 条规则，出风险分、处理决定与命中明细 |
| `submit_request` | **写** | employee_id, request_type, payload | 提交申请单 |
| `cancel_request` | **写** | request_id | 撤销申请单 |

返回结构统一：`summary` 是给模型看的一句话结论，`data` 是给前端渲染的明细。失败不抛栈，抛 `ToolError(code, message, hint)`，由 planner 转成 `{"ok": false, "error", "message", "hint"}` 回填——`hint` 是写给模型看的纠正建议，例如「先用 get_employee 查到工号」。

另外暴露 4 个 MCP resource，返回制度全文，供客户端按需读取而不是一次塞进 prompt：

| URI | 内容 |
|---|---|
| `policy://handbook` | 员工手册 V3.2 全文 |
| `policy://expense` | 费用报销管理制度 V2.8 全文 |
| `policy://attendance` | 考勤管理制度全文 |
| `policy://it` | IT 与信息安全规范全文 |

## 3.4 关键设计取舍

### 工具描述里写「不适用」和「该用哪个代替」

function calling 的准确率基本等于描述边界的清晰度。所以每个工具的 `description` 都写三段：适用场景、不适用场景、返回什么。

`get_employee` 里写着「同名员工返回结果可能不唯一；查不到时不要臆造工号，应如实告知并请用户提供工号」。`submit_request` 里写着「执行前系统会弹出人工确认……因此调用本工具时不要反复重试」——这不是客气话，是模型一旦以为调用失败就会连点三次，产生三张单。

这类描述写代码时想不出来，是做出来跑起来之后一条条攒的。

### 写操作必须人工确认，而不是靠 prompt 约束

prompt 里写「提交前请确认」只能降低概率，挡不住必然发生的那一次。所以确认做在业务层：`ToolRunner.call` 执行前判断 `name in config.WRITE_TOOLS`，命中就发 `approval_required` 并挂起，由 `POST /api/approve` 唤醒。

页面上展示的是 `tools.preview_write` 生成的中文预览——「将提交：张三（E1001） 年假申请（2026-12-30 至 2026-12-30，共 1 天）；年假余额 5 → 4 天」——人看到的是业务结果，不是一堆 JSON 参数。

### 双 Planner：LLM 与离线规则并存

只做 LLM 路径的问题是：任何人 clone 下来都得先申请一个 key 才能看到效果，演示就依赖别人给 key。

所以 `OfflinePlanner` 是一等公民，不是兜底脚本：它把消息归到 10 类意图（请假、撤销、审核、差旅标准、余额、申请单、制度、FAQ、档案、出差）加一路兜底，每类排一条固定的工具序列，再拼一段自然语言结论。`/api/health` 返回 `planner` 字段标注当前模式，前端顶栏显示 `LLM` 或 `离线`，用户知道自己看的是哪条路径。

### 工具间依赖写进描述，不写进 prompt

「请假要先查档案、再查余额、再提交」这条规则如果只写在 system prompt 里，离线路径就享受不到——离线路径根本不读 prompt。

所以依赖写在工具自己的「调用前建议」里：请假链路 `get_employee → get_leave_balance → submit_request`，报销链路 `audit_document → query_expense_limit → submit_request`。离线 planner 的 handler 按同样顺序写，LLM 读描述也能推出同样顺序，两条路径的轨迹一致，对照才有意义。

### 工具默认进程内直调，MCP 作为可切换的传输层

进程内直调没有序列化、没有协议往返，出错时栈直接指到业务代码，调试成本最低。所以 `inproc` 是默认值，也是降级目标。

但 MCP 的价值不在「这条链路少走了几步」——它在于让外部客户端复用同一批工具：Claude Desktop 或别的 Agent 挂上 `mcp_server.py`，就能查制度、查余额、提交单据，不用再写一遍 HTTP 适配。所以两条路共用 `tools.TOOL_SPECS` 和 `tools.call_tool`：`mcp_server.py` 是薄封装，`mcp_client.py` 把 `CallToolResult` 转回 `{ok, summary, data}`，上层 planner 完全不区分结果是从哪条链路回来的。

代价是量过的（本机回环、单次工具执行、不含 LLM 推理；下面是多次调用的量级，不是严格基准测试）：

| 传输 | 单次耗时 | 说明 |
|---|---|---|
| `inproc` | 十几毫秒 | 直调，无编解码 |
| `stdio` | 十几到二十几毫秒 | 首次建连约 6 s，之后复用 |
| `http` | 约 80 毫秒 | 多一跳本机 HTTP |

三者同一量级，`stdio` 的稳态耗时和 `inproc` 接近，说明瓶颈不在协议本身；多花的是一次进程拉起和一层 JSON 编解码。默认 `inproc`、需要验证协议时才切 `stdio` / `http`，就是这个取舍的具体形状。

### 用 SQLite 而不是复用 MySQL / Milvus

这一层要验证的是「工具调度」，不是「检索质量」。挂上 Milvus 和 MySQL，验证成本从分钟级变成小时级，收益是零。

所以 `mcp_agent/data/hr.db` 一个文件装下全部业务数据：员工 8 条、假期余额 8 条、申请单 5 条、差旅标准 12 条，加上从制度 Markdown 切出来的条款块和 65 条 FAQ。`pip install -r mcp_agent/requirements-mcp.txt` 之后一条命令就能起，外部依赖为零，错误面也小。

### 审核规则只实现一次，失败时降级而不是报错

`audit_document` 不另写一套判定，直接调度 `audit_agent` 的节点函数。这样做的好处是规则改动只改一处：制度调整了处罚金额，Streamlit 演示页、网页接口和 MCP 工具同时生效，不会出现「演示说有风险、工具说没问题」这种自相矛盾。

代价是 `mcp_agent` 多了一个对 `audit_agent` 的导入依赖。所以加了降级：`import audit_agent` 失败时静默回退到早期的轻量实现，返回里用 `engine: "audit_agent" | "lightweight"` 标明实际用了哪个，接口不报错。这个字段不是装饰——线上排查时先看它，就知道结论来自哪套规则。

工具侧只补了一层要素抽取，把「住宿 620 元一晚，杭州，10 月 28 日提交」翻译成 `住宿单价: 620`、`出差城市: 杭州`、`提交日期: 2026-10-28`。判定逻辑一行都不在工具里。

## 3.5 接口与事件流

`python -m mcp_agent.api` 启动，默认 `127.0.0.1:8018`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | `{"ok": true, "planner": "llm", "transport": "stdio"}`；`planner` 取 `llm` / `offline`，`transport` 取 `inproc` / `stdio` / `http` |
| GET | `/api/tools` | 9 个工具的名称、描述、读写类型与参数表 |
| POST | `/api/chat` | `text/event-stream`，一次对话的完整事件流 |
| POST | `/api/approve` | `{session_id, call_id, approved, note}`，恢复挂起的写操作 |
| POST | `/api/reset` | 清空会话与历史 |

`/api/chat` 的 SSE 一共 7 种事件：

| 事件 | 载荷 | 用途 |
|---|---|---|
| `status` | `text` | 「正在思考…」这类进度提示 |
| `plan` | `text` | 本轮打算做什么、要调哪几个工具 |
| `tool_call` | `id` `name` `args` | 工具开始执行 |
| `tool_result` | `id` `ok` `summary` `data` `elapsed_ms` | 工具结果，失败也走这里 |
| `approval_required` | `id` `name` `args` `preview` | 写操作等待人确认 |
| `final` | `text` | 最终回答 |
| `error` | `message` | 降级、超时或未捕获异常 |

一次真实输出（请假链路，节选）：

```
data: {"type":"plan","text":"先查员工档案，再看年假余额，最后提交请假申请（写操作需你确认）"}
data: {"type":"tool_call","id":"c1","name":"get_employee","args":{"keyword":"E1001"}}
data: {"type":"tool_result","id":"c1","ok":true,"summary":"张三是销售部员工，工号 E1001，P6 高级销售经理"}
data: {"type":"approval_required","id":"c3","name":"submit_request","preview":"将提交：张三（E1001） 年假申请（2026-12-30 至 2026-12-30，共 1 天）；年假余额 5 → 4 天"}
```

事件流里没有「模型思考过程」这种东西：`plan` 是 planner 明说的计划，`tool_call` 是真实发生的调用，前端时间线能画成一串可核对的节点，而不是一段无法验证的推理文本。

## 3.6 已知限制

1. **MCP Python SDK 版本漂移快**。2.x 已把 `FastMCP` 改名为 `MCPServer`，API 不兼容，所以 `requirements-mcp.txt` 锁 `mcp[cli]==1.30.0`；换版本可能要改 `mcp_server.py` 的 import。
2. **离线 planner 是关键词规则**，覆盖 10 类意图，超出范围的问法给的是兜底话术（制度与 FAQ 各取一条）而不是真的推理；日期只认「明天 / 下周三 / 12月30日」这几种写法，其余落到默认值。
3. **会话记忆在内存里**。`SessionStore` 是进程内字典，服务重启即失效，多 worker 之间也不共享，没有做持久化。
4. **前端 SSE 断线不自动重连**。网络抖动后需要刷新页面，会话历史一起丢。
5. **业务数据是种子数据**。8 个员工、5 条历史申请、12 条差旅标准，用来验证链路，不代表真实 HR 系统规模。
6. **工具执行没有权限校验**。任何会话都能查任何员工、提交任何人的申请——真实系统要接 SSO 与数据权限。
7. **`stdio` 传输有冷启动成本**。首次建连要拉起 `python -m mcp_agent.mcp_server` 子进程并完成 SDK 握手，约 6 秒（建连超时设到 40 秒），这段时间的请求全部在等；连接建好后复用，稳态耗时回到十几毫秒。默认 `inproc` 不付这笔钱。
8. **`http` 传输要求 8019 上的 server 已经在跑**。忘了起不会报错，只会静默降级成 `inproc`，前端除了一条 `status` 提示之外没有别的信号——排查时先看 `/api/health` 的 `transport` 是不是你以为的那个。

---

# 四、目录结构

```
CompanyPolicyRAG/
├── rag_api.py                   # 问答服务入口：FastAPI + WebSocket
├── main.py                      # 问答 CLI：离线入库与交互问答
├── main_plus.py                 # IntegratedQASystem：三级分流编排
├── config.ini                   # 全部可调参数（模型 / 切分 / 检索 / 阈值）
├── requirements.txt             # 问答层依赖
├── requirements-demo.txt        # 审核 Demo 最小依赖
├── base/                        # 配置加载、日志、路径工具
│
├── mysql_qa/                    # L1+L2：FAQ 精确匹配层
│   ├── core_search.py           # jieba + BM25 + Softmax（阈值 0.85）
│   ├── utils/                   # mysql_client / redis_client / preprocess
│   └── data/policy_faq.csv      # 65 条制度 FAQ
│
├── rag_qa/                      # L3：RAG 主链路
│   ├── core/
│   │   ├── process_documents.py # 入库：解析 → 切分 → 向量化 → 写库
│   │   ├── vector_store.py      # Milvus 封装（双索引 + 混合检索 + 精排）
│   │   ├── rag_system.py        # 检索 + 生成编排
│   │   ├── strategy_selector.py # 四策略路由
│   │   ├── query_classifier.py  # BERT 意图分类
│   │   └── prompts.py           # 全部 Prompt 模板
│   ├── edu_document_loaders/    # 自研加载器（PDF/Word/PPT/图片，含 OCR）
│   ├── edu_text_spliter/        # 中文递归切分 + Markdown 标题切分
│   ├── rag_assessment/          # RAGAS 离线评估
│   │   └── policy_eval/         #   制度数据评测集、分数、可复现脚本
│   └── data/company_docs/       # 4 份制度 Markdown
│
├── audit_agent/                 # 系统二：审核平台（10 个模块，约 2600 行）
│   ├── graph.py                 # StateGraph 组装：7 节点 + Send 扇出 + 条件边
│   ├── state.py                 # AuditState：20 个字段，3 个用 operator.add 归约
│   ├── rules.py                 # 规则引擎：19 条规则 + 3 份 SceneSpec + 风险裁决
│   ├── nodes.py                 # 各节点实现：抽取 / 判定 / 裁决 / 复核 / 报告
│   ├── retrieval.py             # 可插拔检索适配层（向量 / 本地降级）
│   ├── prompts.py               # 抽取、判定、报告三套 Prompt
│   ├── webapp.py                # FastAPI 服务：SSE 流式 + 内联演示页
│   ├── demo.py                  # 命令行演示：2 条用例，含 interrupt 恢复
│   ├── streamlit_app.py         # Streamlit 交互演示（零外部依赖）
│   └── web/                     # 可选前端：React 18 + antd 5 + Vite + TS
│
├── mcp_agent/                   # 系统三：MCP 工具调度 Agent（8 个模块 + React 控制台）
│   ├── planner.py               # 双 planner：function calling 循环 / 离线规则 + 审批挂起
│   ├── tools.py                 # 9 个工具实现 + TOOL_SPECS（描述的唯一来源）
│   ├── store.py                 # SQLite 数据层：员工 / 余额 / 申请单 / 差旅标准 / 条款 / FAQ
│   ├── mcp_server.py            # FastMCP 服务：9 tools + 4 resources，stdio / streamable-http
│   ├── mcp_client.py            # MCP 客户端：ClientSession 长期会话，stdio / http，失败降级 inproc
│   ├── api.py                   # FastAPI + SSE 网关：4 个接口 + 15s 心跳
│   ├── config.py                # 端口、数据路径、密钥、传输方式、工具轮次与超时
│   ├── requirements-mcp.txt     # 只有 4 个依赖，锁 mcp[cli]==1.30.0
│   ├── data/hr.db               # 种子库：8 名员工、5 条申请单、12 条差旅标准
│   └── web/                     # React 18 + antd 5 + Vite 控制台（:5174，含 mock 回放）
│
├── company_policy_rag_flow.mmd  # 系统一（问答）链路图
└── company_policy_rag_flow.png
```

---

# 五、快速开始

三套系统的依赖完全不同，可以分别运行。

## 5.1 系统一：问答（需要中间件）

| 组件 | 端口 | 用途 |
|---|---|---|
| Milvus | 19530 | 稠密 + 稀疏双索引（`policy_rag_db` / `policy_rag`） |
| MySQL | 3306 | FAQ 库（`company_policy` / `policy_faq`）+ 会话记录 |
| Redis | 6379 | 问答缓存，TTL 180s |

```bash
pip install -r requirements.txt

# 模型放到 rag_qa/models/ 下（体积大，已在 .gitignore 排除）
#   bge-m3                       向量 + 稀疏
#   bge-reranker-large           精排
#   bert-base-chinese            意图分类基座
#   bert-company-query-classifier  微调后的分类器

export DEEPSEEK_API_KEY=sk-xxx
export MYSQL_PASSWORD=xxxxxx   # MySQL / Redis 口令走环境变量，config.ini 不存明文
export REDIS_PASSWORD=xxxxxx

# Milvus 里先建库（collection 由入库脚本自动建）
python -c "from pymilvus import connections, utility; connections.connect(host='127.0.0.1', port='19530'); utility.create_database('policy_rag_db')"

python main.py --data --dir rag_qa/data/company_docs   # 离线入库
uvicorn rag_api:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

入库时目录名会映射成 Milvus 的 `source` 标签（`handbook_data` → `handbook`），与 `config.ini` 里的 `valid_sources` 和审核层的 `source_filter` 对齐。

没有 Docker / Milvus 服务时，可以用 milvus-lite 跑同一套链路：把 `config.ini` 的 `[milvus] lite_path` 填成本地路径（如 `rag_qa/data/milvus_lite.db`，或设环境变量 `MILVUS_LITE_PATH`），代码会自动改用本地文件库——集合字段不变，只是稠密索引从 `IVF_FLAT` 降级为 `FLAT`、向量类型固定 `FLOAT_VECTOR`（lite 不支持 `FLOAT16_VECTOR`），数据落在单个目录里。同一份 `main.py --data` 入库、同一个 `rag_api` 服务，两种后端都能跑。

## 5.2 系统二：审核（可零依赖）

**命令行**

```bash
python -m audit_agent.demo
```

两条用例：费用报销单命中多违规 → 触发 `interrupt` → 自动 `Command(resume=...)` 提交复核意见后出报告；考勤异常单无违规 → 走 `pass` 分支直接出报告。

**Streamlit 交互页**

```bash
pip install -r requirements-demo.txt
streamlit run audit_agent/streamlit_app.py
```

页面里可以切换三个场景、改单据文本、逐节点看执行过程，风险分与违规明细实时刷新；命中高风险时会真的把图挂起，填完复核意见点提交才继续生成报告。

`requirements-demo.txt` 只装了 `streamlit`、`langgraph`、`langchain-core`，不拉 torch、pymilvus、transformers，可以直接部署到 Streamlit Community Cloud 或 Hugging Face Spaces。

**FastAPI 服务**

```bash
uvicorn audit_agent.webapp:app --port 8017
```

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 内联演示页 |
| GET | `/api/health` | 健康检查，返回 LLM / 向量库开关状态 |
| GET | `/api/samples` | 内置示例单据 |
| POST | `/api/audit` | 同步审核，返回完整报告 |
| POST | `/api/audit/stream` | SSE 流式审核，`stream_mode="updates"`，逐节点推送 |
| POST | `/api/resume` | 提交人工复核意见，恢复挂起的图 |
| POST | `/api/resume/stream` | 复核恢复的 SSE 版本 |

## 5.3 环境变量

| 变量 | 作用 | 缺省 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 问答与审核共用的 LLM 密钥，同时决定 mcp_agent 的 planner 模式 | 必填（审核可关，mcp_agent 缺省降级离线） |
| `AUDIT_LLM` | 设为 `1` 启用审核侧的 LLM 抽取与判定 | 关闭，走纯正则 |
| `AUDIT_VECTOR` | 设为 `1` 启用 Milvus 检索 | 关闭，走本地降级 |
| `AUDIT_API_KEY` | 设置后审核接口需要 `X-API-Key` 头 | 不校验 |
| `MCP_AGENT_PORT` | mcp_agent 网关端口 | `8018` |
| `MCP_STREAMABLE_PORT` | MCP Server 的 streamable-http 端口 | `8019` |
| `MCP_TRANSPORT` | 工具调用走哪条链路：`inproc` 直调 / `stdio` 子进程 / `http` 连 8019 | `inproc` |

`AUDIT_LLM=0` + `AUDIT_VECTOR=0` 是**零外部依赖模式**，只需要 Python 环境就能跑完整个审核链路。

## 5.4 系统三：MCP 调度（可零依赖）

**后端**

```bash
pip install -r mcp_agent/requirements-mcp.txt     # 只有 mcp / fastapi / uvicorn / httpx
python -m mcp_agent.api                            # http://127.0.0.1:8018
```

首次启动会在 `mcp_agent/data/hr.db` 建表并写入种子数据。不配 `DEEPSEEK_API_KEY` 走离线规则 planner；把 key 写进环境变量或 `mcp_agent/.env` 就切到 function calling，当前模式看 `/api/health` 的 `planner` 字段。

**前端**

```bash
cd mcp_agent/web
npm install
npm run dev                                        # http://127.0.0.1:5174
```

Vite 把 `/api` 代理到 `127.0.0.1:8018`，端口 `strictPort` 写死。前端启动先探 `/api/health`，探不到就进 mock 模式用内置脚本回放同一串事件，没有后端也能看界面。

**MCP Server**

```bash
python -m mcp_agent.mcp_server                              # stdio，给本地 MCP 客户端
python -m mcp_agent.mcp_server --transport streamable-http  # http://127.0.0.1:8019/mcp
```

挂到任意 MCP 客户端后可以直接调这 9 个工具、读 4 个制度 resource。传输层是 stdio 还是 streamable-http 不影响实现，两者都落在同一份 `tools.call_tool` 上。

网关默认走 `inproc` 直调，要让 Agent 侧也走真实 MCP 协议，给启动命令加环境变量：`MCP_TRANSPORT=stdio python -m mcp_agent.api`（网关自己拉起子进程），或按上面第二条命令先把 server 起在 `8019`，再用 `MCP_TRANSPORT=http python -m mcp_agent.api`。两条都会复用同一条会话；连不上时自动退回 `inproc`，前端时间线里插一条 `status` 说明原因。

---

# 六、效果

**系统一（问答）**

- 三级分流跑通：FAQ 命中走 Redis 缓存与 BM25 回查，毫秒级返回；完整 RAG 链路秒级，逐 token 流式输出降低首字等待
- 覆盖 4 份制度文档与 65 条 FAQ，支持多轮对话与制度范围过滤
- RAGAS 离线评估（30 条自建集，指标与答案均在 `rag_qa/rag_assessment/policy_eval/`）：

| 指标 | 分数 | 说明 |
|---|---|---|
| faithfulness | 0.819 | 生成答案对检索上下文的忠实度 |
| answer_relevancy | 0.861 | 答案与问题的相关度 |
| llm_context_precision_with_reference | 0.914 | 检索精度，对照标准答案判定 |
| context_recall | 0.967 | 检索召回，覆盖标准答案所需信息 |

评测条件写清楚，避免误读：4 份制度切出 56 个子块、13 个父块；稠密与稀疏各取 top-6，`WeightedRanker(1.0, 0.7)` 融合后父块去重，再用 `bge-reranker-large` 精排取 top-3 作为上下文；裁判模型 `deepseek-chat`，`answer_relevancy` 的嵌入用本地 `bge-m3`。

分数不是满分，两处失败值得看：`at-07 全勤奖励多少` 这条，正确父块被挤出 top-3，模型如实回答「信息不足」，三项判 0 计入均值——这是召回问题，不是幻觉；另有 3 条 faithfulness 偏低，原因都是把相邻父块的内容拼进了答案，属于过度补全。要复现评测，见同目录 `ingest.py`、`build_eval.py`、`score_ragas.py`，路径按脚本自身位置推导，无需改配置。

**系统二（审核）**

- 3 类场景、19 条规则跑通，费用报销实现 4 维并行判定；其中 17 条在离线字段下常态命中，伙食补贴与加班打车 2 条需 LLM 抽到对应字段才触发（见 7.2 第 2 条）
- 每条违规可回溯到「规则编号 + 制度条款 + 原始字段证据」
- 零外部依赖模式下 2 条用例端到端约 4.75s
- 新场景接入成本 = 写一份 `SceneSpec` + 若干 `Rule`，图结构不动

---

# 七、已知限制

诚实列出来，避免踩坑。

## 7.1 问答层

1. **`config.py` 有一处键名拼写错误**（`daskscope_base_url`），导致 base_url 从配置读取失败，目前靠 `llm_provider.py` 的默认值兜住。
2. **`device` 直接读配置里的 `cuda`，没有 `torch.cuda.is_available()` 兜底**，换到无 GPU 机器会直接崩，需手动改 `config.ini`。
3. **`requirements.txt` 不完整**，缺 `transformers` / `scikit-learn` / `datasets` / `Pillow` / `tqdm`。
4. **同步调用阻塞事件循环**。接口是 `async`，内部调用同步 generator，并发上来会排队。
5. **`Dockerfile.prod` 缺 `CMD`**，镜像构建完起不来；`Dockerfile.dev` 靠挂载代码、没有 `COPY . .`。两份都还没在干净机器上验证过。
6. **知识库规模小**：4 份制度 + 65 条 FAQ，指标只能说明链路通，不足以支撑统计结论。
7. `rag_qa/core/vector_store_async.py` 是未完成的试验代码，当前无引用；注释写 2s 超时、代码默认 `timeout=60`。
8. 根目录残留 `main_bak.py` / `rag_api_bak.py`；`static/` 下有两版页面，`index5.html` 未被引用。

## 7.2 审核层

1. **解析置信度目前只做展示**。`parse_confidence` 会算、会写进报告和各处 UI，但没有接进路由与裁决——「置信度不足不自动通过」这条策略尚未实现，当前靠必填字段缺失来挡。
2. **离线正则的字段别名不全**。`days` / `per_person_amount` / `guest_level` / `has_invoice` 等字段在 `AUDIT_LLM=0` 时抽不出来，导致伙食补贴、加班打车两条规则在离线模式恒不触发。
3. **公司抬头与税号写死**（`COMPANY_NAME` / `COMPANY_TAX_NO`），示例发票必然报「抬头不符」。
4. **`MemorySaver` 是进程内存储**。重启会丢挂起中的审核，多 worker 下 `thread_id` 也不共享，生产要换 `SqliteSaver` / `PostgresSaver`。
5. **制度目录硬编码**在 `nodes.py` 的 `DOC_ROOT`，没有读 `config.ini [data] data_dir`。
6. **向量模式下的条款元信息退化**：`score` 恒为 0、`clause_id` 取 `parent_id` 前 16 位、`heading` 直接用了 `source`，报告里的条款引用不如本地降级模式准确。
7. **没有测试**。`checker` 是纯函数，非常适合补 pytest，这是当前最该补的一块。
8. `SAMPLE_*` 示例数据在 `demo.py` 与 `webapp.py` 各存了一份。
9. 人工复核覆盖了 `decision` 但没有重算 `risk_score`，报告里会同时出现「系统建议 X / 最终决定 Y」。

---

# 八、后续计划

**问答层**

- [ ] 评估样本扩到 200+，按问题类型分层看指标
- [ ] 把同步链路改成 `run_in_threadpool`，解决事件循环阻塞
- [ ] 补全 `requirements.txt`，两份 Dockerfile 在干净机器上验证并补 `CMD`
- [ ] 检索层加缓存（相同 query 的 embedding 复用）

**审核层**

- [ ] `SqliteSaver` 替换 `MemorySaver`，支持重启恢复与多进程
- [ ] `parse_confidence` 接入路由：低于阈值直接转人工
- [ ] 用 `with_structured_output` 替掉「Prompt 约定 JSON + 正则抠 `{}`」的抽取方式
- [ ] 补 `tests/`：规则引擎逐条断言 + 图结构 smoke test
- [ ] 制度目录、公司抬头、税号改配置化
- [ ] 补全离线别名表，让两条失活的规则恢复触发
- [ ] 后端挂载 `web/dist`，提供单容器部署

---

# 九、技术栈

`Python 3.10` · `FastAPI` · `WebSocket` · `SSE` · `LangChain` · `LangGraph` · `MCP Python SDK` · `Function Calling` · `Milvus` · `BGE-M3` · `BGE-Reranker` · `BERT` · `PyTorch` · `DeepSeek` · `jieba` · `BM25` · `MySQL` · `Redis` · `SQLite` · `React 18` · `Ant Design 5` · `Vite` · `Docker` · `RAGAS`
