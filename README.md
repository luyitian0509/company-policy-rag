# CompanyPolicyRAG · 企业制度智能问答 + 合规审核

同一个代码库里装了两套能力，共用一套 RAG 底座：

| | 系统一：企业制度智能问答 | 系统二：合规审核多 Agent 平台 |
|---|---|---|
| 输入 | 员工的一句话问题 | 一张待审的单据 |
| 输出 | 一段可读的答案 | 一个可执行的决定 + 可追溯的依据 |
| 核心 | 三级分流（FAQ → 混合检索 → 生成） | LangGraph 编排 + 确定性规则引擎 |
| 代码 | `rag_qa/` `mysql_qa/` `rag_api.py` | `audit_agent/` |
| 依赖 | Milvus + MySQL + Redis + BGE + LLM | 可零依赖运行（纯规则 + 本地条款检索） |

问答解决「制度写了什么」，审核解决「这张单子合不合规」。后者是在前者之上长出来的，但两者对确定性的要求完全不同——这也是第二套系统存在的理由。

## 演示视频

[▶ 69 秒走查：从一张报销单到一份审核报告](docs/demo_policy_audit.mp4)

覆盖完整链路：场景选择 → 7 个节点依次执行 → 风险分裁决 → 人工复核中断与恢复 → 结构化报告。
无需 Milvus、无需大模型即可复现（`AUDIT_LLM=0` `AUDIT_VECTOR=0` 的零依赖模式）。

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

# 三、目录结构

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
│   └── data/company_docs/       # 4 份制度 Markdown
│
├── audit_agent/                 # 系统二：审核平台（9 个模块，约 2200 行）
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
├── company_policy_rag_flow.mmd  # 系统一（问答）链路图
└── company_policy_rag_flow.png
```

---

# 四、快速开始

两套系统的依赖完全不同，可以分别运行。

## 4.1 系统一：问答（需要中间件）

| 组件 | 端口 | 用途 |
|---|---|---|
| Milvus | 19530 | 稠密 + 稀疏双索引（`itcast_sy5` / `policy_rag`） |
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

python main.py --data --dir rag_qa/data/company_docs   # 离线入库
uvicorn rag_api:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

入库时目录名会映射成 Milvus 的 `source` 标签（`handbook_data` → `handbook`），与 `config.ini` 里的 `valid_sources` 和审核层的 `source_filter` 对齐。

## 4.2 系统二：审核（可零依赖）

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

## 4.3 环境变量

| 变量 | 作用 | 缺省 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 问答与审核共用的 LLM 密钥 | 必填（审核可关） |
| `AUDIT_LLM` | 设为 `1` 启用审核侧的 LLM 抽取与判定 | 关闭，走纯正则 |
| `AUDIT_VECTOR` | 设为 `1` 启用 Milvus 检索 | 关闭，走本地降级 |
| `AUDIT_API_KEY` | 设置后审核接口需要 `X-API-Key` 头 | 不校验 |

`AUDIT_LLM=0` + `AUDIT_VECTOR=0` 是**零外部依赖模式**，只需要 Python 环境就能跑完整个审核链路。

---

# 五、效果

**系统一（问答）**

- 三级分流跑通：FAQ 命中 3–40 ms（Redis 约 3 ms，BM25 + MySQL 回查约 38 ms），完整 RAG 链路秒级，逐 token 流式输出降低首字等待
- 覆盖 4 份制度文档与 65 条 FAQ，支持多轮对话与制度范围过滤

**系统二（审核）**

- 3 类场景、19 条规则、6 个判定维度全部跑通，费用报销实现 4 维并行判定
- 每条违规可回溯到「规则编号 + 制度条款 + 原始字段证据」
- 零外部依赖模式下 2 条用例端到端约 4.75s
- 新场景接入成本 = 写一份 `SceneSpec` + 若干 `Rule`，图结构不动

---

# 六、已知限制

诚实列出来，避免踩坑。

## 6.1 问答层

1. **`config.py` 有一处键名拼写错误**（`daskscope_base_url`），导致 base_url 从配置读取失败，目前靠 `llm_provider.py` 的默认值兜住。
2. **`device` 直接读配置里的 `cuda`，没有 `torch.cuda.is_available()` 兜底**，换到无 GPU 机器会直接崩，需手动改 `config.ini`。
3. **`requirements.txt` 不完整**，缺 `transformers` / `scikit-learn` / `datasets` / `Pillow` / `tqdm`。
4. **同步调用阻塞事件循环**。接口是 `async`，内部调用同步 generator，并发上来会排队。
5. **`Dockerfile.prod` 缺 `CMD`**，镜像构建完起不来；`Dockerfile.dev` 靠挂载代码、没有 `COPY . .`。两份都还没在干净机器上验证过。
6. **知识库规模小**：4 份制度 + 65 条 FAQ，指标只能说明链路通，不足以支撑统计结论。
7. `rag_qa/core/vector_store_async.py` 是未完成的试验代码，当前无引用；注释写 2s 超时、代码默认 `timeout=60`。
8. 根目录残留 `main_bak.py` / `rag_api_bak.py`；`static/` 下有两版页面，`index5.html` 未被引用。

## 6.2 审核层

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

# 七、后续计划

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

# 八、技术栈

`Python 3.10` · `FastAPI` · `WebSocket` · `SSE` · `LangChain` · `LangGraph` · `Milvus` · `BGE-M3` · `BGE-Reranker` · `BERT` · `PyTorch` · `DeepSeek` · `jieba` · `BM25` · `MySQL` · `Redis` · `React 18` · `Ant Design 5` · `Vite` · `Docker` · `RAGAS`
