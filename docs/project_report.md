# AgenticRAG: 面向金融多跳问答的智能检索增强生成系统技术报告

## 1. 项目概述

本项目实现了一个面向金融文档多跳问答场景的 Agentic RAG 系统。系统围绕中文金融语料构建混合检索能力，并通过大语言模型进行查询规划、工具调用、证据验证和答案合成，目标是在复杂金融问答中提升跨文档信息检索、证据覆盖和最终回答准确性。

与传统单轮 RAG 不同，本项目将问答流程设计为一个多步骤 Agent 工作流：模型先判断问题复杂度，再将复杂问题拆解为多个可检索子问题，逐步调用关键词检索、语义检索、知识图谱检索等工具获取证据，并通过验证器判断证据是否充分。若证据不足，系统会重新规划检索策略；若证据充分，则基于证据生成最终答案。

项目同时包含数据合成、索引构建、SFT 监督微调、GRPO 强化学习训练、自动评测和 API 服务等模块，形成了从数据准备到模型训练再到推理部署的完整工程链路。

## 2. 项目目标

本项目主要解决以下问题：

- 金融文档问答中，答案往往需要跨多个文档或多个证据片段推理，单次检索容易遗漏关键 hop。
- 仅依赖向量检索时，对公司名、指标名、精确数值等关键词匹配不够稳定。
- 仅依赖关键词检索时，对语义改写、间接描述和复杂关系追踪能力不足。
- 多跳问答需要模型具备工具使用、查询改写、证据判断和停止决策能力。
- 训练后的 Agent 不仅要答对，还要学会检索正确证据并基于证据作答。

因此，本项目的核心目标是构建一个可训练、可评测、可部署的金融多跳 Agentic RAG 系统。

## 3. 系统总体架构

系统可以分为六个主要层次：

1. 数据层：金融语料、QA 数据、多跳训练样本、oracle 轨迹、SFT/GRPO 数据。
2. 索引层：FAISS 向量索引、BM25 关键词索引、chunk store、知识图谱、实体 embedding。
3. 检索工具层：`semantic_search`、`keyword_search`、`graph_search`、`hybrid_search`、`read_chunk`。
4. Agent 编排层：Router、Planner、Executor、Verifier、Synthesizer。
5. 模型调用层：基于 OpenAI-compatible API 统一接入本地 vLLM 或云端模型。
6. 训练评测层：LLaMA-Factory SFT、verl GRPO、多维度自动评测与 LLM Judge。

核心推理流程如下：

```text
User Question
    |
    v
Router: 判断 simple / multi_hop
    |
    +-- simple --> Simple RAG --> Final Answer
    |
    +-- multi_hop
            |
            v
        Planner: 拆解子查询并选择工具
            |
            v
        Executor: 调用检索工具获取 evidence
            |
            v
        Verifier: 判断证据是否充分
            |
            +-- insufficient --> Planner 重新规划
            |
            +-- sufficient / budget exhausted
                    |
                    v
                Synthesizer: 基于证据生成答案
```

## 4. 目录结构说明

项目主要目录如下：

```text
agents/       Agent 编排逻辑，基于 LangGraph 实现多节点工作流
retrieval/    检索模块，包括 FAISS、BM25、知识图谱和融合检索
llm/          统一 LLM 调用接口，兼容本地 vLLM 和云端 API
evaluation/   自动评测、诊断指标和 LLM Judge
scripts/      数据合成、索引构建、评测和格式转换脚本
training/     SFT/GRPO 训练配置、奖励函数和 verl 工具实现
api/          FastAPI 推理服务
data/         金融语料、索引文件、SFT 数据和 GRPO 数据
LLaMA-Factory/ SFT 训练框架
verl/         GRPO 多轮工具调用训练框架
```

## 5. 数据与索引构建

### 5.1 数据组织

项目中的数据主要位于 `data/` 目录：

- `data/datasets/`：基础语料和 QA 数据。
- `data/financial_eval/`：金融评测集、训练集、oracle trace、SFT 数据、GRPO parquet 数据。
- `data/financial_all/`：金融全量语料及其检索索引。
- `data/indexes/`：默认检索索引。

其中 `data/financial_eval/sft/sft_react.jsonl` 用于监督微调，`data/financial_eval/grpo_agentic_train.parquet` 和 `data/financial_eval/grpo_agentic_val.parquet` 用于 GRPO 训练。

### 5.2 FAISS 向量索引

向量检索通过 BGE-M3 对文档 chunk 编码，并使用 FAISS `IndexFlatIP` 建立内积相似度索引。由于 embedding 已归一化，内积等价于余弦相似度。

构建流程：

1. 读取 `corpus.json`。
2. 提取每个 chunk 的文本和 `chunk_id`。
3. 使用 BGE-M3 编码文本。
4. 构建 FAISS 索引。
5. 保存 `faiss.index`、`chunk_ids.json` 和 `chunk_store.pkl`。

### 5.3 BM25 关键词索引

关键词检索使用 `rank-bm25` 实现 BM25，并针对中英文混合文本做分词处理：

- 中文部分使用 `jieba` 分词。
- 英文、数字和指标名按正则切分。

BM25 适合公司名、财务指标、产品名、具体年份和数值等精确匹配场景。

### 5.4 知识图谱索引

知识图谱由 LLM 从语料 chunk 中抽取三元组构建：

```text
(head_entity, relation, tail_entity)
```

系统使用 NetworkX 构建有向多重图，每个实体节点记录其出现过的 chunk，边上记录关系类型和来源 chunk。随后系统对所有实体名计算 BGE-M3 embedding，保存为 `entity_embeddings.pkl`。

图检索时，系统先用 query embedding 匹配相关实体，再从种子实体出发进行 BFS 遍历，收集相关 chunk，最后通过 reranker 重排。

## 6. 多路检索模块设计

项目实现了三类核心检索工具。

### 6.1 `semantic_search`

语义检索流程：

1. 使用 BGE-M3 编码 query。
2. 在 FAISS 中召回 top-k 候选 chunk。
3. 使用 BGE-reranker-v2-m3 对候选文本进行 CrossEncoder 重排。
4. 返回 top evidence。

该方法适合语义相似、问题改写、描述性查询等场景。

### 6.2 `keyword_search`

关键词检索流程：

1. 对 query 进行中英文混合分词。
2. 使用 BM25 计算 query 与所有 chunk 的匹配分数。
3. 返回得分最高的 chunk。
4. 当候选较多时，再使用 reranker 提升精度。

该方法适合精确公司名、指标名、日期、金额和专有名词查询。

### 6.3 `graph_search`

知识图谱检索流程：

1. 使用 query embedding 匹配最相关的实体节点。
2. 从种子实体开始沿图结构进行 2-hop BFS。
3. 收集节点和边关联的 chunk。
4. 使用 reranker 对候选 chunk 重排。

该方法适合实体关系追踪、跨文档推理和多跳问题。

### 6.4 `hybrid_search`

混合检索会并行调用多个检索工具，并使用 RRF 进行融合：

```text
RRF score = sum(1 / (k + rank_i))
```

融合后按 `chunk_id` 去重，再使用 CrossEncoder reranker 进行最终排序。这样可以结合关键词检索的精确性、向量检索的语义泛化能力和知识图谱检索的关系追踪能力。

## 7. Agentic RAG 推理流程

### 7.1 Router

Router 使用 LLM 判断问题类型：

- `simple`：单次检索即可回答。
- `multi_hop`：需要多次检索、比较或跨文档推理。

简单问题直接走 `simple_rag`，复杂问题进入 Planner-Executor-Verifier-Synthesizer 流程。

### 7.2 Planner

Planner 将原始问题拆解为多个子查询，每个子查询包含：

- `id`：步骤编号。
- `sub_query`：子问题。
- `tool`：推荐使用的检索工具。
- `depends_on`：依赖的前置步骤。

Planner 支持根据 Verifier 的反馈重新规划，避免重复使用相同的检索策略。

### 7.3 Executor

Executor 按计划执行工具调用。若某一步指定多个工具，例如：

```json
["semantic_search", "keyword_search"]
```

Executor 会并行调用多个工具，并通过 `hybrid_search` 做 RRF 融合和重排。每次执行结果会记录到 `evidence`、`tool_calls` 和 `trace` 中。

### 7.4 Verifier

Verifier 判断当前 evidence 是否足以回答原始问题。若不足，会生成反馈并触发重新规划。系统还加入了 evidence 去重逻辑：如果重新规划后检索到的 chunk 与之前高度重叠，则强制进入合成阶段，避免无意义循环。

### 7.5 Synthesizer

Synthesizer 将收集到的 evidence 拼接为上下文，并要求 LLM 只输出最终短答案。输出会经过简单清洗：

- 提取 `<answer>...</answer>` 标签内容。
- 去掉解释性前缀。
- 截断过长解释。
- 保留简短实体、数字、是/否或短语。

## 8. LLM 接入方式

项目通过 `llm/client.py` 统一封装所有 LLM 调用，底层使用 OpenAI Python SDK，但接口兼容本地 vLLM 和云端模型服务。

默认模型包括：

- `Qwen3-4B`：本地 Agent 模型。
- `Qwen3-32B`：更大规模本地推理模型。
- `gpt-oss-120b`：Judge 或合成模型。

通过环境变量可以切换模型地址：

```bash
export VLLM_BASE_URL="http://localhost:9097/v1"
export VLLM_32B_URL="http://localhost:9094/v1"
export JUDGE_BASE_URL="http://localhost:8086/v1"
export AGENT_LLM_MODEL="Qwen3-4B"
export JUDGE_LLM_MODEL="gpt-oss-120b"
```

这种设计降低了模型供应商耦合，使系统可以在本地 GPU 环境、私有化推理服务或云端 API 之间切换。

## 9. SFT 训练方案

SFT 阶段的目标是让基础模型学会金融问答中的 ReAct 工具调用格式，包括：

- 何时调用工具。
- 调用哪个工具。
- 如何构造查询。
- 如何读取工具返回结果。
- 如何用 `<answer>` 输出最终答案。

训练数据来自 oracle trajectory：

1. 原始多跳 QA 中包含每一跳问题、目标 chunk 和标准答案。
2. `build_oracle_traces.py` 将 gold hop 转换为理想执行轨迹。
3. `trace_to_sft.py` 将轨迹转为 Qwen3 原生 tool calling 风格的 ReAct 格式。
4. `convert_sft_to_llamafactory.py` 转成 LLaMA-Factory 可训练格式。
5. LLaMA-Factory 使用 LoRA 对 Qwen3-4B 做监督微调。

SFT 配置中使用：

- 基座模型：Qwen3-4B。
- 微调方式：LoRA。
- LoRA rank：64。
- 训练模板：`qwen3_nothink`。
- 最大长度：2048。
- 训练轮数：3。
- 学习率：`1e-4`。

## 10. GRPO 强化学习训练方案

GRPO 阶段的目标是让模型不仅模仿 oracle 轨迹，还能在真实 rollout 中自主学习更好的工具调用和回答策略。

训练数据由 `prepare_agentic_grpo_data.py` 生成，格式为 verl 多轮 Agent 数据。每条样本包含：

- prompt：system + user 问题。
- ground truth：标准答案、别名、gold chunks、hop_count。
- tools_kwargs：工具运行所需参数。

rollout 时，模型会生成 `<tool_call>`，verl 的 tool agent 调用真实检索工具，将检索结果作为 `<tool_response>` 返回给模型。模型最多进行多轮工具调用，最后输出 `<answer>`。

GRPO 训练使用：

- verl `main_ppo`。
- `algorithm.adv_estimator=grpo`。
- vLLM rollout。
- Hermes tool-call 格式。
- 最大 assistant turns：7。
- rollout 数量 `n=4`。
- KL loss 约束。
- 自定义 reward function。

## 11. 奖励函数设计

当前奖励函数位于 `training/reward_agentic_rag.py`。它不是只根据答案 EM/F1 打分，而是将答案质量、证据质量和格式质量组合起来。

奖励构成：

```text
score =
  hop_precision_recall * 0.30
  + faithfulness * 0.25
  + correctness * 0.25
  + grounded_answer * 0.10
  + format_bonus * 0.10
  - insufficient_search_penalty
```

各部分含义：

- `hop_precision_recall`：检索到的 chunk 是否覆盖 gold hop，并避免引入过多无关 chunk。
- `faithfulness`：答案是否被 evidence 支持，由 LLM Judge 评分。
- `correctness`：预测答案与标准答案是否语义一致，由 EM/F1 和 LLM Judge 共同判断。
- `grounded_answer`：答案关键词是否出现在 evidence 中。
- `format_bonus`：是否正确使用 `<tool_call>` 和 `<answer>` 标签。
- `insufficient_search_penalty`：工具调用次数少于 gold hop 数时扣分。

该 reward 设计体现了 Agentic RAG 的核心目标：不仅要答对，还要检索对、依据证据回答、遵守工具调用格式。

## 12. 评测体系

项目包含两类评测方式。

### 12.1 LangGraph Agent 评测

`evaluation/run_eval.py` 用于评测 LangGraph 编排版本的 Agent。指标包括：

- Exact Match。
- Token-level F1。
- 平均工具调用次数。
- 平均迭代次数。
- 平均延迟。
- hop recall。
- premature collapse。
- over extension。
- step alignment。

这些指标不仅判断最终答案是否正确，也诊断 Agent 在多跳检索过程中的失败模式。

### 12.2 原生 Tool Calling 评测

`scripts/eval_agentic.py` 用于模拟与 SFT/GRPO rollout 一致的多轮 tool-call 流程。模型需要自主输出：

```xml
<tool_call>
{"name": "semantic_search", "arguments": {"query": "..."}}
</tool_call>
```

环境执行工具后返回：

```xml
<tool_response>
[chunk_id] evidence text
</tool_response>
```

模型经过多轮交互后输出：

```xml
<answer>最终答案</answer>
```

这种评测更适合验证训练后的 Agent 模型是否真正学会工具使用。

### 12.3 LLM Judge

项目还使用 LLM-as-a-Judge 评估：

- Correctness：答案正确性。
- Faithfulness：答案是否忠实于证据。
- Context Precision：检索结果是否覆盖标准参考文档。

这些指标比 EM/F1 更适合金融问答中存在别名、表达差异和语义等价答案的场景。

## 13. API 服务与部署方式

项目提供 FastAPI 服务，入口位于 `api/server.py`。

服务接口：

- `GET /health`：健康检查。
- `POST /query`：提交问题，返回答案、问题类型、工具调用次数、证据摘要、trace 和延迟。

基础部署流程：

1. 准备 BGE-M3 和 BGE-reranker-v2-m3 模型。
2. 准备或确认 `data/financial_all/indexes/` 下的索引文件。
3. 启动本地 vLLM Agent 模型服务。
4. 设置环境变量。
5. 启动 FastAPI 服务。

示例：

```bash
export MODEL_HUB="./models"
export NEWS_CORPUS_DIR="data/financial_eval"
export NEWS_INDEX_DIR="data/financial_all/indexes"
export VLLM_BASE_URL="http://localhost:9097/v1"
export AGENT_LLM_MODEL="Qwen3-4B"
export PROMPT_LANG="zh"

python api/server.py
```

如果部署训练后的 Agent 模型，需要先获得 SFT/GRPO 训练产物，并用 vLLM 加载该模型。

## 14. 当前项目状态

从当前仓库内容看，项目已经包含：

- Agentic RAG 推理代码。
- 金融语料和索引文件。
- SFT 数据。
- GRPO parquet 数据。
- LLaMA-Factory 与 verl 训练脚本。
- 检索工具服务。
- FastAPI 推理接口。
- 自动评测代码。

但当前仓库中没有发现训练完成后的模型权重或 checkpoint：

- 未发现 `training/outputs/`。
- 未发现 `checkpoint-*`。
- 未发现 `*-merged` 模型目录。
- 未发现 `config.json`、`tokenizer.json`、`*.safetensors`、`adapter_model.safetensors` 等模型文件。

因此，当前项目更准确的状态是：训练与评测链路已经具备，但训练产物未包含在仓库中。可以部署 RAG 系统并接入外部或本地基础模型；若要部署训练后的 Agent 模型，需要先完成 SFT/GRPO 训练或补充已有训练权重。

## 15. 已知问题与改进建议

当前代码中存在几个需要注意的工程问题：

1. `training/start_grpo.sh` 中 `REWARD_FN` 指向 `training/reward_agentic_rag_v9a.py`，但仓库中实际文件名为 `training/reward_agentic_rag.py`。运行 GRPO 前需要统一文件名或修改脚本。
2. `training/sft_pipeline.sh` 中 `YAML_PATH` 指向 `training/qwen3_4b_sft_zh_func_call.yaml`，但仓库中实际存在的是 `training/sft_zh_react.yaml`。运行 SFT 前需要修正配置路径。
3. `scripts/eval_agentic.py` 导入了 `compute_tool_call_metrics` 和 `aggregate_tool_metrics`，但当前 `evaluation/hop_aware_eval.py` 中没有这两个函数。运行该评测脚本前需要补齐指标函数或移除相关统计。
4. `scripts/eval_agentic.py` 中 BGE 模型路径存在硬编码路径，建议改为读取 `MODEL_HUB`、`BGE_M3_PATH` 和 `BGE_RERANKER_PATH`。
5. 大文件索引已进入 Git 仓库，其中 `entity_embeddings.pkl` 超过 GitHub 推荐的 50MB，后续可考虑使用 Git LFS 或外部对象存储管理索引和模型文件。

## 16. 项目技术栈

核心技术包括：

- Agent 编排：LangGraph。
- LLM 接入：OpenAI Python SDK、OpenAI-compatible API、vLLM。
- 基座模型：Qwen3 系列。
- 语义检索：BGE-M3、FAISS。
- 关键词检索：BM25、rank-bm25、jieba。
- 重排序：BGE-reranker-v2-m3 CrossEncoder。
- 知识图谱：LLM 三元组抽取、NetworkX、实体 embedding。
- 混合检索：RRF 融合、多路召回、CrossEncoder rerank。
- SFT：LLaMA-Factory、LoRA。
- RL：verl、GRPO、multi-turn tool agent、vLLM rollout。
- 服务部署：FastAPI、Uvicorn。
- 数据处理：pandas、pyarrow、JSON/JSONL/Parquet。
- 评测：EM、F1、hop recall、LLM Judge、context precision。

## 17. 实习项目价值总结

作为实习项目，本项目能够体现以下工程和算法能力：

- 能够围绕真实业务场景构建端到端 RAG 系统，而不是只做简单向量库问答。
- 能够设计多路检索策略，将稠密检索、稀疏检索和知识图谱检索结合起来。
- 能够使用 LangGraph 实现可追踪、可重规划、可验证的 Agent 工作流。
- 能够理解并实现 tool calling 格式，使模型具备多轮工具使用能力。
- 能够构造 oracle trajectory，并将其转换为 ReAct 风格 SFT 数据。
- 能够使用 LLaMA-Factory 进行 LoRA 微调。
- 能够使用 verl 和 GRPO 进行多轮 Agent 强化学习训练设计。
- 能够设计复合奖励函数，同时考虑答案正确性、证据忠实性、检索覆盖率和格式规范。
- 能够建立多维度评测体系，对 Agent 的失败模式进行诊断。
- 能够提供 API 服务，使系统具备部署和工程交付能力。

简历中可以概括为：

> 构建面向金融多跳问答的 Agentic RAG 系统，基于 LangGraph 实现 Router-Planner-Executor-Verifier-Synthesizer 多智能体流程，融合 FAISS/BM25/知识图谱三路检索与 BGE reranker 重排；构造 ReAct 工具调用轨迹用于 Qwen3-4B LoRA SFT，并设计基于 hop recall、faithfulness、correctness 和 format reward 的 GRPO 强化学习训练方案；实现自动评测、LLM Judge 和 FastAPI 服务化部署。

## 18. 后续工作

后续可以从以下方向继续完善：

1. 修正训练和评测脚本中的路径不一致问题，确保 SFT、GRPO 和 agentic eval 可直接运行。
2. 补充训练后的 checkpoint 或 merged model，形成可直接部署的模型版本。
3. 将模型权重、大型索引和数据文件迁移到 Git LFS 或对象存储，降低 Git 仓库体积。
4. 为 FastAPI 服务增加 Dockerfile、启动脚本和部署说明。
5. 增加检索服务健康检查、超时重试和日志追踪。
6. 补充端到端 smoke test，验证索引加载、工具调用、LLM 服务和 API 接口全链路可用。
7. 将评测结果沉淀为表格，便于实习汇报和简历量化表达。

