# 目前GitHub排名前10的项目：
langchain-ai/langchain — 114k（通用 LLM 框架，广泛用于搭建 RAG 流程）。
[GitHub](https://github.com/langchain-ai/langchain)  
langgenius/dify — 111k（可视化工作流 + 内置完整 RAG 管线）。 
[GitHub](https://github.com/langgenius/dify)  
open-webui/open-webui — 107k（本地/自托管对话 UI，内置检索与知识库 RAG）。 
[GitHub](https://github.com/open-webui/open-webui)  
infiniflow/ragflow — 62.5k（专注文档理解与端到端 RAG 引擎）。
[GitHub](https://github.com/infiniflow/ragflow)  
zylon-ai/private-gpt — 56.5k（本地/离线检索问答的 RAG 应用）。 
[GitHub](https://github.com/zylon-ai/private-gpt)  
Mintplex-Labs/anything-llm — 48k（一体化桌面/服务端应用，内置 RAG 与代理）。 
[GitHub](https://github.com/Mintplex-Labs/anything-llm)  
run-llama/llama_index — 43.8k（RAG 架构与索引/检索组件库）。 
[GitHub](https://github.com/run-llama/llama_index)  
FlowiseAI/Flowise — 42.7k（可视化搭建 Agent/RAG 流程）。 
[GitHub](https://github.com/FlowiseAI/Flowise?utm_source=chatgpt.com)  
microsoft/graphrag — 27.3k（基于知识图谱的 GraphRAG 管线）。 
[GitHub](https://github.com/microsoft/graphrag/releases)  
deepset-ai/haystack — 21.9k（成熟的 RAG 框架/管线）。 
[GitHub](https://github.com/deepset-ai/haystack)  
NirDiamant/RAG_Techniques — 20.1k（RAG 技术与策略实现合集）。 
[GitHub](https://github.com/NirDiamant/RAG_Techniques)  

# B站搞到的一些资料
大模型全套资料→夸克网盘文件链接：https://pan.quark.cn/s/ef4f66a5ec0a  
大模型全套资料→百度网盘文件链接：https://pan.baidu.com/s/1Bbnw5tsK1b50oo2QfUiDqg?pwd=izg3

# 数据集
如果没有真实数据可以去[huggingface](https://huggingface.co/datasets),因为我们大概率是需要处理中文内容的。

# 难点
按照目前的感觉难点是数据处理部分：
数据清洗 → 分片 (Chunking) → 元数据添加 → 向量化 (Embedding) → 索引构建 (Indexing) → 用户提问 (Query Processing) → 检索 (Retrieval: Dense + Sparse) → 重排 (Reranking) → 上下文拼接 (Context Building) → 提示词注入 (Prompting) → 大模型生成 (LLM Generation) → 回答输出 (Answer + 引用/溯源) → 评估 & 反馈 (Evaluation & Feedback)

# 测试
我找到一个mini项目，准备明天尝试下：
https://github.com/mrdbourke/simple-local-rag