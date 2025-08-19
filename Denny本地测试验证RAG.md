# 验证 llama-cpp-python
## 安装WSL

## 基础安装
sudo apt update && sudo apt install -y build-essential cmake python3-dev  
sudo apt install python3-venv python3-pip -y
python3 -m venv ~/rag-env
source ~/rag-env/bin/activate
python -m pip install --upgrade pip setuptools wheel

## 安装llama-cpp-python
### CPU
pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir --prefer-binary

### GPU
1. 确认WSL能看到GPU
2. 添加 NVIDIA 源（Ubuntu 22.04；24.04 把 2204 改成 2404）  
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb  
sudo dpkg -i cuda-keyring_1.1-1_all.deb  
sudo apt-get update  
3. 安装 CUDA Runtime 12.4（驱动 12.9 向后兼容 12.4）  
sudo apt-get install -y cuda-runtime-12-4  
4. 让系统能找到库  
echo "/usr/local/cuda-12.4/lib64" | sudo tee /etc/ld.so.conf.d/cuda-12-4.conf  
sudo ldconfig  
5. 安装 GPU 版 llama-cpp-python   
pip install --upgrade --no-cache-dir \  
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 \  
  llama-cpp-python  
6. 自检（应看到 CUDA/GPU 字样）：  
python - <<'PY'  
from llama_cpp import llama_print_system_info  
print(llama_print_system_info())  
PY  

### 下载本地 GGUF 模型
pip install modelscope  
modelscope download lmstudio-community/Qwen3-4B-Thinking-2507-GGUF Qwen3-4B-Thinking-2507-Q4_K_M.gguf --local_dir ./models/  

### 本地加载测试（GPU 推理）  
python - <<'PY'  
from llama_cpp import Llama  
m = "/home/mei/models/Qwen3-4B-Thinking-2507-Q4_K_M.gguf"  
llm = Llama(  
    model_path=m,  
    n_ctx=4096,      # 8GB 显存建议 4k 起步  
    n_gpu_layers=-1, # 全层上GPU；若显存不足改 24~40  
    n_batch=512      # 紧张时降到 256  
)  
out = llm("用一句中文介绍你自己。", max_tokens=64)  
print(out["choices"][0]["text"])  
PY  

### 最小 RAG 依赖
source ~/rag-env/bin/activate  
pip install -U llama-index chromadb sentence-transformers FlagEmbedding  
pip install -U langchain langchain-community chromadb "sentence-transformers>=2.6.1"  

### 在 WSL 里建两篇中文文档做样本
mkdir -p ~/rag-sanity/kb  
cat > ~/rag-sanity/kb/rag_intro.md <<'EOF'  
RAG（Retrieval-Augmented Generation，检索增强生成）是一种把外部知识库检索结果提供给大语言模型的方法。  
优点：减少幻觉，让答案可溯源；缺点：需要构建与维护索引。  
RAG典型流程：文档采集 -> 清洗/切分 -> 向量化 -> 向量库检索 -> 将Top-K片段与问题一起喂给LLM生成答案。  
EOF  
cat > ~/rag-sanity/kb/azure_storage.md <<'EOF'  
Azure Storage 账户支持多种服务，如Blob、File、Queue、Table。  
若需Data Lake Storage Gen2能力，应选择“通用v2（General-purpose v2）”或“BlobStorage”类型并启用分层命名空间。  
EOF  

### RAG 最小验证脚本  
保存为 ~/rag-sanity/rag_sanity.py（把 model_path 改成你的 GGUF 实际路径）  

```python
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatLlamaCpp
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# 1) 路径与模型
BASE = os.path.expanduser("~/rag-sanity")
KB_DIR = os.path.join(BASE, "kb")
DB_DIR = os.path.join(BASE, "chroma")
MODEL_PATH = os.path.expanduser("~/models/Qwen3-4B-Thinking-2507-Q4_K_M.gguf")  # <--- 改成你的路径

# 2) 加载与切分
loader = DirectoryLoader(KB_DIR, glob="**/*.md", loader_cls=TextLoader, show_progress=True)
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# 3) 向量化（中文推荐 BAAI/bge-small-zh-v1.5；轻量、好用）
emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    encode_kwargs={"normalize_embeddings": True}
)

# 4) 建库（持久化，便于二次验证）
vectordb = Chroma.from_documents(chunks, emb, persist_directory=DB_DIR)
vectordb.persist()
retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# 5) LLM：走你的 llama-cpp + Qwen GGUF（GPU: n_gpu_layers=-1）
llm = ChatLlamaCpp(
    model_path=MODEL_PATH,
    n_ctx=3072,
    n_gpu_layers=-1,        # 显存不够就往下调，或把 n_ctx 调小
    temperature=0.2,
    verbose=False
)

# 6) 约束式提示：只允许依据“检索到的上下文”回答；没有命中就说“不知道”
TEMPLATE = """你是严谨的中文助手。仅依据<上下文>回答问题，禁止臆测。
若上下文不足以回答，请直接回复“我不知道”。

<上下文>
{context}
</上下文>

问题：{question}

请给出简洁中文回答。若用到了具体事实，请在文末以【出处】列出片段标题（如有）。
"""

prompt = PromptTemplate(
    template=TEMPLATE,
    input_variables=["context", "question"],
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

def ask(q: str):
    print("\n=== Q:", q)
    # 先看检索命中与相似度
    hits = retriever.get_relevant_documents(q)
    if not hits:
        print("（检索未命中）")
    else:
        print(f"检索命中 Top-{len(hits)}：")
        for i, d in enumerate(hits, 1):
            print(f"  {i}. source={d.metadata.get('source','?')}")

    # 走生成
    out = qa({"query": q})
    print("\n--- 答案 ---")
    print(out["result"].strip())

    # 源文片段
    print("\n--- 引用片段(供核对) ---")
    for i, d in enumerate(out["source_documents"], 1):
        src = d.metadata.get("source", "?")
        print(f"[{i}] {src}")
        # 只展示前120字便于阅读
        print(d.page_content[:120].replace("\n", " ") + ("..." if len(d.page_content) > 120 else ""))

if __name__ == "__main__":
    # 正样本：应当命中 rag_intro.md
    ask("请用两三句话说明什么是RAG，以及它的典型流程有哪些步骤？")

    # 正样本：应当命中 azure_storage.md
    ask("我需要开启Data Lake Storage Gen2，应该选哪种Azure存储账户类型？")

    # 负样本：知识库没写的内容，应当回答“我不知道”
    ask("太阳距离地球有多远？请给出确切公里数。")
```

### 运行
cd ~/rag-sanity  
source ~/rag-env/bin/activate  
python rag_sanity.py  

应该看到：  
每个问题上方打印了“检索命中 Top-K”及来源文件路径。  
两个正样本给出紧扣 KB 的中文答案，末尾带【出处】或你可在“引用片段”中核对。  
第三个负样本返回**“我不知道”**（或等价拒答），证明“缺文不编”。  