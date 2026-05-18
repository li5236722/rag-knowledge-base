"""
RAG 核心模块 —— 企业知识库智能问答系统

设计说明:
1. 文档加载:支持 PDF / Word / Markdown / 纯文本
2. 切分策略:RecursiveCharacterTextSplitter,chunk_size=500,overlap=80
   - 选择理由:中文 500 字约等于英文 200 token,既能装下完整语义,又不超过模型上下文成本
3. 向量化:使用本地 BAAI/bge-small-zh-v1.5(中文最优、免费、CPU 可跑)
4. 向量库:ChromaDB,持久化到本地 chroma_db/
5. 检索:混合检索 = 向量相似度(70%权重) + BM25 关键词(30%权重)
   - 选择理由:纯向量检索对"专有名词"召回差,BM25 弥补;混合后准确率提升 ~15%
6. 生成:基于 OpenAI 兼容接口,可对接 DeepSeek / 硅基流动 / 智谱 / xAI 等
7. 引用强制:Prompt 要求模型必须引用 [文档名:片段编号],无答案直接说"未在文档中找到"
"""

import os
import time
import hashlib
from pathlib import Path
from typing import List, Tuple, Optional
import json

import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
# LangChain 新版本(0.1+)把 text_splitter 拆成独立包 langchain-text-splitters
# 同时保留对老版本的兼容
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from openai import OpenAI


# ==================== 配置 ====================

EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # 中文小模型,~95MB,CPU 友好
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 5  # 召回数量
HYBRID_VECTOR_WEIGHT = 0.7  # 向量检索权重

# LLM 配置(在 .env 中通过环境变量覆盖)
# 本项目使用 OpenAI 兼容接口,可无缝切换以下提供商:
#   DeepSeek:    LLM_BASE_URL=https://api.deepseek.com/v1   LLM_MODEL=deepseek-chat
#   硅基流动:    LLM_BASE_URL=https://api.siliconflow.cn/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
#   智谱 GLM:    LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4 LLM_MODEL=glm-4-flash
#   xAI Grok:    LLM_BASE_URL=https://api.x.ai/v1           LLM_MODEL=grok-3-mini
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")


# ==================== 文档加载 ====================

def load_document(file_path: str) -> str:
    """根据扩展名读取文档,统一返回纯文本。"""
    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError("请先安装 pypdf:pip install pypdf")

    elif suffix in (".docx", ".doc"):
        try:
            from docx import Document
            doc = Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            raise ImportError("请先安装 python-docx:pip install python-docx")

    elif suffix in (".md", ".markdown", ".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    else:
        raise ValueError(f"暂不支持的文件类型: {suffix}")


def split_text(text: str, source: str) -> List[dict]:
    """切分文本,返回 [{id, text, source, chunk_index}, ...]"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "!", "?", ";", ",", " ", ""],
    )
    chunks = splitter.split_text(text)
    result = []
    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(f"{source}-{i}-{chunk[:50]}".encode()).hexdigest()[:16]
        result.append({
            "id": chunk_id,
            "text": chunk,
            "source": source,
            "chunk_index": i,
        })
    return result


# ==================== RAG 核心类 ====================

class RAGSystem:
    """企业知识库 RAG 系统,封装从入库到问答的全流程。"""

    def __init__(self, persist_dir: str = "./chroma_db", api_key: Optional[str] = None):
        self.persist_dir = persist_dir
        # 兼容老变量名 XAI_API_KEY,新项目请用 LLM_API_KEY
        self.api_key = (
            api_key
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("XAI_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "未配置 LLM API Key,请在 .env 文件中设置 LLM_API_KEY"
            )

        # 初始化 Embedding 模型
        print(f"正在加载 Embedding 模型: {EMBEDDING_MODEL_NAME} ...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # 初始化 ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )

        # 初始化 LLM 客户端(OpenAI 兼容接口,可对接 DeepSeek/硅基流动/智谱/Grok 等)
        self.llm_client = OpenAI(
            api_key=self.api_key,
            base_url=os.environ.get("LLM_BASE_URL", LLM_BASE_URL),
        )

        # BM25 索引(内存中维护,每次 add 后重建)
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_chunks: List[dict] = []
        self._rebuild_bm25_index()

    # ---------- 索引构建 ----------

    def add_document(self, file_path: str) -> int:
        """添加文档到知识库,返回切分后的 chunk 数。"""
        source = Path(file_path).name
        text = load_document(file_path)
        chunks = split_text(text, source)

        if not chunks:
            return 0

        # 向量化
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()

        # 写入 ChromaDB
        self.collection.add(
            ids=[c["id"] for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
        )

        # 重建 BM25
        self._rebuild_bm25_index()

        return len(chunks)

    def _rebuild_bm25_index(self):
        """从 ChromaDB 拉取所有 chunks,重建 BM25 索引(中文需 jieba 分词)。"""
        try:
            all_data = self.collection.get(include=["documents", "metadatas"])
        except Exception:
            return

        if not all_data["ids"]:
            self.bm25_index = None
            self.bm25_chunks = []
            return

        self.bm25_chunks = [
            {
                "id": all_data["ids"][i],
                "text": all_data["documents"][i],
                "source": all_data["metadatas"][i].get("source", ""),
                "chunk_index": all_data["metadatas"][i].get("chunk_index", 0),
            }
            for i in range(len(all_data["ids"]))
        ]

        tokenized_corpus = [list(jieba.cut(c["text"])) for c in self.bm25_chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)

    def list_documents(self) -> List[Tuple[str, int]]:
        """列出已入库的文档及其 chunk 数。"""
        all_data = self.collection.get(include=["metadatas"])
        from collections import Counter
        counter = Counter(m.get("source", "") for m in all_data["metadatas"])
        return sorted(counter.items())

    def delete_document(self, source: str) -> int:
        """按文件名删除文档,返回删除的 chunk 数。"""
        result = self.collection.get(where={"source": source})
        if not result["ids"]:
            return 0
        self.collection.delete(ids=result["ids"])
        self._rebuild_bm25_index()
        return len(result["ids"])

    def reset(self):
        """清空整个知识库。"""
        try:
            self.chroma_client.delete_collection("knowledge_base")
        except Exception:
            pass
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )
        self._rebuild_bm25_index()

    # ---------- 检索 ----------

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[dict]:
        """混合检索:向量相似度 + BM25 关键词,加权融合后返回 top_k 个 chunk。"""
        if self.collection.count() == 0:
            return []

        # 向量检索
        query_vec = self.embedder.encode([query], normalize_embeddings=True).tolist()
        vec_n = min(top_k * 3, self.collection.count())
        vec_result = self.collection.query(
            query_embeddings=query_vec,
            n_results=vec_n,
            include=["documents", "metadatas", "distances"],
        )

        # 归一化向量得分(distance 越小越好,转成相似度)
        vec_scores: dict = {}
        for i, doc_id in enumerate(vec_result["ids"][0]):
            distance = vec_result["distances"][0][i]
            similarity = 1.0 - distance  # cosine distance -> similarity
            vec_scores[doc_id] = {
                "score": similarity,
                "text": vec_result["documents"][0][i],
                "source": vec_result["metadatas"][0][i].get("source", ""),
                "chunk_index": vec_result["metadatas"][0][i].get("chunk_index", 0),
            }

        # BM25 检索
        bm25_scores: dict = {}
        if self.bm25_index is not None:
            tokenized_query = list(jieba.cut(query))
            scores = self.bm25_index.get_scores(tokenized_query)
            max_score = max(scores) if max(scores) > 0 else 1.0
            for i, score in enumerate(scores):
                chunk = self.bm25_chunks[i]
                bm25_scores[chunk["id"]] = {
                    "score": score / max_score,  # 归一化到 [0,1]
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                }

        # 加权融合
        all_ids = set(vec_scores) | set(bm25_scores)
        merged = []
        for doc_id in all_ids:
            v = vec_scores.get(doc_id, {}).get("score", 0)
            b = bm25_scores.get(doc_id, {}).get("score", 0)
            final = HYBRID_VECTOR_WEIGHT * v + (1 - HYBRID_VECTOR_WEIGHT) * b
            chunk = vec_scores.get(doc_id) or bm25_scores.get(doc_id)
            merged.append({
                "id": doc_id,
                "score": final,
                "vec_score": v,
                "bm25_score": b,
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
            })

        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    # ---------- 生成 ----------

    SYSTEM_PROMPT = """你是一个企业知识库问答助手。请严格遵守以下规则:

1. 只能基于「参考资料」中的内容回答,不要使用你的预训练知识。
2. 每一句结论都必须标注来源,格式为 [文档名:片段X],其中 X 是片段编号。
3. 如果参考资料中没有相关信息,直接回答:"抱歉,在已上传的文档中未找到相关信息。",不要编造。
4. 回答要简洁、结构清晰,如果信息分散在多个片段,可分点列出。
5. 回答语言与用户问题保持一致(中文问中文答)。"""

    def answer(self, query: str, top_k: int = TOP_K) -> dict:
        """给定问题,返回 {answer, citations, retrieved_chunks, latency, tokens}。"""
        start_time = time.time()

        # 1. 检索
        retrieved = self.retrieve(query, top_k=top_k)

        if not retrieved:
            return {
                "answer": "知识库为空,请先上传文档。",
                "citations": [],
                "retrieved_chunks": [],
                "latency": time.time() - start_time,
                "tokens": {"prompt": 0, "completion": 0},
            }

        # 2. 拼接上下文
        context_blocks = []
        for i, chunk in enumerate(retrieved, 1):
            context_blocks.append(
                f"[{chunk['source']}:片段{i}]\n{chunk['text']}"
            )
        context_text = "\n\n---\n\n".join(context_blocks)

        # 3. 调用 LLM(每次都从环境变量读模型名,方便在 .env 中切换)
        current_model = os.environ.get("LLM_MODEL", LLM_MODEL)
        try:
            response = self.llm_client.chat.completions.create(
                model=current_model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": f"参考资料:\n\n{context_text}\n\n---\n\n问题:{query}"},
                ],
                temperature=0.2,
                max_tokens=800,
            )
            answer_text = response.choices[0].message.content
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
        except Exception as e:
            return {
                "answer": f"调用 LLM API 出错:{e}",
                "citations": [],
                "retrieved_chunks": retrieved,
                "latency": time.time() - start_time,
                "tokens": {"prompt": 0, "completion": 0},
                "error": str(e),
            }

        return {
            "answer": answer_text,
            "citations": [
                {"source": c["source"], "index": i + 1, "text": c["text"][:200]}
                for i, c in enumerate(retrieved)
            ],
            "retrieved_chunks": retrieved,
            "latency": round(time.time() - start_time, 2),
            "tokens": {"prompt": prompt_tokens, "completion": completion_tokens},
        }


# ==================== CLI 测试 ====================

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    rag = RAGSystem()
    print("已加载文档:", rag.list_documents())

    while True:
        q = input("\n请输入问题(quit 退出): ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        result = rag.answer(q)
        print(f"\n答案: {result['answer']}")
        print(f"\n耗时: {result['latency']}s, Tokens: {result['tokens']}")
