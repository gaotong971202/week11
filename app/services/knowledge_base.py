from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
from pymilvus import MilvusClient

from app.core.config import settings


@dataclass
class KnowledgeBase:
    index_path: Path | None = None
    metadata_path: Path | None = None
    client: MilvusClient | None = field(init=False, default=None)
    _rerank_model: object | None = field(init=False, default=None)
    _rerank_tokenizer: object | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.connect()

    def connect(self) -> None:
        if self.client is not None:
            return
        self.client = MilvusClient(settings.mivlus_host)
        ## 删库
        # if self.client.has_collection(settings.collection_name):
        #     self.client.drop_collection(settings.collection_name)
        # print('清空数据')
        if not self.client.has_collection(settings.collection_name):
            self.client.create_collection(
                collection_name=settings.collection_name,
                dimension=settings.dim,
            )
        print('create collections')

    def save(self, data) -> None:
        self.connect()
        self.client.insert(
            collection_name=settings.collection_name,
            data=data,
        )

    # def _ensure_rerank_model(self) -> None:
    #     if self._rerank_model is not None and self._rerank_tokenizer is not None:
    #         return
    #     from transformers import AutoModelForSequenceClassification, AutoTokenizer

    #     self._rerank_tokenizer = AutoTokenizer.from_pretrained(settings.rerank_model_name)
    #     self._rerank_model = AutoModelForSequenceClassification.from_pretrained(settings.rerank_model_name)
    #     self._rerank_model.eval()


    def _ensure_rerank_model(self) -> None:
        if self._rerank_model is not None and self._rerank_tokenizer is not None:
            return
            
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from modelscope import snapshot_download  # 引入魔搭高速下载器
        import torch

        # 强制指定为魔搭专属的模型 ID
        model_id = "AI-ModelScope/bge-reranker-v2-m3"
        print(f"正在通过 ModelScope 内网通道准备 Reranker 模型: {model_id} ...")
        
        # 1. 走阿里云内网高速下载，彻底断绝网络超时！
        model_dir = snapshot_download(model_id)
        
        # 2. 从刚刚下载好的本地硬盘加载
        self._rerank_tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._rerank_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        
        # 3. 把重排模型搬到 4090 显卡上
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._rerank_model.to(self._device)
        self._rerank_model.eval()
        print(f"✅ Reranker 模型已成功加载到: 🚀 {self._device.upper()} 🚀")



    def rerank(self, query: str, candidates: List[str]) -> List[float]:
        if not candidates:
            return []
        import torch

        self._ensure_rerank_model()
        pairs = [[query, candidate] for candidate in candidates]
        with torch.no_grad():
            inputs = self._rerank_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            # 【确保有这一行】：把重排的试卷也搬到 4090 显卡上！
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            scores = self._rerank_model(**inputs, return_dict=True).logits.view(-1).float()
            return scores.tolist()

    def query(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        query_text: str | None = None,
    ):
        self.connect()
        
        # ==================================================
        # 【关键修复】：在 search 之前，强制把集合加载到内存中！
        # ==================================================
        print(f"正在将集合 {settings.collection_name} 加载至显存/内存...")
        self.client.load_collection(collection_name=settings.collection_name)
        
        coarse_limit = top_k
        if query_text is not None:
            coarse_limit = max(getattr(settings, 'rerank_candidates', 10), top_k)
            
        # 1. 粗排 (Milvus) —— 此时已经 load 过了，绝对不会再报错！
        results = self.client.search(
            collection_name=settings.collection_name,
            data=[embedding],
            limit=coarse_limit,
            search_params={"metric_type": "COSINE", "params": {}},
            output_fields=["title", "ask", "question", "department"],
        )
        if not results:
            return results
        if query_text is None:
            if coarse_limit == top_k:
                return results
            trimmed_results = []
            for hits in results:
                trimmed_results.append(hits[:top_k])
            return trimmed_results
        hits = results[0]
        if not hits:
            return results
        candidates: List[str] = []
        for hit in hits:
            entity = hit.get("entity") or {}
            text = (
                entity.get("text")
                or entity.get("question")
                or entity.get("ask")
                or entity.get("title")
                or ""
            )
            candidates.append(text)
        scores = self.rerank(query_text, candidates)
        scored_hits = []
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)
            scored_hits.append(hit)
        scored_hits.sort(key=lambda item: item["rerank_score"], reverse=True)
        return [scored_hits[:top_k]]

    def hybrid_search(self, query: str):
        return None


if __name__ == "__main__":
    import os
    import csv
    from app.services.embeddings import EmbeddingService
    from app.core.config import settings  # 确保导入了 settings

    # ==========================================
    # 【强制更新配置】：为新的 768 维模型建一张新表！
    # ==========================================
    settings.collection_name = "MEDICINE_KG_BGE"  # 换个新名字，让 Milvus 重新建表
    settings.dim = 768                            # BGE-base 的标准维度
    
    # 启用顶流中文向量模型
    es = EmbeddingService("BAAI/bge-base-zh-v1.5")
    

    # 1. 确认好你的云端文件路径
    path = './data/me/儿科5-14000.csv'
    
    datas = list()
    

    # 2. 先做一个基础的“体检”
    if not os.path.exists(path):
        print(f"❌ 严重错误：找不到文件 {path} ！\n请检查左侧目录树，确认文件是否已经上传到了这个位置。")
    else:
        print(f"✅ 找到文件，大小为: {os.path.getsize(path)} 字节")
        
        # 3. 终极多重编码+容错读取
        try:
            with open(path, 'r', encoding='utf-8-sig') as r:
                reader = csv.reader(r)
                for item in reader:
                    datas.append(item)
            print("✅ 成功使用 utf-8-sig 编码读取文件！")
        except UnicodeDecodeError:
            print("⚠️ utf-8-sig 失败，尝试最全中文编码 gb18030...")
            datas.clear() 
            try:
                with open(path, 'r', encoding='gb18030') as r:
                    reader = csv.reader(r)
                    for item in reader:
                        datas.append(item)
                print("✅ 成功使用 gb18030 编码读取文件！")
            except UnicodeDecodeError:
                print("⚠️ 依然遇到顽固乱码！开启【强制推土机】模式，忽略错误字符...")
                datas.clear()
                with open(path, 'r', encoding='utf-8', errors='ignore') as r:
                    reader = csv.reader(r)
                    for item in reader:
                        datas.append(item)
                print("✅ 强行读取完毕！(极少数乱码字符已被跳过)")
        except Exception as e:
            print(f"❌ 发生了意料之外的读取错误: {e}")

        # ==========================================
        # 存入 Milvus 数据库
        # ==========================================
        processed_data = list()
        already_inserts = set()

        # 测试阶段先拿 1000 条数据跑通
        for idx, data in enumerate(datas[1:1000]):
            if data[0] in already_inserts:
                continue
            else:
                already_inserts.add(data[0])

            processed_data.append(
                {
                    "id": idx,
                    'department': data[0],
                    "title": data[1],
                    "ask": data[2],
                    "question": data[3],
                    "vector": es.embed_query(data[1])[0]
                }
            )

        kg = KnowledgeBase()
        

        
        if processed_data:
        # 下面这两行必须比 if 再往右缩进 4 个空格！
            print(f'正在将 {len(processed_data)} 条数据存入 Milvus...')
            kg.save(processed_data)
        
            kg.client.close()
            kg.client = None
            print("✅ 数据存储完毕！已主动重置数据库连接，防止 gRPC 踢人。")


    # ==========================================
    # 开始测试 RAG 检索流程（粗排 + 精排）
    # ==========================================
    print("\n" + "="*30 + "\n开始双路检索测试...\n" + "="*30)
    query = '孩童肥胖如何医治'
    
    # 【关键修复 2】：必须同时传入向量(embedding)和原文本(query_text)！
    query_vector = es.embed_query(query)[0]
    results = kg.query(embedding=query_vector, query_text=query, top_k=5)
    
    cadidates = []
    if results and results[0]:
        for item in results[0]:
            # 获取分数
            score = item.get('rerank_score', item.get('distance'))
            
            # 【关键修改】：安全获取 entity 字典
            entity = item.get('entity', {})
            
            # 使用 .get() 方法，如果找不到 'title'，就默认显示 '无标题'，绝不崩溃！
            title = entity.get('title', '无标题')
            ask = entity.get('ask', '无提问')
            
            print(f"得分: {score:.4f} | 标题: {title} | 提问: {ask}")
            
            cadidates.append(title)
            
    print("\n最终精选出的候选内容:", cadidates)
    


