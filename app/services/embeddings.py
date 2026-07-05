from __future__ import annotations

from functools import lru_cache
from typing import Iterable
import torch  # 新增：用于检测 GPU
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from modelscope import snapshot_download  # 新增：引入魔搭极速下载通道

MODEL_ALIASES = {
    "all-minilm": "AI-ModelScope/all-MiniLM-L6-v2",
    "all-minilm-l6-v2": "AI-ModelScope/all-MiniLM-L6-v2",
    "sentence-transformers/all-minilm-l6-v2": "AI-ModelScope/all-MiniLM-L6-v2",
    "clip": "AI-ModelScope/clip-ViT-B-32",
    "clip-vit-b-32": "AI-ModelScope/clip-ViT-B-32",
    "sentence-transformers/clip-vit-b-32": "AI-ModelScope/clip-ViT-B-32",
}


class EmbeddingService:
    def __init__(self, model_name: str | None = None):
        self.model_name = self._resolve_model_name(model_name)
        self._model: SentenceTransformer | None = None
        # 检测是否拥有 4090 等显卡
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _resolve_model_name(name: str | None) -> str:
        base = name or getattr(settings, 'model_name', 'all-minilm') # 容错处理
        key = base.lower()
        if key in MODEL_ALIASES:
            return MODEL_ALIASES[key]
        return base

    @property
    # def model(self) -> SentenceTransformer:
    #     if self._model is None:
    #         self._model = SentenceTransformer(self.model_name)
    #     return self._model

    def model(self) -> SentenceTransformer:
        # 【修改 3】：懒加载机制中加入魔搭的下载逻辑
        if self._model is None:
            print(f"1. 正在通过 ModelScope 内网通道准备模型: {self.model_name} ...")
            # 把模型高速下载到本地缓存目录
            model_dir = snapshot_download(self.model_name)
            
            print("2. 从本地加载 Embedding 模型...")
            # 【修改 4】：直接读取本地路径，并强行绑定到 4090 显卡上计算
            self._model = SentenceTransformer(model_dir, device=self._device)
            print(f"✅ Embedding 模型已加载到计算设备: 🚀 {self._device.upper()} 🚀")
            
        return self._model    


    def embed_documents(self, texts: Iterable[str]) -> np.ndarray:
        embeddings = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
        return embeddings.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        embedding = self.embed_documents([query])
        return embedding.reshape(1, -1)


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


if __name__ == "__main__":
    service = EmbeddingService("clip")
    vector = service.embed_query("machine learning is a data driven application")
    print(vector.shape)


