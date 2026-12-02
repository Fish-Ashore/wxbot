"""微信 AI 客服机器人（wechatauto-replica + 本地知识库 + DeepSeek）。

模块划分：
    settings   配置加载（config.toml + .env）
    textutil   文本清洗、中文分词、切块
    knowledge  知识文件加载（md/txt/docx/pdf/xlsx/csv → 片段）
    index      BM25 倒排索引
    retriever  检索、FAQ 精确匹配、同义词扩展
    prompt     提示词构造
    llm        DeepSeek（OpenAI 兼容）客户端
    wechat_bot 微信收发闭环
    cli        子命令入口
"""
from __future__ import annotations

__version__ = "0.1.0"
