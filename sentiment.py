"""中文商品评论文本清洗与分词模块（供离线训练与在线预测共享，确保口径一致）。"""

import re
import unicodedata
from pathlib import Path

import jieba

# 项目根目录与离线训练产物目录
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
# 极简自定义停用词表（23个高频虚词/代词/语气词）：刻意保留“不、没、很、太、但是”等情感极性反转与程度词
STOP = set("的 了 啊 呢 吧 哦 啦 也 和 与 及 是 在 就 都 我 你 他 它 我们 这个 那个 一个".split())


def clean(text):
    """文本规范化：NFKC 兼容规范化、转小写、去除 URL 与 HTML 标签，仅保留基本汉字/字母/数字。"""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"https?://[a-z0-9./?&=%_:-]+|<[^>]+>", " ", text)
    return re.sub(r"[^一-鿿a-z0-9]+", " ", text).strip()


def tokenize(text):
    """使用 jieba 精确模式切分清洗后的文本，过滤空白与停用词，返回空格分隔词序列。"""
    return " ".join(word for word in jieba.lcut(clean(text))
                    if word.strip() and word not in STOP)
