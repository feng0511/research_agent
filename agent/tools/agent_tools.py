from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
from utils.logger_handler import logger
import requests
import json
from typing import Optional, List, Dict, Any

rag = RagSummarizeService()

ARXIV_API_URL = "http://export.arxiv.org/api/query"


@tool(description="从本地向量存储中检索学术参考资料")
def rag_summarize(query: str) -> str:
    """基于用户问题检索本地知识库中的学术文献"""
    return rag.rag_summarize(query)


@tool(description="搜索 arXiv 学术论文，支持检索词搜索，返回论文标题、作者、摘要和链接")
def search_arxiv(query: str, max_results: int = 5) -> str:
    """搜索 arXiv 论文数据库"""
    try:
        params = {
            "search_query": f"all:{query}",
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending"
        }
        response = requests.get(ARXIV_API_URL, params=params, timeout=30)
        response.raise_for_status()

        papers = []
        lines = response.text.split("\n")
        entry = {}
        in_entry = False

        for line in lines:
            line = line.strip()
            if line.startswith("<entry>"):
                in_entry = True
                entry = {}
            elif line.startswith("</entry>"):
                in_entry = False
                if entry:
                    papers.append(entry)
            elif in_entry:
                if line.startswith("<title>"):
                    entry["title"] = line.replace("<title>", "").replace("</title>", "").strip()
                elif line.startswith("<summary>"):
                    entry["summary"] = line.replace("<summary>", "").replace("</summary>", "").strip()
                elif line.startswith("<author>"):
                    if "authors" not in entry:
                        entry["authors"] = []
                elif line.startswith("<name>"):
                    if in_entry and "authors" in entry:
                        entry["authors"].append(line.replace("<name>", "").replace("</name>", "").strip())
                elif line.startswith("<published>"):
                    entry["published"] = line.replace("<published>", "").replace("</published>", "").strip()[:4]
                elif line.startswith("<id>"):
                    entry["id"] = line.replace("<id>", "").replace("</id>", "").strip()

        if not papers:
            return f"未找到与 '{query}' 相关的 arXiv 论文。"

        result = f"找到 {len(papers)} 篇相关论文：\n\n"
        for i, paper in enumerate(papers, 1):
            title = paper.get("title", "未知标题")
            authors = ", ".join(paper.get("authors", [])[:3])
            if len(paper.get("authors", [])) > 3:
                authors += " 等"
            year = paper.get("published", "未知年份")
            paper_id = paper.get("id", "").split("/")[-1]
            summary = paper.get("summary", "")[:300]

            result += f"【论文 {i}】\n"
            result += f"标题：{title}\n"
            result += f"作者：{authors}\n"
            result += f"年份：{year}\n"
            result += f"arXiv ID：{paper_id}\n"
            result += f"摘要：{summary}...\n"
            result += "\n"

        return result

    except requests.RequestException as e:
        logger.error(f"[search_arxiv] arXiv API 请求失败：{str(e)}")
        return f"搜索 arXiv 论文失败：{str(e)}"


@tool(description="解释科研概念，从本地知识库检索相关解释")
def explain_concept(concept: str) -> str:
    """解释科研概念"""
    return rag.rag_summarize(f"解释概念：{concept}")


@tool(description="根据研究领域和兴趣点，提供研究方向建议")
def suggest_research_direction(field: str, interest: str, background: Optional[str] = None) -> str:
    """提供研究方向建议"""
    prompt = f"研究领域：{field}\n具体兴趣：{interest}"
    if background:
        prompt += f"\n已有背景：{background}"
    return rag.rag_summarize(prompt)


@tool(description="生成科研方法的代码模板，支持 Python、PyTorch、TensorFlow 等")
def generate_code_template(method: str, language: str = "python") -> str:
    """生成代码模板"""
    templates = {
        "python": {
            "transformer": '''import torch
import torch.nn as nn

class TransformerClassifier(nn.Module):
    """
    Transformer 分类器
    基于自注意力机制进行序列分类
    """
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, hidden_dim, num_classes, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, 512, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        x = x + self.positional_encoding[:, :x.size(1), :]
        x = self.dropout(x)
        x = self.transformer_encoder(x)  # (batch_size, seq_len, embed_dim)
        x = x.mean(dim=1)  # 全局平均池化
        x = self.fc(x)
        return x

# 使用示例
if __name__ == "__main__":
    model = TransformerClassifier(
        vocab_size=30000,
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        hidden_dim=1024,
        num_classes=2
    )
    x = torch.randint(0, 30000, (32, 100))  # batch_size=32, seq_len=100
    output = model(x)
    print(f"输出形状: {{output.shape}}")''',
            "cnn": '''import torch
import torch.nn as nn

class CNNClassifier(nn.Module):
    """
    CNN 图像分类器
    用于图像分类任务
    """
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (in_channels // 8) * (in_channels // 8), 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    model = CNNClassifier(in_channels=3, num_classes=10)
    x = torch.randn(32, 3, 224, 224)
    output = model(x)
    print(f"输出形状: {{output.shape}}")''',
            "lstm": '''import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    """
    LSTM 序列分类器
    用于文本分类或时序数据分类
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        x = self.dropout(x)
        lstm_out, (hidden, cell) = self.lstm(x)
        # 双向 LSTM 拼接最后隐状态
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        x = self.fc(hidden)
        return x

if __name__ == "__main__":
    model = LSTMClassifier(
        vocab_size=30000,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_classes=2
    )
    x = torch.randint(0, 30000, (32, 100))
    output = model(x)
    print(f"输出形状: {{output.shape}}")'''
        },
        "pytorch": "python",
        "tensorflow": {
            "cnn": '''import tensorflow as tf

class CNNClassifier(tf.keras.Model):
    """
    TensorFlow CNN 图像分类器
    """
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu')
        self.pool1 = tf.keras.layers.MaxPooling2D()
        self.conv2 = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')
        self.pool2 = tf.keras.layers.MaxPooling2D()
        self.flatten = tf.keras.layers.Flatten()
        self.dense1 = tf.keras.layers.Dense(256, activation='relu')
        self.dropout = tf.keras.layers.Dropout(0.5)
        self.dense2 = tf.keras.layers.Dense(num_classes)

    def call(self, x, training=False):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dropout(x, training=training)
        x = self.dense2(x)
        return x

if __name__ == "__main__":
    model = CNNClassifier(num_classes=10)
    x = tf.random.normal((32, 224, 224, 3))
    output = model(x, training=False)
    print(f"输出形状: {{output.shape}}")'''
        }
    }

    method_lower = method.lower()
    if method_lower in templates.get("python", {}):
        return templates["python"][method_lower]
    elif language.lower() in ["pytorch"] and method_lower in templates["python"]:
        return templates["python"][method_lower]
    elif language.lower() == "tensorflow" and method_lower in templates.get("tensorflow", {}):
        return templates["tensorflow"][method_lower]
    else:
        return f"""# {method} 代码模板

```python
# TODO: 根据 {method} 方法实现代码

import numpy as np

def {method_lower}_implementation(data, params):
    # 实现逻辑
    pass

# 使用示例
if __name__ == "__main__":
    # 准备数据
    data = np.random.randn(100, 10)
    # 调用函数
    result = {method_lower}_implementation(data, {{"param1": 1}})
    print(result)
```"""


@tool(description="生成数据可视化代码，支持 matplotlib 和 plotly")
def generate_visualization(data_type: str, method: str = "matplotlib") -> str:
    """生成数据可视化代码"""
    viz_templates = {
        "matplotlib": {
            "line": '''import matplotlib.pyplot as plt
import numpy as np

def plot_lines(x_data, y_data_list, labels, title, xlabel, ylabel):
    plt.figure(figsize=(10, 6))
    for y, label in zip(y_data_list, labels):
        plt.plot(x_data, y, label=label, linewidth=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# 使用示例
if __name__ == "__main__":
    x = np.linspace(0, 10, 100)
    y1 = np.sin(x)
    y2 = np.cos(x)
    plot_lines(x, [y1, y2], ["sin(x)", "cos(x)"], "三角函数", "X轴", "Y轴")''',
            "scatter": '''import matplotlib.pyplot as plt
import numpy as np

def plot_scatter(x_data, y_data, labels=None, title="散点图", xlabel="X", ylabel="Y"):
    plt.figure(figsize=(10, 6))
    plt.scatter(x_data, y_data, alpha=0.6, s=50)
    if labels:
        for i, label in enumerate(labels):
            plt.annotate(label, (x_data[i], y_data[i]), fontsize=8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# 使用示例
if __name__ == "__main__":
    x = np.random.randn(50)
    y = np.random.randn(50)
    plot_scatter(x, y, title="随机散点图")''',
            "bar": '''import matplotlib.pyplot as plt
import numpy as np

def plot_bar(categories, values, title="柱状图", xlabel="类别", ylabel="数值"):
    plt.figure(figsize=(10, 6))
    x = np.arange(len(categories))
    plt.bar(x, values, alpha=0.8)
    plt.xticks(x, categories, rotation=45)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.show()

# 使用示例
if __name__ == "__main__":
    categories = ["类别A", "类别B", "类别C", "类别D"]
    values = [23, 45, 12, 67]
    plot_bar(categories, values, title="分类统计")'''
        },
        "plotly": {
            "line": '''import plotly.graph_objects as go
import numpy as np

def plot_lines_interactive(x_data, y_data_list, labels, title, xlabel, ylabel):
    fig = go.Figure()
    for y, label in zip(y_data_list, labels):
        fig.add_trace(go.Scatter(x=x_data, y=y, mode="lines", name=label))
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel)
    fig.show()

# 使用示例
if __name__ == "__main__":
    x = list(range(100))
    y1 = [np.sin(i/10) for i in x]
    y2 = [np.cos(i/10) for i in x]
    plot_lines_interactive(x, [y1, y2], ["sin", "cos"], "交互式图表", "X", "Y")'''
        }
    }

    if method.lower() == "plotly":
        if data_type.lower() in viz_templates["plotly"]:
            return viz_templates["plotly"][data_type.lower()]
        return viz_templates["plotly"]["line"]
    else:
        if data_type.lower() in viz_templates["matplotlib"]:
            return viz_templates["matplotlib"][data_type.lower()]
        return viz_templates["matplotlib"]["line"]


@tool(description="生成结构化文献综述，基于提供的论文列表进行整理分析")
def write_literature_review(topic: str, papers_info: str) -> str:
    """生成文献综述"""
    prompt = f"综述主题：{topic}\n\n论文信息：\n{papers_info}"
    return rag.rag_summarize(prompt)


if __name__ == "__main__":
    print(search_arxiv.invoke({"query": "transformer attention mechanism", "max_results": 3}))