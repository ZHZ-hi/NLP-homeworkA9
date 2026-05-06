# 细粒度情感分析与舆情监测 Web 平台

这是一个基于 Streamlit 的情感分析实验项目，用于把中文商品评论转化为情感极性、置信度和舆情统计图表。应用优先使用 Hugging Face 轻量情感分析模型，若模型加载失败则自动启用中文关键词规则兜底，保证 Streamlit Cloud 演示稳定。

## 功能模块

1. 单文本情感分析
   - 输入中文商品评论。
   - 输出 Positive / Negative / Neutral。
   - 使用 Plotly 仪表盘展示置信度。

2. 显式情感 vs 隐式情感
   - 对比直接褒贬词和客观事实暗含态度的表达。
   - 观察小型模型对隐式负面表达的识别能力。

3. 舆情挖掘仪表盘
   - 自动生成 10-15 条模拟商品评价。
   - 批量分析并统计情感分布。
   - 使用饼图展示整体口碑比例。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

首次运行需要下载模型：

```text
lxyuan/distilbert-base-multilingual-cased-sentiments-student
```

模型会缓存到项目目录下的 `hf_cache`，避免系统用户缓存目录权限问题。如果本地模型缓存加载失败，应用会自动尝试 Hugging Face Inference API；API 会先尝试课程示例模型，再尝试三分类中文备援模型 `yiyanghkust/finbert-tone-chinese`。如果 API 也不可用，则切换到规则兜底模式。

如需提高 Hugging Face API 的稳定性，可以在本地环境变量或 Streamlit Cloud Secrets 中配置：

```text
HF_TOKEN=你的 Hugging Face Access Token
```

## Streamlit Cloud 部署

1. 将本项目上传到 GitHub 仓库。
2. 登录 Streamlit Cloud，选择该仓库。
3. Main file path 填写：

```text
app.py
```

4. 确认仓库根目录包含 `requirements.txt`。
5. 点击 Deploy，等待依赖安装和应用启动。

## 实验观察要点

- 明显好评通常会得到 Positive，并显示较高置信度。
- 明显差评通常会得到 Negative，仪表盘颜色和数值会随之变化。
- 隐式负面表达不一定包含明显情感词，小型模型可能识别不稳定。
- 置信度能帮助判断模型是否足够确定，低置信度样本适合进入人工复核。
- 批量舆情统计可以把单句分类扩展成宏观口碑比例，为产品改进、客服响应和危机预警提供线索。
