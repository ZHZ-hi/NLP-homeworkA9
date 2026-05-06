from __future__ import annotations

import random

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.sentiment import API_FALLBACK_MODEL, MODEL_NAME, SentimentResult, analyze_sentiment, batch_analyze


st.set_page_config(
    page_title="细粒度情感分析与舆情监测平台",
    page_icon="SA",
    layout="wide",
    initial_sidebar_state="collapsed",
)


LABEL_META = {
    "Positive": {"zh": "正向", "color": "#24d18f", "soft": "rgba(36, 209, 143, 0.16)"},
    "Negative": {"zh": "负向", "color": "#ff5f6d", "soft": "rgba(255, 95, 109, 0.16)"},
    "Neutral": {"zh": "中性", "color": "#f6c85f", "soft": "rgba(246, 200, 95, 0.16)"},
}


SAMPLE_REVIEWS = [
    "这款耳机音质太棒了，低音很稳，续航也比我预期强很多。",
    "物流很快，包装完整，客服回复也很及时，整体非常满意。",
    "屏幕显示很清晰，拍照效果自然，送给家人很合适。",
    "价格不算便宜，但功能基本够用，暂时没有明显问题。",
    "外观还可以，系统偶尔有点卡，希望后续更新能优化。",
    "续航表现一般，重度使用一天需要充两次电。",
    "手机玩游戏半小时就没电了，机身还明显发烫。",
    "在太阳底下根本看不清屏幕上的字，户外使用很难受。",
    "这屏幕画质太垃圾了，颜色偏得很厉害。",
    "用了两天扬声器就有异响，已经申请退货。",
    "拍照夜景噪点很多，和宣传图差距有点大。",
    "客服解释很耐心，但是问题处理速度比较慢。",
    "系统动画很流畅，应用切换没有明显掉帧。",
    "电池容量标得很高，实际通勤路上刷视频掉电特别快。",
    "包装盒有压痕，不过机器本身没有损坏。",
]


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --panel: rgba(12, 18, 32, 0.86);
            --line: rgba(148, 163, 184, 0.25);
            --text-soft: #9ca3af;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(36, 209, 143, 0.12), transparent 32rem),
                linear-gradient(135deg, #07111f 0%, #101827 48%, #111827 100%);
            color: #f8fafc;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
        }
        .sa-panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            margin: 0.55rem 0 1rem;
        }
        .sa-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.18);
            color: #f8fafc;
            font-size: 0.92rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
        }
        .small-note {
            color: var(--text-soft);
            font-size: 0.92rem;
            line-height: 1.65;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.4rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.22);
            padding: 0.5rem 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def make_gauge(result: SentimentResult) -> go.Figure:
    meta = LABEL_META[result.label]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(result.score * 100, 2),
            number={"suffix": "%", "font": {"size": 42, "color": "#f8fafc"}},
            title={"text": f"{result.label} / {meta['zh']} 置信度", "font": {"size": 18, "color": "#cbd5e1"}},
            gauge={
                "shape": "angular",
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8", "tickfont": {"color": "#cbd5e1"}},
                "bar": {"color": meta["color"], "thickness": 0.26},
                "bgcolor": "rgba(15, 23, 42, 0.55)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.35)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(255, 95, 109, 0.22)"},
                    {"range": [40, 70], "color": "rgba(246, 200, 95, 0.22)"},
                    {"range": [70, 100], "color": "rgba(36, 209, 143, 0.22)"},
                ],
                "threshold": {"line": {"color": "#f8fafc", "width": 3}, "thickness": 0.75, "value": result.score * 100},
            },
        )
    )
    fig.update_layout(
        height=330,
        margin={"l": 20, "r": 20, "t": 45, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Microsoft YaHei, Arial, sans-serif"},
    )
    return fig


def make_pie(df: pd.DataFrame) -> go.Figure:
    counts = df["情感标签"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=[f"{label} / {LABEL_META[label]['zh']}" for label in counts.index],
            values=counts.values,
            hole=0.46,
            marker={"colors": [LABEL_META[label]["color"] for label in counts.index], "line": {"color": "#0f172a", "width": 2}},
            textinfo="label+percent",
            pull=[0.03, 0.0, 0.03],
        )
    )
    fig.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5e7eb", "family": "Microsoft YaHei, Arial, sans-serif"},
        legend={"orientation": "h", "y": -0.08},
    )
    return fig


def result_badge(result: SentimentResult) -> None:
    meta = LABEL_META[result.label]
    source_names = {
        "huggingface": "本地 Hugging Face 模型",
        "huggingface_api": "Hugging Face Inference API",
        "rule_fallback": "规则兜底",
        "rule": "规则兜底",
        "empty": "空文本",
    }
    source_text = source_names.get(result.source, result.source)
    st.markdown(
        f"""
        <div class="sa-panel" style="border-color:{meta['color']}; background:{meta['soft']};">
            <span class="sa-chip" style="background:{meta['soft']}; border-color:{meta['color']};">
                {result.label} / {meta['zh']}
            </span>
            <span class="sa-chip">置信度 {result.score:.2%}</span>
            <span class="sa-chip">来源：{source_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if result.source == "huggingface_api":
        st.info("本地模型缓存加载失败，已自动切换到 Hugging Face Inference API。")
    elif result.source not in {"huggingface", "empty"}:
        st.warning("本地模型与 Hugging Face API 均未能完成推理，已自动使用中文关键词规则兜底，应用仍可继续演示。")


def analyze_card(title: str, text: str) -> SentimentResult:
    st.subheader(title)
    result = analyze_sentiment(text)
    result_badge(result)
    st.plotly_chart(make_gauge(result), use_container_width=True)
    return result


def render_header() -> None:
    st.title("细粒度情感分析与舆情监测 Web 平台")
    st.caption(f"Sentiment Analysis Dashboard | 本地模型：{MODEL_NAME} | API 备援：{API_FALLBACK_MODEL}")


def render_single_tab() -> None:
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.subheader("中文商品评论输入")
        text = st.text_area(
            "输入一段评论",
            value="这款耳机音质太棒了，低音很稳，续航也比我预期强很多。",
            height=170,
            label_visibility="collapsed",
        )
        st.markdown(
            """
            <div class="small-note">
            观察重点：真实业务中只看 Positive/Negative/Neutral 不够，置信度可以帮助判断模型是否“犹豫”，
            进而决定是否需要人工复核、二次采样或触发预警。
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        result = analyze_sentiment(text)
        result_badge(result)
        st.plotly_chart(make_gauge(result), use_container_width=True)


def render_explicit_implicit_tab() -> None:
    st.markdown(
        """
        <div class="sa-panel">
            <b>显式情感</b>通常包含直接的褒贬词，例如“太棒了”“很垃圾”“非常满意”。
            <br>
            <b>隐式情感</b>不一定出现情感词，而是通过客观事实暗示态度，例如“玩游戏半小时就没电了”。
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        explicit_text = st.text_area(
            "显式情感评价",
            value="这屏幕画质太垃圾了，颜色偏得很厉害。",
            height=130,
        )
        analyze_card("显式情感评价结果", explicit_text)

    with col2:
        implicit_text = st.text_area(
            "隐式客观描述",
            value="在太阳底下根本看不清屏幕上的字，户外使用很难受。",
            height=130,
        )
        analyze_card("隐式情感评价结果", implicit_text)


def build_batch_dataframe(reviews: list[str]) -> pd.DataFrame:
    results = batch_analyze(reviews)
    return pd.DataFrame(
        {
            "评论文本": reviews,
            "情感标签": [result.label for result in results],
            "中文含义": [LABEL_META[result.label]["zh"] for result in results],
            "置信度": [round(result.score, 4) for result in results],
            "分析来源": [
                "本地模型" if result.source == "huggingface" else "HF API" if result.source == "huggingface_api" else "规则兜底"
                for result in results
            ],
        }
    )


def render_dashboard_tab() -> None:
    st.markdown(
        """
        <div class="sa-panel">
            点击按钮生成模拟电商舆情数据，系统会把单句情感分析扩展为批量意见挖掘，
            用于观察产品口碑结构、负面风险和改进方向。
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "batch_reviews" not in st.session_state:
        st.session_state.batch_reviews = SAMPLE_REVIEWS[:12]

    if st.button("生成测试舆情数据", type="primary", use_container_width=True):
        sample_size = random.randint(10, 15)
        st.session_state.batch_reviews = random.sample(SAMPLE_REVIEWS, sample_size)

    df = build_batch_dataframe(st.session_state.batch_reviews)
    counts = df["情感标签"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    avg_confidence = df["置信度"].mean()

    metric_cols = st.columns(4)
    metric_cols[0].metric("样本数量", len(df))
    metric_cols[1].metric("正向评论", int(counts["Positive"]))
    metric_cols[2].metric("负向评论", int(counts["Negative"]))
    metric_cols[3].metric("平均置信度", f"{avg_confidence:.1%}")

    chart_col, table_col = st.columns([0.9, 1.1], gap="large")
    with chart_col:
        st.plotly_chart(make_pie(df), use_container_width=True)
    with table_col:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={"置信度": st.column_config.ProgressColumn("置信度", min_value=0, max_value=1, format="%.2f")},
        )

    negative_rows = df[df["情感标签"] == "Negative"]
    if not negative_rows.empty:
        st.markdown("#### 负面舆情线索")
        st.write("、".join(negative_rows["评论文本"].head(3).tolist()))


def main() -> None:
    inject_css()
    render_header()
    tab_single, tab_compare, tab_dashboard = st.tabs(
        ["单文本情感分析", "显式 vs 隐式情感", "舆情挖掘仪表盘"]
    )
    with tab_single:
        render_single_tab()
    with tab_compare:
        render_explicit_implicit_tab()
    with tab_dashboard:
        render_dashboard_tab()


if __name__ == "__main__":
    main()
