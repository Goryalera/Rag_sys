"""Streamlit interface for the Financial RAG assistant.

Run with:  ``streamlit run financial_rag/ui/streamlit_app.py``
"""

import streamlit as st

from financial_rag.generation.generator import AnswerGenerator
from financial_rag.retrieval.filters import normalize_filters
from financial_rag.retrieval.pipeline import RetrieverPipeline
from financial_rag.utils import format_source

st.set_page_config(page_title="Financial RAG Assistant", page_icon="📊", layout="wide")


@st.cache_resource
def load_retriever() -> RetrieverPipeline:
    return RetrieverPipeline()


@st.cache_resource
def load_generator() -> AnswerGenerator:
    return AnswerGenerator()


try:
    retriever = load_retriever()
    generator = load_generator()
except Exception as error:  # noqa: BLE001 - surface setup errors in the UI
    st.error(str(error))
    st.stop()


st.title("Финансовый RAG-ассистент")
st.write(
    "Задайте вопрос по фрагментам годовых финансовых отчетов. "
    "Система найдет релевантные источники и сформирует ответ на основе документов."
)

with st.sidebar:
    st.header("Фильтры")
    topic = st.selectbox(
        "Тема",
        [
            "Все",
            "revenue_sales",
            "profitability",
            "expenses_costs",
            "cash_flow_liquidity",
            "debt_liabilities",
            "segments_geography",
        ],
    )
    company = st.text_input("Компания / тикер", value="")
    year = st.text_input("Год", value="")
    role = st.selectbox("Роль документа", ["Все", "target", "distractor"])

question = st.text_input(
    "Ваш вопрос",
    placeholder="Например: what is the gross profit margin for 2006?",
)

if st.button("Получить ответ") and question:
    with st.spinner("Ищу релевантные фрагменты..."):
        filters = normalize_filters(
            topic=topic,
            company=company or None,
            year=year or None,
            role=role,
        )
        sources = retriever.retrieve(question=question, metadata_filters=filters)

    with st.spinner("Генерирую ответ..."):
        result = generator.generate(question=question, sources=sources)

    st.subheader("Ответ")
    st.write(result.answer)

    st.subheader("Источники")
    for i, source_chunk in enumerate(result.sources, start=1):
        label = format_source(source_chunk.metadata)
        rerank_score = source_chunk.rerank_score or 0.0
        with st.expander(f"{i}. {label} | rerank: {rerank_score:.3f}"):
            st.write(source_chunk.text)
            st.json(source_chunk.metadata)
