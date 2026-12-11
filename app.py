import streamlit as st
import pandas as pd
import altair as alt

st.set_page_config(page_title="Анализ инференса Airbnb", layout="wide")
st.title("Анализ предсказаний")

old_file = st.file_uploader("Базовая выборка", type="csv", key="old")
new_file = st.file_uploader("Новая выборка", type="csv", key="new")

if not old_file and not new_file:
    st.info("Загрузите CSV с колонкой predicted_price")
    st.stop()

frames = []
for name, f in (("baseline", old_file), ("new", new_file)):
    if f:
        df = pd.read_csv(f)
        df["sample"] = name
        frames.append(df)
data = pd.concat(frames, ignore_index=True)

if "predicted_price" not in data.columns:
    st.error("В CSV нужна колонка predicted_price")
    st.stop()

st.subheader("Сводка")
st.write(data.groupby("sample")["predicted_price"].describe())

st.subheader("Распределение предсказаний")
hist = (
    alt.Chart(data)
    .mark_bar(opacity=0.6)
    .encode(
        x=alt.X("predicted_price:Q", bin=alt.Bin(maxbins=50)),
        y="count():Q",
        color="sample:N",
    )
)
st.altair_chart(hist, use_container_width=True)

st.subheader("Сравнение выборок")
st.altair_chart(
    alt.Chart(data).mark_boxplot().encode(
        x="sample:N", y="predicted_price:Q", color="sample:N"
    ),
    use_container_width=True,
)

if "actual_price" in data.columns:
    st.subheader("Метрики MAE")
    mae = (
        data.assign(err=(data["actual_price"] - data["predicted_price"]).abs())
            .groupby("sample")["err"].mean()
    )
    st.write(mae)