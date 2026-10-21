from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# When Streamlit runs this file directly, the project root may be missing from
# sys.path. Insert it explicitly so absolute package imports keep working.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ecg_hci.visualization import figure_to_png_bytes
from ecg_hci.viewer import (
    build_prediction_table,
    get_window_signals,
    load_cnn_run_context,
    plot_subject_probabilities,
    plot_window_signals,
)


LABEL_RU = {
    "non_stress": "без стресса",
    "stress": "стресс",
    "baseline": "базовое состояние",
    "amusement": "развлечение",
    "meditation": "медитация",
}
SPLIT_RU = {
    "train": "обучение",
    "val": "валидация",
    "test": "тест",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset-dir", type=Path, default=Path("WESAD"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/cnn"))
    return parser.parse_args()


def ru_label(label: str) -> str:
    return LABEL_RU.get(label, label)


@st.cache_resource(show_spinner=False)
def get_context(dataset_dir: str, run_dir: str):
    return load_cnn_run_context(dataset_dir, run_dir)


@st.cache_data(show_spinner=False)
def get_prediction_frame(dataset_dir: str, run_dir: str, split_name: str):
    context = load_cnn_run_context(dataset_dir, run_dir)
    return build_prediction_table(context, split_name)


def dataframe_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def make_display_frame(frame: pd.DataFrame, positive_prob_col: str, positive_prob_name_ru: str) -> pd.DataFrame:
    display = frame.copy()
    display["true_label"] = display["true_label"].map(ru_label)
    display["pred_label"] = display["pred_label"].map(ru_label)
    display["correct"] = display["correct"].map(lambda value: "Да" if bool(value) else "Нет")
    if "accepted" in display:
        display["accepted"] = display["accepted"].map(lambda value: "Не оценивалось" if value is None else ("Да" if value else "Нет: отказ"))
    rename_map = {
        "subject_window_index": "№ окна",
        "start_sec": "Начало, с",
        "end_sec": "Конец, с",
        "true_label": "Истинная метка",
        "pred_label": "Прогноз",
        "correct": "Верно",
        "pred_confidence": "Уверенность прогноза",
        "accepted": "Прогноз принят",
    }
    for column in [col for col in display.columns if col.startswith("prob_")]:
        if column == positive_prob_col:
            rename_map[column] = f"P({positive_prob_name_ru})"
        else:
            class_name = column.replace("prob_", "")
            rename_map[column] = f"P({ru_label(class_name)})"
    return display.rename(columns=rename_map)


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="Просмотр предсказаний CNN по ECG", layout="wide")
    st.title("Просмотр предсказаний нейросети по ECG")
    st.caption("WESAD: реальные окна ЭКГ, вероятности классов и ошибки модели.")

    with st.sidebar:
        st.header("Настройки")
        dataset_dir = st.text_input("Папка с датасетом", value=str(args.dataset_dir))
        run_dir = st.text_input("Папка с результатами запуска", value=str(args.run_dir))

    context = get_context(dataset_dir, run_dir)

    split_name = st.selectbox(
        "Часть выборки",
        options=list(context.split),
        index=list(context.split).index("test") if "test" in context.split else 0,
        format_func=lambda name: SPLIT_RU[name],
    )
    frame = get_prediction_frame(dataset_dir, run_dir, split_name)

    positive_class = context.target_names[-1]
    positive_prob_col = f"prob_{positive_class.replace(' ', '_')}"
    positive_prob_name_ru = ru_label(positive_class)
    subject_ids = sorted(frame["subject_id"].unique(), key=lambda item: int(item[1:]))

    with st.expander("Как читать этот экран", expanded=True):
        st.markdown(
            f"""
            - `S2`, `S3`, `S13` и т.д. — это **идентификаторы испытуемых** в WESAD.
            - **Окно** — это фрагмент ЭКГ длиной **{context.window_config.window_seconds:g} секунд**.
            - Окна идут с перекрытием, поэтому соседние окна частично содержат один и тот же сигнал.
            - Синяя линия на графике сверху — это **предсказанная вероятность класса «{positive_prob_name_ru}»** для каждого окна.
            - Красные точки `ошибки модели` — это окна, где **прогноз не совпал с истинной меткой**.
            - `p` и `P(...)` — это **вероятность класса**, которую выдала нейросеть.
              Например, `P({positive_prob_name_ru}) = 0.407` означает, что модель оценила вероятность этого класса как `40.7%`.
            - `Уверенность прогноза` — оценка выбранного класса, а не гарантия правильности ответа.
            - Порог решения в этом запуске: **{context.decision_threshold:.2f}**. Он может отличаться от 0,5.
            - `Прогноз принят = Нет: отказ` означает, что качество сигнала или уверенность не позволяют применять прогноз.
              Для анализа ошибок таблица сохраняет ответ модели и на таких окнах. Сам отказ не считается верным ответом.
            """
        )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Окон", len(frame))
    col2.metric("Испытуемых", len(subject_ids))
    col3.metric("Точность", f"{frame['correct'].mean():.3f}")
    col4.metric(f"Средняя P({positive_prob_name_ru})", f"{frame[positive_prob_col].mean():.3f}")

    selected_subject = st.selectbox(
        "Испытуемый",
        options=subject_ids,
        help="Например, S2 — это второй испытуемый в датасете.",
    )
    show_only_errors = st.checkbox("Показывать только ошибки модели", value=False)

    subject_frame = frame[frame["subject_id"] == selected_subject].copy()
    if show_only_errors:
        subject_frame = subject_frame[~subject_frame["correct"]].copy()
    subject_frame = subject_frame.reset_index(drop=True)

    st.subheader("Обзор испытуемого")
    overview_source = subject_frame if not subject_frame.empty else frame[frame["subject_id"] == selected_subject]
    overview_fig = plot_subject_probabilities(
        overview_source,
        positive_class_name=positive_class,
        positive_class_display_name=positive_prob_name_ru,
        decision_threshold=context.decision_threshold,
    )
    st.pyplot(overview_fig)
    st.download_button(
        "Скачать график вероятности по испытуемому (PNG)",
        data=figure_to_png_bytes(overview_fig),
        file_name=f"{split_name}_{selected_subject}_probabilities.png",
        mime="image/png",
    )

    if subject_frame.empty:
        st.warning("Для текущего фильтра нет окон.")
        return

    selectable_labels = [
        (
            f"окно №{int(row.subject_window_index)} | "
            f"{row.start_sec:.1f}-{row.end_sec:.1f} с | "
            f"истина={ru_label(row.true_label)} | "
            f"прогноз={ru_label(row.pred_label)} | "
            f"P({positive_prob_name_ru})={row[positive_prob_col]:.3f}"
        )
        for _, row in subject_frame.iterrows()
    ]
    selected_label = st.selectbox("Выбор окна", options=selectable_labels)
    selected_index = selectable_labels.index(selected_label)
    selected_row = subject_frame.iloc[selected_index]

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("ECG выбранного окна")
        signals = get_window_signals(context, split_name, int(selected_row["global_index"]))
        title = (
            f"{signals['subject_id']} | истина={ru_label(selected_row['true_label'])} | "
            f"прогноз={ru_label(selected_row['pred_label'])} | "
            f"P({positive_prob_name_ru})={selected_row[positive_prob_col]:.3f}"
        )
        window_fig = plot_window_signals(
            raw_filtered=signals["raw_filtered"],
            raw_fs=signals["raw_fs"],
            model_input=signals["model_input"],
            model_fs=signals["model_fs"],
            title=title,
        )
        st.pyplot(window_fig)
        st.download_button(
            "Скачать график выбранного окна (PNG)",
            data=figure_to_png_bytes(window_fig),
            file_name=f"{split_name}_{selected_subject}_window_{int(selected_row['subject_window_index'])}.png",
            mime="image/png",
        )

    with right:
        st.subheader("Что означает это окно")
        st.json(
            {
                "Испытуемый": selected_row["subject_id"],
                "Номер окна у испытуемого": int(selected_row["subject_window_index"]),
                "Начало окна, с": float(selected_row["start_sec"]),
                "Конец окна, с": float(selected_row["end_sec"]),
                "Длительность окна, с": float(selected_row["duration_sec"]),
                "Истинная метка": ru_label(selected_row["true_label"]),
                "Прогноз модели": ru_label(selected_row["pred_label"]),
                "Прогноз верный": "Да" if bool(selected_row["correct"]) else "Нет",
                "Уверенность прогноза": float(selected_row["pred_confidence"]),
                "Прогноз принят": ("Не оценивалось" if selected_row.get("accepted") is None else bool(selected_row["accepted"])),
                **{
                    f"P({ru_label(col.replace('prob_', ''))})": float(selected_row[col])
                    for col in subject_frame.columns
                    if col.startswith("prob_")
                },
            }
        )

    st.subheader("Таблица окон")
    display_subject_frame = make_display_frame(subject_frame, positive_prob_col, positive_prob_name_ru)
    st.dataframe(
        display_subject_frame[
            [
                "№ окна",
                "Начало, с",
                "Конец, с",
                "Истинная метка",
                "Прогноз",
                "Верно",
                "Уверенность прогноза",
                "Прогноз принят",
                *[col for col in display_subject_frame.columns if col.startswith("P(")],
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Скачать таблицу окон испытуемого (CSV)",
        data=dataframe_to_csv_bytes(display_subject_frame),
        file_name=f"{split_name}_{selected_subject}_predictions_ru.csv",
        mime="text/csv",
    )

    st.subheader("Самые уверенные ошибки модели")
    error_frame = frame[(frame["subject_id"] == selected_subject) & (~frame["correct"])].copy()
    error_frame = error_frame.sort_values("pred_confidence", ascending=False)
    if error_frame.empty:
        st.info("Для выбранного испытуемого на текущем фильтре ошибок нет.")
    else:
        display_error_frame = make_display_frame(error_frame, positive_prob_col, positive_prob_name_ru)
        st.dataframe(
            display_error_frame[
                [
                    "№ окна",
                    "Начало, с",
                    "Конец, с",
                    "Истинная метка",
                    "Прогноз",
                    "Уверенность прогноза",
                    *[col for col in display_error_frame.columns if col.startswith("P(")],
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Скачать ошибки по испытуемому (CSV)",
            data=dataframe_to_csv_bytes(display_error_frame),
            file_name=f"{split_name}_{selected_subject}_errors_ru.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
