"""Russian incremental Streamlit replay. No labels enter the inference engine."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ecg_hci.streaming import PolicyConfig, StreamError, StreamingEngine

MAX_REPLAY_BYTES = 256 * 1024 * 1024
MAX_UPLOAD_BYTES = 32 * 1024 * 1024


def _replay_array(ecg, fs):
    ecg = np.asarray(ecg)
    fs_array = np.asarray(fs)
    if fs_array.ndim != 0 or fs_array.dtype.kind not in "iu" or not 1 <= int(fs_array) <= 100_000:
        raise ValueError("fs должен быть положительным целым скаляром")
    if ecg.ndim == 2 and ecg.shape[1] == 1:
        ecg = ecg[:, 0]
    if ecg.ndim != 1 or not len(ecg) or ecg.dtype.kind not in "fiu":
        raise ValueError("ecg должен быть непустым одномерным числовым массивом")
    if ecg.nbytes > MAX_REPLAY_BYTES or not np.isfinite(ecg).all():
        raise ValueError("Слишком большой ECG или нечисловые/бесконечные значения")
    if np.any(np.abs(ecg.astype(np.float64)) > np.finfo(np.float32).max):
        raise ValueError("ECG выходит за диапазон float32")
    return ecg.astype(np.float32), int(fs_array)


def load_npz_ecg(data: bytes) -> tuple[np.ndarray, int]:
    """Only numeric ecg/fs archives; never deserialize object arrays or labels."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Размер загрузки превышает 32 МиБ")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if sorted(names) != ["ecg.npy", "fs.npy"]:
            raise ValueError("NPZ должен содержать только ecg и fs, без меток")
        if sum(item.file_size for item in archive.infolist()) > MAX_REPLAY_BYTES:
            raise ValueError("Распакованный NPZ превышает лимит памяти")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return _replay_array(archive["ecg"], archive["fs"])


def load_wesad_ecg(dataset_dir: str | Path, subject: str) -> tuple[np.ndarray, int]:
    """Load a TRUSTED local WESAD pickle; access ECG only, never protocol labels.

    pickle is executable input. The UI requires explicit trust confirmation. This
    helper is not an upload or API endpoint and must not accept untrusted files.
    """
    if not re.fullmatch(r"S[0-9]+", subject):
        raise ValueError("Ожидается идентификатор WESAD, например S2")
    compact = Path(dataset_dir) / subject / f"{subject}.npz"
    if compact.is_file():
        with np.load(compact, allow_pickle=False) as archive:
            return _replay_array(archive["ecg"], archive["fs"])
    path = Path(dataset_dir) / subject / f"{subject}.pkl"
    if path.stat().st_size > 2 * 1024 * 1024 * 1024:
        raise ValueError("Файл WESAD превышает локальный лимит 2 ГиБ")
    import pickle
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    return _replay_array(payload["signal"]["chest"]["ECG"], 700)


def events_csv(events: list[dict]) -> bytes:
    columns = ["event_id", "session_id", "window_start_sample", "window_end_sample", "available_at_sample",
               "start_seconds", "end_seconds", "status", "stress_probability", "confidence",
               "smoothed_probability", "state", "inference_latency_ms", "data_source", "calibrated"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(events)
    return output.getvalue().encode("utf-8-sig")


def _close_replay(state):
    replay = state.pop("ecg_live_replay", None)
    if replay is not None:
        try:
            replay["engine"].delete_session(replay["session_id"])
        except StreamError:
            pass
        finally:
            replay["engine"].close()
            if replay.get("study"):
                replay["study"]["recorder"].close()


def main() -> None:
    # Keep Streamlit, pandas, bundle/model and WESAD deserialization lazy.
    import streamlit as st
    import pandas as pd

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bundle-dir", default="artifacts/bundle")
    parser.add_argument("--dataset-dir", default="WESAD")
    parser.add_argument("--db-path", default="artifacts/live_hci_events.sqlite3")
    args, _ = parser.parse_known_args()
    st.set_page_config(page_title="ЭКГ: потоковая HCI-демонстрация", layout="wide")
    st.title("ЭКГ и адаптивный интерфейс")
    st.caption("Исследовательское replay-демо, не медицинское решение. Метки не передаются модели.")
    st.info("Каждое решение использует только уже поступившее полное окно. "
            "Это воспроизведение записи, не подключение к живому датчику.")

    with st.sidebar:
        st.header("Источник и сессия")
        bundle_dir = st.text_input("Доверенная папка model bundle", args.bundle_dir)
        st.caption("Загружайте только доверенные bundle: baseline-модель может содержать pickle.")
        source = st.radio("Запись", ["WESAD (реальная ЭКГ)", "NPZ: ecg и fs"])
        dataset_dir = st.text_input("Локальная папка WESAD", args.dataset_dir)
        subjects = []
        root = Path(dataset_dir)
        if source.startswith("WESAD") and root.is_dir():
            subjects = sorted((p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"S[0-9]+", p.name)),
                              key=lambda name: int(name[1:]))
        subject = st.selectbox("Испытуемый WESAD", subjects) if subjects else None
        compact_source = subject is not None and (root / subject / f"{subject}.npz").is_file()
        trusted = (st.checkbox("Я доверяю исходным локальным pickle-файлам", value=False)
                   if source.startswith("WESAD") and not compact_source else True)
        uploaded = st.file_uploader("NPZ без меток (до 32 МиБ)", type=["npz"]) if source.startswith("NPZ") else None
        user_id = st.text_input("Псевдоним пользователя", "demo-user", max_chars=128)
        db_path = st.text_input("SQLite (без сырой ЭКГ)", args.db_path)
        alpha = st.slider("Сглаживание alpha", 0.05, 1.0, 0.35, 0.05)
        evidence = st.number_input("Последовательных окон для переключения", 1, 10, 2)
        start_seconds = st.number_input("Начать с секунды исходной записи", 0, 86_400, 0, 15)
        seconds_per_tick = st.slider("Секунд сигнала за шаг", 1, 30, 1)
        study_mode = st.checkbox("Запись сравнения интерфейсов A/B", value=False)
        study_block = st.selectbox("Блок исследования", [0, 1], format_func=lambda x: f"Блок {x + 1}") if study_mode else 0
        consent = st.checkbox("Участник согласен на запись обезличенных ответов и времени", value=False) if study_mode else False
        if study_mode:
            st.caption("Требуется заранее согласованный протокол. Это проверка интерфейса на чужой записи ЭКГ, "
                       "не измерение состояния участника.")
        st.caption("Гистерезис по умолчанию: включение >= 0.65, выключение <= 0.40. "
                   "Плохой сигнал или неопределённость немедленно отменяют адаптацию.")
        start = st.button("Создать / заменить сессию", type="primary")
        clear = st.button("Удалить сессию и её журнал")

    if clear:
        _close_replay(st.session_state)
        st.rerun()
    if start:
        engine = None
        try:
            from ecg_hci.bundle import ModelBundle
            bundle = ModelBundle.load(bundle_dir)
            if source.startswith("WESAD"):
                if not trusted or subject is None:
                    raise ValueError("Нужны локальная запись WESAD и подтверждение доверия к pickle")
                signal, fs = load_wesad_ecg(dataset_dir, subject)
                recording = f"WESAD {subject}, реальная запись"
            else:
                if uploaded is None:
                    raise ValueError("Загрузите NPZ с ecg и fs, без меток")
                signal, fs = load_npz_ecg(uploaded.getvalue())
                recording = "Загруженный NPZ; происхождение сигнала не подтверждено"
            start_sample = int(start_seconds) * fs
            if start_sample + round(bundle.window_config.window_seconds * fs) > len(signal):
                raise ValueError("После выбранного начала должно оставаться хотя бы одно полное окно")
            signal = signal[start_sample:]
            engine = StreamingEngine(bundle, db_path=db_path, max_sessions=64,
                                     policy=PolicyConfig(alpha=alpha, consecutive_windows=int(evidence)))
            session = engine.create_session(user_id, fs)
            study = None
            if study_mode:
                from ecg_hci.study import StudyRecorder
                from dataclasses import asdict
                recorder = StudyRecorder(str(db_path) + ".study.sqlite3")
                recorder.register(user_id, consent=consent)
                assignment = recorder.begin_block(user_id, study_block, {
                    "model_sha256": bundle.manifest["sha256"], "source": recording,
                    "start_seconds": int(start_seconds), "policy": asdict(engine.policy_config), "version": 1})
                study = {"recorder": recorder, "participant": user_id, "block": study_block, **assignment}
            _close_replay(st.session_state)
            st.session_state["ecg_live_replay"] = {
                "engine": engine, "session_id": session["session_id"], "signal": signal, "fs": fs,
                "offset": 0, "running": False, "state": session, "events": [], "last_event": None,
                "source_start_seconds": int(start_seconds),
                "latency": None, "recording": recording, "bundle": str(Path(bundle_dir).resolve()),
                "model_source": bundle.manifest.get("metadata", {}).get("data_source", "unknown"),
                "calibrated": bool(bundle.calibration.fitted), "pending": [], "delivered": [], "task_count": 0,
                "study": study,
            }
        except Exception as exc:
            if engine is not None:
                engine.close()
            st.error(f"Сессия не создана: {exc}")

    replay = st.session_state.get("ecg_live_replay")
    if replay is None:
        st.warning("Выберите доверенный bundle и запись, затем создайте сессию. "
                   "WESAD не загружается автоматически; синтетические данные не подменяют реальные.")
        return
    if replay["model_source"] == "synthetic":
        st.error("СИНТЕТИЧЕСКИЙ BUNDLE: ТОЛЬКО ТЕСТИРОВАНИЕ ПРОГРАММЫ. "
                 "Даже fitted-калибровка на синтетике не подтверждает работу на людях.")
    elif replay["model_source"] != "WESAD":
        st.warning("Происхождение обучающих данных bundle неизвестно.")
    if not replay["calibrated"]:
        st.warning("НЕКАЛИБРОВАННАЯ МОДЕЛЬ: abstention, адаптация недоступна. "
                   "Отображаемые вероятности не являются достоверной оценкой состояния.")
    st.caption(f"Активная сессия: {replay['session_id']} | {replay['recording']} | "
               f"bundle: {replay['bundle']} | fs={replay['fs']} Гц. "
               "Изменение источника/настроек применяется только при создании новой сессии.")
    cols = st.columns(2)
    if cols[0].button("Пауза" if replay["running"] else "Воспроизводить"):
        replay["running"] = not replay["running"]
        st.rerun()
    cols[1].caption("Авто: один шаг в секунду; вручную: кнопка ниже. Часы сигнала и задержка вычисления различаются.")

    @st.fragment(run_every=1.0 if replay["running"] else None)
    def panel():
        step = st.button("Один шаг", disabled=replay["running"])
        if step or replay["running"]:
            start_offset = replay["offset"]
            end = min(len(replay["signal"]), start_offset + seconds_per_tick * replay["fs"])
            if start_offset < end:
                try:
                    response = replay["engine"].ingest(replay["session_id"],
                                                       replay["signal"][start_offset:end], replay["fs"], start_offset)
                    replay["offset"], replay["state"] = end, response["session"]
                    replay["latency"] = response["chunk_latency_ms"]
                    replay["events"] = (replay["events"] + response["events"])[-1000:]
                    if response["events"]:
                        replay["last_event"] = response["events"][-1]
                except Exception as exc:
                    replay["running"] = False
                    # Render no stale stress decision after a transport/storage failure.
                    replay["state"] = {**replay["state"], "state": "unavailable", "smoothed_probability": None,
                                       "adaptation": {"interface_complexity": "standard",
                                                      "secondary_notifications": "normal", "critical_actions": "unchanged"}}
                    replay["last_event"] = None
                    st.error(f"Воспроизведение остановлено: {exc}. При разрыве создайте новую сессию.")
            if replay["offset"] >= len(replay["signal"]):
                if replay["running"]:
                    replay["running"] = False
                    st.rerun()
                st.info("Запись закончилась. Неполный хвост не дополняется и не классифицируется.")

        state, last = replay["state"], replay["last_event"]
        labels = {"unavailable": "недоступно / безопасный обычный интерфейс",
                  "neutral": "нейтральный интерфейс", "stress": "сниженная сложность"}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Время исходной записи, с", f"{replay['source_start_seconds'] + replay['offset'] / replay['fs']:.1f}")
        m2.metric("Состояние политики", labels[state["state"]])
        confidence = last.get("confidence") if last else None
        m3.metric("Оценка выбранного класса", f"{confidence:.1%}" if confidence is not None else "нет")
        m4.metric("Задержка chunk, мс", f"{replay['latency']:.1f}" if replay["latency"] is not None else "нет")
        if last:
            st.caption(f"Статус окна: {last['status']} | решение доступно с {last['end_seconds']:.1f} с | "
                       f"inference {last['inference_latency_ms']:.1f} мс | "
                       f"сглаженная P(stress): {state['smoothed_probability']}")
            with st.expander("Качество последнего окна"):
                st.json(last["quality"])
        else:
            st.caption(f"Ожидается полное окно {state.get('window_seconds', 30):g} с. Частичные окна не анализируются.")
        visible = replay["signal"][max(0, replay["offset"] - 10 * replay["fs"]):replay["offset"]]
        if len(visible):
            # Plot only samples already submitted, never the future replay suffix.
            stride = max(1, len(visible) // 2000)
            times = replay["source_start_seconds"] + np.arange(replay["offset"] - len(visible), replay["offset"], stride) / replay["fs"]
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(11, 2.5))
            ax.plot(times, visible[::stride], color="#26736d", linewidth=0.8)
            ax.set(xlabel="Время исходной записи, с", ylabel="Амплитуда ЭКГ")
            ax.grid(alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Рабочая HCI-адаптация: безопасная панель задач")
        study = replay.get("study")
        reduced = state["adaptation"]["interface_complexity"] == "reduced" and (not study or study["condition"] == "B")
        st.write("Основная задача: просмотреть карточку и подтвердить завершение. "
                 "Основные и критические действия всегда доступны.")
        if st.button("Завершить основную задачу", key=f"primary-{replay['session_id']}"):
            replay["task_count"] += 1
        st.caption(f"Завершено задач в этой сессии: {replay['task_count']}")
        if study:
            from ecg_hci.study import DIMENSIONS
            st.caption(f"Назначение: условие {study['condition']}, набор {study['task_set']}, блок {study['block'] + 1}.")
            task = study["recorder"].next_task(study["participant"], study["block"])
            if task:
                st.write(f"Задание {task['id'] + 1}/12. В карточке указаны {task['a']} и {task['b']}. "
                         f"Сумма не меньше {task['threshold']}?")
                choice = st.radio("Ответ", ["Да", "Нет"], key=f"answer-{study['block']}-{task['id']}")
                submit, skip = st.columns(2)
                answered = submit.button("Записать ответ", key="study-submit")
                skipped = skip.button("Пропустить задание", key="study-skip")
                if answered or skipped:
                    study["recorder"].answer(study["participant"], study["block"], task["id"], choice == "Да",
                        skipped=skipped, model_session=replay["session_id"], sample_offset=replay["offset"],
                        applied_mode="reduced" if reduced else "standard")
                    st.rerun()
            else:
                with st.form("study-questionnaire"):
                    st.write("Самооценка после блока: 0 - минимум, 100 - максимум нагрузки или неудовлетворённости.")
                    names = ["Умственная нагрузка", "Физическая нагрузка", "Дефицит времени",
                             "Неудовлетворённость результатом", "Усилия", "Раздражение"]
                    ratings = {key: st.slider(label, 0, 100, 50, 5) for key, label in zip(DIMENSIONS, names)}
                    if st.form_submit_button("Завершить блок и записать самооценку"):
                        try:
                            study["recorder"].questionnaire(study["participant"], study["block"], ratings)
                            replay["running"] = False
                            st.success("Блок записан. Сделайте перерыв перед следующим блоком.")
                        except ValueError as exc:
                            st.info(str(exc))
        if st.button("Показать важное сообщение (никогда не задерживается)"):
            st.info("Важное сообщение показано немедленно. Демо не выполняет критических действий.")
        if reduced:
            st.info("Сложность снижена: вторичные фильтры и справочные карточки скрыты.")
        else:
            with st.expander("Вторичные фильтры и справочные карточки", expanded=True):
                st.selectbox("Сортировка карточек", ["По времени", "По названию"], key="live-sort")
                st.checkbox("Показать дополнительные подсказки", key="live-tips")
                st.write("Справка и вторичная статистика доступны в обычном режиме.")

        now = replay["offset"] / replay["fs"]
        if st.button("Создать обычное вторичное уведомление", disabled=len(replay["pending"]) >= 50):
            replay["pending"].append({"created": now, "due": now + (15 if reduced else 0)})
        due = [item for item in replay["pending"] if not reduced or item["due"] <= now]
        replay["pending"] = [item for item in replay["pending"] if item not in due]
        replay["delivered"] = (replay["delivered"] + due)[-20:]
        st.caption(f"В очереди вторичных уведомлений: {len(replay['pending'])}; "
                   "задержка максимум 15 секунд сигнала, при unavailable очередь освобождается.")
        for item in replay["delivered"][-3:]:
            st.success(f"Вторичное уведомление, созданное на {item['created']:.1f} с, доставлено.")

        st.subheader("Журнал окон")
        st.caption("На экране до 1000 последних окон. В SQLite до 10000 событий на сессию; "
                   "сырой ECG не записывается. Удаление сессии удаляет её журнал.")
        if replay["events"]:
            display = pd.DataFrame(replay["events"])[["end_seconds", "status", "state", "stress_probability",
                                                      "confidence", "inference_latency_ms"]].copy()
            display["end_seconds"] += replay["source_start_seconds"]
            display["status"] = display["status"].map({"ok": "Прогноз принят", "uncertain": "Недостаточно уверенности",
                                                        "poor_signal": "Плохой сигнал", "unavailable": "Недоступно"})
            display["state"] = display["state"].map(labels)
            display = display.rename(columns={"end_seconds": "Конец окна, с", "status": "Результат",
                "state": "Режим интерфейса", "stress_probability": "P(стресса)", "confidence": "Оценка выбранного класса",
                "inference_latency_ms": "Вычисление, мс"})
            st.dataframe(display, hide_index=True)
        if st.button("Подготовить CSV журнала"):
            rows, cursor = [], 0
            while True:
                page = replay["engine"].events(replay["session_id"], after_id=cursor, limit=1000)
                if not page:
                    break
                rows.extend(page)
                cursor = page[-1]["event_id"]
            st.download_button("Скачать CSV без сырой ЭКГ", events_csv(rows),
                               file_name=f"hci_{replay['session_id']}.csv", mime="text/csv")

    panel()


if __name__ == "__main__":
    main()
