# ECG-HCI: оценка состояния по ЭКГ

Исследовательский проект: сравнение HRV-классификаторов и 1D CNN для задачи
«стресс / без стресса», проверка переноса на новых испытуемых и демонстрация
адаптивного интерфейса на последовательно поступающих фрагментах ЭКГ.

## Установка

Python 3.11+. Из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -c constraints-runtime.txt -e ".[dev]"
python -m pytest -q
```

Для CPU можно предварительно установить PyTorch из официального CPU-индекса:

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

## Данные

WESAD скачивается отдельно с [сайта авторов](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html).
Использование датасета регулируется условиями авторов; данные не распространяются
с исходниками. [Описание UCI](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection).

Можно использовать исходную структуру `WESAD/S2/S2.pkl` или подготовить компактные
записи из официального архива. Команда проверяет SHA1 архива и сохраняет только
нагрудную ЭКГ, метки и частоту дискретизации:

```powershell
curl.exe --fail --location --output WESAD.zip https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download
python -m ecg_hci.cli prepare-data --archive WESAD.zip --output-dir WESAD
python -m ecg_hci.cli describe --dataset-dir WESAD
```

ECG: 700 Гц. Метка 2 означает стресс; 1, 3, 4 объединены в «без стресса».
Метки 0, 5, 6, 7 исключаются из обучения и оценки. Это выбранная постановка
эксперимента, а не универсальное определение психологического состояния.

## Проверка Моделей

```powershell
python -m ecg_hci.cli evaluate --dataset-dir WESAD --output-dir artifacts/loso_v2 --protocol loso --seeds 42 43 44 --epochs 12 --batch-size 32
python -m ecg_hci.cli evaluate --dataset-dir WESAD --output-dir artifacts/holdout_v2 --protocol repeated_holdout --seeds 42 43 44 --epochs 12 --batch-size 32
```

Каждая проверка разделяет пользователей на четыре непересекающиеся группы:
обучение, выбор модели/эпохи, калибровка вероятностей/порога и тест. В LOSO каждый
испытуемый попадает в тест для каждого seed. Идентификаторы сохранены в артефактах.
Завершённые проверки возобновляются только при совпадении конфигурации и версий
реализации. Для новой методики используйте новую папку результатов.

Окна по умолчанию 30 секунд, шаг 15 секунд. Фильтр 0,5-40 Гц применяется к уже
завершённому окну. CNN получает нормализованный сигнал 256 Гц. Кэш хранит окна
по испытуемым с отображением файлов в память. Масштабирование признаков и
заполнение пропусков обучаются только на train. Дисбаланс CNN учитывается весами
классов; аугментация применяется только при обучении.

Результаты: Accuracy, Precision, Recall, macro F1, матрицы ошибок,
проверка по испытуемым, сравнение с прогнозом большинства, оценка
калибровки (Brier, log loss, ECE), ошибки по окнам и доля принятых прогнозов.
Доверительные интервалы строятся по испытуемым, а не по перекрывающимся окнам.

- `summary.json`, `report.md`: сводка и признак завершённости всего эксперимента.
- `run_manifest.json`: параметры, версии зависимостей, хэши кода и данных.
- `per_subject.csv`: результаты по испытуемым и seed.
- `folds/<проверка>/baseline/bundle/` и `cnn/bundle/`: веса, калибровка и манифест.
- `folds/<проверка>/<модель>/plots/`: матрица ошибок и график калибровки.
- `folds/<проверка>/<модель>/predictions.csv`: прогнозы, время и качество сигнала.

`--skip-cnn` запускает только классические модели. `--max-folds 1` предназначен для
проверки запуска: такой результат явно помечается как неполный.

## Потоковая HCI-Демонстрация

После обучения укажите конкретный bundle. Пример:

```powershell
streamlit run ecg_hci/live_app.py -- --dataset-dir WESAD --bundle-dir artifacts/loso_v2/folds/loso_s42_S2/baseline/bundle
```

Выберите испытуемого и создайте сессию. Воспроизведение подаёт в модель только
ЭКГ по времени; метки в потоковый API не передаются. Первый прогноз доступен после
30 секунд сигнала, последующие - через каждые 15 секунд. Это задержка накопления
окна; вычислительная задержка измеряется отдельно.

После нескольких уверенных оценок высокого стресса демонстрационный интерфейс
упрощается и откладывает второстепенные уведомления. Сглаживание и гистерезис
уменьшают частые переключения. Плохой сигнал или неуверенный прогноз отменяют
адаптацию. Оценка вероятности не является измерением «процента стресса».

Готовые веса для запуска без повторного обучения: `models/wesad_v2/baseline` и
`models/wesad_v2/cnn`. Их происхождение описано в [models/README.md](models/README.md).

Просмотр сохранённых CNN-прогнозов с истинными метками, ошибками и отказами:

```powershell
streamlit run ecg_hci/viewer_app.py -- --dataset-dir WESAD --run-dir reports/validation_v2/example_run
```

## API И Производительность

```powershell
python -m ecg_hci.cli serve --bundle-dir artifacts/loso_v2/folds/loso_s42_S2/baseline/bundle
```

Документация: `http://127.0.0.1:8000/docs`. Создайте сессию через `POST /sessions`,
затем отправляйте массив `samples`, частоту `fs` и последовательный
`offset` через `POST /sessions/{id}/samples`. Повторные и переставленные фрагменты
отклоняются. Сессии изолированы; размер запросов, очередь, память и срок жизни
ограничены. SQLite содержит результаты, а не исходную ЭКГ.

```powershell
python -m ecg_hci.cli replay --dataset-dir WESAD --subject S2 --bundle-dir artifacts/loso_v2/folds/loso_s42_S2/baseline/bundle --output-dir artifacts/replay --seconds 120
python -m ecg_hci.cli benchmark --dataset-dir WESAD --subject S2 --bundle-dir artifacts/loso_v2/folds/loso_s42_S2/baseline/bundle --output-dir artifacts/benchmark --seconds 120 --users 1 8 32
python -m ecg_hci.cli robustness --dataset-dir WESAD --subjects S2 --bundle-dir artifacts/loso_v2/folds/loso_s42_S2/baseline/bundle --output-dir artifacts/robustness
```

Нагрузочная проверка измеряет throughput и p50/p95 задержки нескольких потоков
ЭКГ в одном процессе. Это не доказательство распределённого Big Data.
Подробнее: [docs/scaling.md](docs/scaling.md).

## Воспроизводимость И Ограничения

`python -m ecg_hci.cli environment` сохраняет установленные версии. CI настроен на
проверку установки, научных инвариантов, API, потоковой обработки и сборки wheel.
Загружать baseline-bundle следует из доверенного источника: sklearn использует
pickle. Манифест проверяет целостность весов, а не доверие к автору.

WESAD содержит 15 лабораторных записей. Обобщение на повседневную деятельность,
другие датчики и клинические задачи этим экспериментом не подтверждается.
Пользовательское исследование пользы адаптации пока не проведено; подготовлен
[протокол исследования](docs/hci_study.md). Эту часть нельзя заменить метриками модели.

`artifacts/visual_check/` и `reports/experiment_report.md` относятся к историческому
эксперименту до исправления предобработки, детектора и оценки train. Для новых
выводов используйте результаты `*_v2`, проверяя `complete` в сводке.

Для тестов без WESAD есть `make-fixture`; эти данные обозначены как
синтетические и не подтверждают распознавание реального стресса.

Для пилотного A/B-сбора включите «Запись сравнения интерфейсов A/B». Назначение
условий сбалансировано блоками по четыре участника. Сохраняются ответы, время
и шесть самооценок нагрузки. Нужны согласованный протокол и реальные участники.
Анализ: `python -m ecg_hci.cli analyze-study --database artifacts/live_hci_events.sqlite3.study.sqlite3 --output-dir artifacts/study`.
