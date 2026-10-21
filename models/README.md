# Обученные Модели

`wesad_v2/baseline` и `wesad_v2/cnn` содержат веса, калибровку и JSON-манифесты
с контрольными суммами. Пакетируются модели заранее заданного holdout-запуска
seed=42, выбранные по validation. Выбор модели для распространения не зависит от
лучшего test-результата среди внешних проверок.

Манифест перечисляет train, validation, calibration и test испытуемых. Прогноз на
пользователе из train/validation/calibration не является независимой проверкой.
Оценка обобщения приведена отдельно в `reports/validation_v2/loso_v2`.

Модели предназначены для научного ECG/HCI-прототипа. Условия использования WESAD
нужно учитывать отдельно от лицензии исходного кода: авторы разрешают научное
некоммерческое использование с указанием источника.

Источник: Schmidt et al., *Introducing WESAD, a multimodal dataset for Wearable
Stress and Affect Detection*, ICMI 2018. Официальная страница:
https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html

Запуск из корня репозитория после подготовки WESAD:

```powershell
streamlit run ecg_hci/live_app.py -- --dataset-dir WESAD --bundle-dir models/wesad_v2/baseline
```

Для сравнения с CNN замените последнюю папку на `models/wesad_v2/cnn`.
