# Домашнее задание 2. Рекомендации Дзена

**Студент:** Кузнецов Иван Александрович.

**Данные:** [архив Дзена из условия задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0).

## Подготовка и запуск

1. Скачайте `zen_dataset.tar.gz` ([прямая загрузка](https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz)) и распакуйте внешний архив. Поместите `user_ratings.gz` и `item_meta.gz` из папки `zen_dataset` в `hw2/data/`. Внутренние gzip-файлы содержат CSV и распаковываются при чтении.
2. В каталоге `hw2` создайте окружение с Python 3.11–3.13 и установите зависимости. Команды ниже рассчитаны на уже активированное окружение.

   ```bash
   python -m pip install -r requirements.txt
   jupyter lab experiments.ipynb
   ```

3. Выполните **Restart Kernel and Run All Cells**. Для запуска из терминала используйте следующую команду.

   ```bash
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 experiments.ipynb
   ```

Ноутбук фиксирует зерно, лимиты выборки, параметры моделей и правила оценки. Для эксперимента используются исходные тестовые словари выбранных пользователей. Агрегированные счётчики всего файла и подвыборки выводятся в ноутбуке. Архив и распакованные данные хранятся локально. Модели обучаются при запуске.

LightGCN и CatBoost обучаются на CPU. Ноутбук выполнен с Python 3.13.
