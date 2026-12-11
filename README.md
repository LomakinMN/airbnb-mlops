# Airbnb MLOps

Курсовой проект ML/DLOps
Данные: Inside Airbnb

1 часть:

env ключи для s3:

- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY
- AWS_DEFAULT_REGION
- S3_ENDPOINT_URL
- S3_BUCKET
- S3_KEY

- 01_read_data.ipynb - Чтение данных из S3 с обработкой ошибок (Часть задания 1)
- 01_training.ipynb - Обучение модели и вывод ее метрик без пайплайнов (Задание 2)
- 02_pipeline.ipynb - Обучение модели и вывод ее метрик с пайплайнами (Задание 3)
- docker_batch_training/ (Задание 4)
    - Python-скрипт (train.py) + Dockerfile + сервис train в docker-compose.yaml.
    - .env + requirements.txt файлы 
    - в папке artifacts/ метрики-результаты обучения модели + model.pkl сохраненный пайплайн в формате .pkl
- ml_app/ (Задание 5)
    - app.py - backend часть приложения на fastapi
    - train.py - файл сервиса запуска обучения и сохранения модели
    - airbnb_common.py - файл загрузки данных, обучения модели и ее сохранение внутрь контейнера
    - в docker-compose.yaml - 2 сервиса: 
        - trainer - загрузка данных, обучение модели и ее сохранение
        - api - live сервер api, запускается только после обучения сохранения модели в предыдущем сервисе
    - Dockerfile для сервиса api
    - .env + requirements.txt файлы
    - single_req.json - пример входных данных для загрузки запроса через http    
    - batch_req.json - пример батча входных данных для загрузки запроса через http  
    - команда `docker compose up --build` сначала запускает обучение, затем API; после запуска можно отправить HTTP-запрос и получить предсказание  
    - `docker compose down` - остановить и удалить все связанное с контейнером
    - примеры запросов:
        - `curl http://127.0.0.1:8023/health` - проверки работы самого api
        - `curl http://127.0.0.1:8023/health` - проверки работы самого api и модели
        - `curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @single_req.json` единичное предсказание
        - `curl -X POST http://127.0.0.1:8000/predict-batch -H "Content-Type: application/json" -d @batch_req.json` - batch предсказание

2 часть:

- 03_mlflow.ipynb - использование mlflow и сравнение запусков
- tests/ - тесты, запуск всех через `pytest`
- .github/workflows/01_tests.yaml - github actions запуск тестов pytest, статистика запусков в github на вкладке actions
- app.py - streamlit приложение, запуск через `streamlit run app.py`, требуется 2 .csv файла с разными выборками
 


