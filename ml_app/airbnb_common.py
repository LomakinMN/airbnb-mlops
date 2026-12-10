# from pathlib import Path
# import os
# import pandas as pd
# from sklearn.datasets import load_wine
# from sklearn.model_selection import train_test_split
# from sklearn.pipeline import make_pipeline
# from sklearn.preprocessing import StandardScaler
import argparse
import json
import os
# import pickle
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import boto3
import pandas as pd
from botocore.config import Config
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from dotenv import load_dotenv 

FEATURES = ['listing_id', 'snapshot_date', 'latitude', 
            'longitude', 'accommodates','bathrooms', 'bedrooms', 'beds', 'minimum_nights','neighbourhood_cleansed', 'property_type', 'room_type', 'price']
# ["alcohol", "color_intensity"]

MODEL_VERSION = "airbnb-demo-1"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(Path(__file__).with_name("airbnb_pipeline.pkl"))))

# def train_model():
#     wine = load_wine(as_frame=True)
#     X_train, X_test, y_train, y_test = train_test_split(
#         wine.data[FEATURES], wine.target,
#         test_size=0.25, stratify=wine.target, random_state=42
#     )
#     model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
#     model.fit(X_train, y_train)
#     print(f"accuracy={accuracy_score(y_test, model.predict(X_test)):.3f}")
#     return model

def frame(rows):
    return pd.DataFrame(rows, columns=FEATURES)







def read_s3_csv():
    load_dotenv() 
    required = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]
    missing = [key for key in required if not os.getenv(key) or os.environ[key] == "REPLACE_ME"]
    if missing:
        raise ValueError("Заполните .env: " + ", ".join(missing))
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}),
    )
    response = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as body:
        return pd.read_csv(body)


def only_pipeline():
    numeric_columns = ["bathrooms", "bedrooms", "beds", "minimum_nights","accommodates","latitude","longitude"]
    category_columns = ["neighbourhood_cleansed", "property_type", "room_type"]

    numeric_pipeline = Pipeline([
    ('fill', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())])

    categorical_pipeline = Pipeline([
    ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
    ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

    preprocessor = ColumnTransformer([
    ('numbers', numeric_pipeline, numeric_columns),
    ('category', categorical_pipeline, category_columns)], remainder='drop')

    pipeline = Pipeline([
    ('prepare', preprocessor),
    ('model', RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        min_samples_leaf=5,
        n_jobs=-1
    ))])

    return pipeline



def train_model():
    parser = argparse.ArgumentParser(description="Скачать CSV из S3 и обучить простой pipeline")
    parser.add_argument("--input", help="Локальный CSV вместо S3; используется в дополнительных примерах")
    parser.add_argument("--output-dir", default="/artifacts")
    args = parser.parse_args()
    data = pd.read_csv(args.input) if args.input else read_s3_csv()
    data = data.drop(columns=['listing_id', 'snapshot_date'])
    if "price" not in data.columns:
        raise ValueError("В CSV нужна колонка price — цена аренды")
    X = data.drop(columns="price")
    y = data["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    # numeric_columns = ["bathrooms", "bedrooms", "beds", "minimum_nights","accommodates","latitude","longitude"]
    # category_columns = ["neighbourhood_cleansed", "property_type", "room_type"]

    # numeric_pipeline = Pipeline([
    # ('fill', SimpleImputer(strategy='median')),
    # ('scale', StandardScaler())])

    # categorical_pipeline = Pipeline([
    # ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
    # ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

    # preprocessor = ColumnTransformer([
    # ('numbers', numeric_pipeline, numeric_columns),
    # ('category', categorical_pipeline, category_columns)], remainder='drop')

    # pipeline = Pipeline([
    # ('prepare', preprocessor),
    # ('model', RandomForestRegressor(
    #     n_estimators=100,
    #     max_depth=None,
    #     random_state=42,
    #     min_samples_leaf=5,
    #     n_jobs=-1
    # ))])

    pipeline = only_pipeline()

    pipeline.fit(X_train, y_train)

    mae = mean_absolute_error(y_test, pipeline.predict(X_test))
    rmse = mean_squared_error(y_test, pipeline.predict(X_test))
    r2 = r2_score(y_test, pipeline.predict(X_test))

    # output = Path(args.output_dir)
    # output.mkdir(parents=True, exist_ok=True)
    # with (output / "model.pkl").open("wb") as file:
    #     pickle.dump(pipeline, file)
    report = {"mae": float(mae),"rmse": float(rmse),"r2": float(r2), "train_rows": len(X_train), "test_rows": len(X_test)}
    # (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    # print(f"Модель сохранена: {output / 'model.pkl'}")
    return pipeline






