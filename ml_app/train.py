import pickle
from airbnb_common import train_model, MODEL_PATH

if __name__ == "__main__":
    model = train_model()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    print(f"Сохранено: {MODEL_PATH}")
