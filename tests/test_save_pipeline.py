import pickle
import numpy as np

from ml_app.airbnb_common import FEATURES

def test_save_load_model(sample_data, trained_pipeline, tmp_path):
    data = sample_data[FEATURES]
    preds_before = trained_pipeline.predict(data)

    model_path = tmp_path / 'model.pkl'
    with open(model_path, 'wb') as file:
        pickle.dump(trained_pipeline, file)

    with open(model_path, 'rb') as file:
        pipeline = pickle.load(file)

    res_preds = pipeline.predict(data)
    np.testing.assert_allclose(preds_before,res_preds)