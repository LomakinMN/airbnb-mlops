import numpy as np
from ml_app.airbnb_common import FEATURES

def test_transform(sample_data, trained_pipeline):
    data = sample_data[FEATURES]
    preprocessor = trained_pipeline.named_steps['prepare']
    result = preprocessor.transform(data)
    assert result.shape[0] == len(data)
    assert not np.isnan(result).any()


def test_predict(sample_data, trained_pipeline):
    data = sample_data[FEATURES]
    res = trained_pipeline.predict(data)
    assert len(res) == len(data)
    assert np.isfinite(res).all()