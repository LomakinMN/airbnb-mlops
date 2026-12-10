import pytest
import pandas as pd
import numpy as np
from ml_app.airbnb_common import only_pipeline, FEATURES





@pytest.fixture
def sample_data():
    return pd.DataFrame([{
    "listing_id": 1445821596126451976,
    "snapshot_date": "2026-03-21",
    "latitude": 51.51854,
    "longitude": -0.20668,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 2.0,
    "minimum_nights": 5.0,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire home",
    "room_type": "Entire home/apt",
    "price": 330.8
  },
  {
    "listing_id": 1263023558918891196,
    "snapshot_date": "2026-03-21",
    "latitude": 51.4738797,
    "longitude": -0.0890721999999999,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Southwark",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
    "price": 51.3
  },
  {
    "listing_id": 9964329,
    "snapshot_date": "2026-03-21",
    "latitude": 51.5137,
    "longitude": -0.21563,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 2.0,
    "minimum_nights": 3.0,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
    "price": 180.0
  },
  {
    "listing_id": 878753712428635145,
    "snapshot_date": "2026-03-21",
    "latitude": 51.52027191684375,
    "longitude": -0.1501820961203068,
    "accommodates": 6,
    "bathrooms": 1.0,
    "bedrooms": 3.0,
    "beds": 3.0,
    "minimum_nights": 3.0,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire condo",
    "room_type": "Entire home/apt",
    "price": 502.0
  },
  {
    "listing_id": 1626136160138629118,
    "snapshot_date": "2026-03-21",
    "latitude": 51.53066753388423,
    "longitude": -0.1414096422757972,
    "accommodates": 2,
    "bathrooms": 1.5,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Camden",
    "property_type": "Private room in rental unit",
    "room_type": "Private room",
    "price": 91.29
  }])

@pytest.fixture
def trained_pipeline(sample_data):
    pipeline = only_pipeline()

    pipeline.set_params(model__n_estimators=10)

    pipeline.fit(sample_data[FEATURES], sample_data['price'])

    return pipeline