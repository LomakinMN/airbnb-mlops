import pandas as pd
import io
from ml_app.airbnb_common import read_s3_csv,FEATURES

def test_read_s3_csv(sample_data,monkeypatch,tmp_path):

    csv_path = tmp_path / "data.csv"
    sample_data.to_csv(csv_path, index=False)
    csv_bytes = csv_path.read_bytes()

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "data.csv")

    class MockS3:
        def get_object(self, **kwargs):
            return {"Body": io.BytesIO(csv_bytes)}

    monkeypatch.setattr(
        "ml_app.airbnb_common.boto3.client",
        lambda *a, **kw: MockS3(),
    )

    result = read_s3_csv()

    assert len(result) == len(sample_data)
    assert all(col in result.columns for col in FEATURES)
