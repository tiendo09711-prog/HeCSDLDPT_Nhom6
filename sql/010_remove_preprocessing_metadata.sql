ALTER TABLE image_preprocessing
  DROP CONSTRAINT ck_preprocessing_encoder_versions,
  DROP COLUMN encoder_versions_json,
  DROP COLUMN created_at;
