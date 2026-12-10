ALTER TABLE feature_vector
  ADD COLUMN preprocessing_pipeline_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin
    DEFAULT NULL AFTER pipeline_id,
  ADD KEY ix_feature_preprocessing (image_id, preprocessing_pipeline_id),
  ADD CONSTRAINT fk_feature_preprocessing FOREIGN KEY (image_id, preprocessing_pipeline_id)
    REFERENCES image_preprocessing (image_id, pipeline_id);

UPDATE feature_vector AS f
JOIN image_preprocessing AS p
  ON p.image_id = f.image_id AND p.pipeline_id = f.pipeline_id
SET f.preprocessing_pipeline_id = p.pipeline_id
WHERE f.preprocessing_pipeline_id IS NULL;

UPDATE feature_vector AS f
JOIN (
  SELECT image_id, MIN(pipeline_id) AS pipeline_id
  FROM image_preprocessing
  GROUP BY image_id
  HAVING COUNT(*) = 1
) AS p ON p.image_id = f.image_id
SET f.preprocessing_pipeline_id = p.pipeline_id
WHERE f.preprocessing_pipeline_id IS NULL;
