ALTER TABLE image_preprocessing
  ADD COLUMN preprocessing_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT FIRST,
  ADD UNIQUE KEY uq_preprocessing_id (preprocessing_id),
  ADD UNIQUE KEY uq_preprocessing_image (image_id),
  ADD UNIQUE KEY uq_preprocessing_id_image (preprocessing_id, image_id);

ALTER TABLE feature_vector
  ADD COLUMN preprocessing_id BIGINT UNSIGNED DEFAULT NULL AFTER image_id,
  ADD KEY ix_feature_preprocessing_id (preprocessing_id, image_id),
  ADD CONSTRAINT fk_feature_preprocessing_id FOREIGN KEY (preprocessing_id, image_id)
    REFERENCES image_preprocessing (preprocessing_id, image_id);

UPDATE feature_vector AS f
JOIN image_preprocessing AS p ON p.image_id = f.image_id
SET f.preprocessing_id = p.preprocessing_id
WHERE f.preprocessing_id IS NULL;

SET @hecsdl_drop_feature_pipeline = IF(EXISTS (
  SELECT 1 FROM information_schema.REFERENTIAL_CONSTRAINTS
  WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='feature_vector'
    AND CONSTRAINT_NAME='fk_feature_pipeline'
), 'ALTER TABLE feature_vector DROP FOREIGN KEY fk_feature_pipeline', 'SELECT 1');
PREPARE hecsdl_drop_feature_pipeline FROM @hecsdl_drop_feature_pipeline;
EXECUTE hecsdl_drop_feature_pipeline;
DEALLOCATE PREPARE hecsdl_drop_feature_pipeline;

SET @hecsdl_drop_preprocessing_pipeline = IF(EXISTS (
  SELECT 1 FROM information_schema.REFERENTIAL_CONSTRAINTS
  WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='image_preprocessing'
    AND CONSTRAINT_NAME='fk_preprocessing_pipeline'
), 'ALTER TABLE image_preprocessing DROP FOREIGN KEY fk_preprocessing_pipeline', 'SELECT 1');
PREPARE hecsdl_drop_preprocessing_pipeline FROM @hecsdl_drop_preprocessing_pipeline;
EXECUTE hecsdl_drop_preprocessing_pipeline;
DEALLOCATE PREPARE hecsdl_drop_preprocessing_pipeline;

ALTER TABLE feature_vector
  DROP FOREIGN KEY fk_feature_preprocessing,
  DROP KEY ix_feature_preprocessing,
  DROP KEY ix_feature_pipeline,
  DROP PRIMARY KEY,
  DROP COLUMN preprocessing_pipeline_id,
  DROP COLUMN pipeline_id,
  ADD PRIMARY KEY (image_id, kind);

ALTER TABLE image_preprocessing
  DROP KEY ix_preprocessing_pipeline,
  DROP PRIMARY KEY,
  DROP KEY uq_preprocessing_id,
  DROP COLUMN pipeline_id,
  ADD PRIMARY KEY (preprocessing_id);

CREATE OR REPLACE VIEW image_segmentation_comparison AS
SELECT i.image_id, p.preprocessing_id, l.folder_name AS flower_label,
       i.image_blob AS original_image, p.foreground_blob AS segmented_image,
       p.mask_blob AS alpha_mask, p.method, p.review_status, p.qa_json
FROM image_preprocessing AS p
JOIN image_asset AS i ON i.image_id = p.image_id
JOIN flower_label AS l ON l.label_id = i.label_id;
