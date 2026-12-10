CREATE OR REPLACE VIEW image_segmentation_comparison AS
SELECT i.image_id, p.preprocessing_id, l.folder_name AS flower_label,
       i.image_blob AS original_image, p.foreground_blob AS segmented_image,
       p.mask_blob AS alpha_mask
FROM image_preprocessing AS p
JOIN image_asset AS i ON i.image_id = p.image_id
JOIN flower_label AS l ON l.label_id = i.label_id;

ALTER TABLE image_preprocessing
  DROP CONSTRAINT ck_preprocessing_json,
  DROP COLUMN source_sha256,
  DROP COLUMN foreground_sha256,
  DROP COLUMN mask_sha256,
  DROP COLUMN method,
  DROP COLUMN review_status,
  DROP COLUMN qa_json,
  DROP COLUMN extractor_signature,
  DROP COLUMN encoder_config_sha256,
  ADD CONSTRAINT ck_preprocessing_encoder_versions CHECK (JSON_VALID(encoder_versions_json));
