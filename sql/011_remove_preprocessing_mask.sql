CREATE OR REPLACE VIEW image_segmentation_comparison AS
SELECT i.image_id, p.preprocessing_id, l.folder_name AS flower_label,
       i.image_blob AS original_image, p.foreground_blob AS segmented_image
FROM image_preprocessing AS p
JOIN image_asset AS i ON i.image_id = p.image_id
JOIN flower_label AS l ON l.label_id = i.label_id;

ALTER TABLE image_preprocessing
  DROP CONSTRAINT ck_preprocessing_bytes,
  DROP COLUMN mask_blob,
  ADD CONSTRAINT ck_preprocessing_foreground_bytes CHECK (OCTET_LENGTH(foreground_blob)>0);
