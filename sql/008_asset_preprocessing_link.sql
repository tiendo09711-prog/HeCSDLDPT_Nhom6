ALTER TABLE image_asset
  ADD COLUMN preprocessing_id BIGINT UNSIGNED DEFAULT NULL AFTER image_id,
  ADD KEY ix_asset_preprocessing (preprocessing_id, image_id),
  ADD CONSTRAINT fk_asset_preprocessing FOREIGN KEY (preprocessing_id, image_id)
    REFERENCES image_preprocessing (preprocessing_id, image_id);

UPDATE image_asset AS a
JOIN image_preprocessing AS p ON p.image_id = a.image_id
SET a.preprocessing_id = p.preprocessing_id
WHERE a.preprocessing_id IS NULL;

CREATE TRIGGER IF NOT EXISTS trg_preprocessing_link_asset
AFTER INSERT ON image_preprocessing FOR EACH ROW
UPDATE image_asset SET preprocessing_id = NEW.preprocessing_id
WHERE image_id = NEW.image_id;

CREATE TRIGGER IF NOT EXISTS trg_preprocessing_unlink_asset
BEFORE DELETE ON image_preprocessing FOR EACH ROW
UPDATE image_asset SET preprocessing_id = NULL
WHERE image_id = OLD.image_id AND preprocessing_id = OLD.preprocessing_id;
