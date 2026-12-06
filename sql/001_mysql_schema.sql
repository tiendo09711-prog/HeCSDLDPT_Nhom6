-- MySQL 8.4, InnoDB. The application never runs this DDL with its runtime account.
CREATE TABLE IF NOT EXISTS flower_label (
  label_id INT NOT NULL AUTO_INCREMENT,
  folder_name VARCHAR(255) COLLATE utf8mb4_bin NOT NULL,
  scientific_name VARCHAR(255) DEFAULT NULL,
  taxonomy_status VARCHAR(64) NOT NULL DEFAULT 'unverified',
  PRIMARY KEY (label_id), UNIQUE KEY uq_label_folder (folder_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS image_asset (
  image_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  label_id INT NOT NULL,
  relative_path VARCHAR(512) COLLATE utf8mb4_bin NOT NULL,
  sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  width INT NOT NULL, height INT NOT NULL, format VARCHAR(16) NOT NULL,
  qa_status VARCHAR(128) NOT NULL, source_status VARCHAR(128) NOT NULL,
  duplicate_group_id VARCHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  image_blob LONGBLOB NOT NULL,
  PRIMARY KEY (image_id), UNIQUE KEY uq_image_path (relative_path),
  UNIQUE KEY uq_image_sha (sha256), KEY ix_image_group (duplicate_group_id),
  CONSTRAINT fk_image_label FOREIGN KEY (label_id) REFERENCES flower_label(label_id),
  CONSTRAINT ck_image_size CHECK (width>0 AND height>0 AND OCTET_LENGTH(image_blob)>0)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS pipeline_version (
  pipeline_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  build_key CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  config_json LONGTEXT NOT NULL,
  config_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  code_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  library_versions_json LONGTEXT NOT NULL, scaler_json LONGTEXT NOT NULL,
  created_at DATETIME(6) NOT NULL,
  PRIMARY KEY (pipeline_id), UNIQUE KEY uq_pipeline_build (build_key),
  CONSTRAINT ck_pipeline_json CHECK (JSON_VALID(config_json) AND JSON_VALID(library_versions_json) AND JSON_VALID(scaler_json))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS image_region (
  region_id VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  image_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  pipeline_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  region_type VARCHAR(64) NOT NULL, mask_path VARCHAR(512) NOT NULL,
  mask_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  mask_method VARCHAR(64) NOT NULL, qa_json JSON NOT NULL, numeric_valid TINYINT NOT NULL,
  mask_blob MEDIUMBLOB NOT NULL,
  PRIMARY KEY (region_id), UNIQUE KEY uq_region_image_pipeline (image_id,pipeline_id),
  UNIQUE KEY uq_region_triplet (region_id,image_id,pipeline_id),
  CONSTRAINT fk_region_image FOREIGN KEY (image_id) REFERENCES image_asset(image_id),
  CONSTRAINT fk_region_pipeline FOREIGN KEY (pipeline_id) REFERENCES pipeline_version(pipeline_id),
  CONSTRAINT ck_region_valid CHECK (numeric_valid IN (0,1) AND OCTET_LENGTH(mask_blob)>0)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS feature_vector (
  image_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  pipeline_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  kind VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  region_id VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin DEFAULT NULL,
  dimension INT NOT NULL, dtype VARCHAR(8) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  values_blob BLOB NOT NULL,
  vector_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  status VARCHAR(16) NOT NULL, extracted_at DATETIME(6) NOT NULL,
  PRIMARY KEY (image_id,pipeline_id,kind), KEY ix_feature_pipeline (pipeline_id,kind),
  CONSTRAINT fk_feature_image FOREIGN KEY (image_id) REFERENCES image_asset(image_id),
  CONSTRAINT fk_feature_pipeline FOREIGN KEY (pipeline_id) REFERENCES pipeline_version(pipeline_id),
  CONSTRAINT fk_feature_region FOREIGN KEY (region_id,image_id,pipeline_id) REFERENCES image_region(region_id,image_id,pipeline_id),
  CONSTRAINT ck_feature_format CHECK (dtype='<f4' AND status='valid' AND OCTET_LENGTH(values_blob)=4*dimension),
  CONSTRAINT ck_feature_dimension CHECK (
    (kind IN ('color_global','color_region') AND dimension=256) OR
    (kind='texture_region' AND dimension=10) OR
    (kind IN ('shape_raw','shape_scaled') AND dimension=13) OR
    (kind IN ('course_color','course_grid') AND dimension=256) OR
    (kind='course_axes' AND dimension=2)),
  CONSTRAINT ck_feature_region CHECK ((kind='color_global' AND region_id IS NULL) OR (kind<>'color_global' AND region_id IS NOT NULL))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS dataset_snapshot (
  snapshot_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  manifest_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  pipeline_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  eligible_count INT NOT NULL, region_count INT NOT NULL, status VARCHAR(128) NOT NULL,
  created_at DATETIME(6) NOT NULL,
  PRIMARY KEY (snapshot_id), UNIQUE KEY uq_snapshot_pipeline (snapshot_id,pipeline_id),
  CONSTRAINT fk_snapshot_pipeline FOREIGN KEY (pipeline_id) REFERENCES pipeline_version(pipeline_id),
  CONSTRAINT ck_snapshot_counts CHECK (eligible_count>=0 AND region_count BETWEEN 0 AND eligible_count)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS snapshot_member (
  snapshot_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  image_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  PRIMARY KEY (snapshot_id,image_id),
  CONSTRAINT fk_member_snapshot FOREIGN KEY (snapshot_id) REFERENCES dataset_snapshot(snapshot_id),
  CONSTRAINT fk_member_image FOREIGN KEY (image_id) REFERENCES image_asset(image_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS query_run (
  query_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  snapshot_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  pipeline_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  query_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  query_path VARCHAR(512) NOT NULL, mode VARCHAR(16) NOT NULL, weights_json LONGTEXT NOT NULL,
  feature_trace_path VARCHAR(512) NOT NULL, candidate_count INT NOT NULL,
  excluded_ids_json LONGTEXT NOT NULL, timings_json LONGTEXT NOT NULL, created_at DATETIME(6) NOT NULL,
  original_blob LONGBLOB NOT NULL, preview_blob MEDIUMBLOB NOT NULL, mask_blob MEDIUMBLOB NOT NULL,
  feature_trace_json LONGTEXT NOT NULL,
  PRIMARY KEY (query_id), UNIQUE KEY uq_query_snapshot (query_id,snapshot_id),
  CONSTRAINT fk_query_snapshot_pipeline FOREIGN KEY (snapshot_id,pipeline_id) REFERENCES dataset_snapshot(snapshot_id,pipeline_id),
  CONSTRAINT ck_query_candidates CHECK (candidate_count>=5),
  CONSTRAINT ck_query_blobs CHECK (OCTET_LENGTH(original_blob)>0 AND OCTET_LENGTH(preview_blob)>0 AND OCTET_LENGTH(mask_blob)>0),
  CONSTRAINT ck_query_json CHECK (JSON_VALID(weights_json) AND JSON_VALID(excluded_ids_json) AND JSON_VALID(timings_json) AND JSON_VALID(feature_trace_json))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS query_hit (
  query_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  `rank` TINYINT NOT NULL,
  image_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  d_color DOUBLE DEFAULT NULL, d_texture DOUBLE DEFAULT NULL, d_shape DOUBLE DEFAULT NULL,
  distance_total DOUBLE NOT NULL, similarity DOUBLE NOT NULL,
  snapshot_id VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  PRIMARY KEY (query_id,`rank`), UNIQUE KEY uq_query_image (query_id,image_id),
  CONSTRAINT fk_hit_query_snapshot FOREIGN KEY (query_id,snapshot_id) REFERENCES query_run(query_id,snapshot_id),
  CONSTRAINT fk_hit_snapshot_member FOREIGN KEY (snapshot_id,image_id) REFERENCES snapshot_member(snapshot_id,image_id),
  CONSTRAINT ck_hit_rank CHECK (`rank` BETWEEN 1 AND 5),
  CONSTRAINT ck_hit_score CHECK (distance_total BETWEEN -0.000001 AND 1.000001 AND similarity BETWEEN -0.000001 AND 1.000001 AND ABS(similarity-(1-distance_total))<0.000000001)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS storage_migration (
  migration_id VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  source_path VARCHAR(512) NOT NULL, details_json JSON NOT NULL,
  completed_at DATETIME(6) NOT NULL,
  PRIMARY KEY (migration_id), UNIQUE KEY uq_migration_source (source_sha256)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
