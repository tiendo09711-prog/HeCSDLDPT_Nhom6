-- Append local frozen visual descriptors. Preserve historical vectors/regions.
ALTER TABLE feature_vector
 DROP CHECK ck_feature_dimension,
 ADD CONSTRAINT ck_feature_dimension CHECK (
  (kind IN ('color_global','color_region') AND dimension=256) OR
  (kind='texture_region' AND dimension=10) OR
  (kind IN ('shape_raw','shape_scaled') AND dimension=13) OR
  (kind IN ('course_color','course_grid') AND dimension=256) OR
  (kind='course_axes' AND dimension=2) OR
  (kind IN ('dino_full','dino_center') AND dimension=384) OR
  (kind IN ('siglip_full','siglip_center') AND dimension=768)
 ),
 DROP CHECK ck_feature_region,
 ADD CONSTRAINT ck_feature_region CHECK (
  (kind IN ('color_global','dino_full','dino_center','siglip_full','siglip_center') AND region_id IS NULL) OR
  (kind NOT IN ('color_global','dino_full','dino_center','siglip_full','siglip_center') AND region_id IS NOT NULL)
 );
