-- Add bounded course descriptors without removing legacy rows or foreign keys.
ALTER TABLE feature_vector
 DROP CHECK ck_feature_dimension,
 ADD CONSTRAINT ck_feature_dimension CHECK (
  (kind IN ('color_global','color_region') AND dimension=256) OR
  (kind='texture_region' AND dimension=10) OR
  (kind IN ('shape_raw','shape_scaled') AND dimension=13) OR
  (kind IN ('course_color','course_grid') AND dimension=256) OR
  (kind='course_axes' AND dimension=2)
 );
