-- Read current vectors and query evidence in local MySQL 8.4. No credentials.
USE hecsdl_flowers;
SELECT VERSION(),@@port,DATABASE();
SET @active_snapshot=(SELECT snapshot_id FROM dataset_snapshot ORDER BY created_at DESC,snapshot_id DESC LIMIT 1);
SET @active_pipeline=(SELECT pipeline_id FROM dataset_snapshot WHERE snapshot_id=@active_snapshot);
SELECT * FROM dataset_snapshot WHERE snapshot_id=@active_snapshot;
SELECT kind,dimension,COUNT(*) AS vector_count
FROM feature_vector WHERE pipeline_id=@active_pipeline GROUP BY kind,dimension;
SELECT i.image_id,l.folder_name,i.width,i.height,
 OCTET_LENGTH(i.image_blob) AS image_bytes,SHA2(i.image_blob,256)=i.sha256 AS sha256_matches
FROM image_asset i JOIN flower_label l USING(label_id) JOIN snapshot_member sm USING(image_id)
WHERE sm.snapshot_id=@active_snapshot ORDER BY i.image_id LIMIT 5;
SET @latest_query=(SELECT query_id FROM query_run WHERE snapshot_id=@active_snapshot ORDER BY created_at DESC LIMIT 1);
SELECT h.`rank`,h.image_id,l.folder_name,
 JSON_EXTRACT(q.feature_trace_json,CONCAT('$.results[',h.`rank`-1,'].d_dino')) AS d_self_supervised,
 JSON_EXTRACT(q.feature_trace_json,CONCAT('$.results[',h.`rank`-1,'].d_siglip')) AS d_image_text_trained,
 h.distance_total,h.similarity
FROM query_hit h JOIN query_run q USING(query_id) JOIN image_asset i USING(image_id) JOIN flower_label l USING(label_id)
WHERE h.query_id=@latest_query ORDER BY h.`rank`;
SELECT JSON_EXTRACT(feature_trace_json,'$.component_names') AS component_names,
 JSON_EXTRACT(feature_trace_json,'$.weights') AS weights,
 JSON_EXTRACT(feature_trace_json,'$.manual_calculation') AS manual_calculation,
 JSON_EXTRACT(feature_trace_json,'$.query_region') AS query_region
FROM query_run WHERE query_id=@latest_query;
