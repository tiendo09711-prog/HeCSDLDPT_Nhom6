-- Browse both image versions without changing the original result thumbnails.
CREATE OR REPLACE VIEW image_segmentation_comparison AS
SELECT i.image_id,l.folder_name AS flower_label,
       i.image_blob AS original_image,p.foreground_blob AS segmented_image,
       p.mask_blob AS alpha_mask,p.method,p.review_status,p.pipeline_id,p.qa_json
FROM image_preprocessing p
JOIN image_asset i ON i.image_id=p.image_id
JOIN flower_label l ON l.label_id=i.label_id;
