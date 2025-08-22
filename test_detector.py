
import os


# Chemin absolu du modèle YOLO

model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'bestd.pt'))

import cv2
import numpy as np
from ultralytics import YOLO
import random

# --- Fonctions de bas niveau (internes au module) ---

def _detect_on_tile(image_tile: np.ndarray, model: YOLO, confidence_threshold: float, imgsz: int) -> list:
    """Exécute la détection sur une seule tuile."""
    results = model(image_tile, conf=confidence_threshold, imgsz=imgsz, verbose=False)
    
    if not results or not results[0].masks:
        return []

    masks = results[0].masks.data.cpu().numpy()
    boxes = results[0].boxes.xyxy.cpu().numpy()
    scores = results[0].boxes.conf.cpu().numpy()
    class_ids = results[0].boxes.cls.cpu().numpy()
    class_names = results[0].names

    detected_zones = []
    tile_h, tile_w, _ = image_tile.shape

    for i in range(len(masks)):
        mask_resized = cv2.resize(masks[i], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        binary_mask = (mask_resized > 0.5).astype(np.uint8)
        
        zone_info = {
            'box': boxes[i].astype(int).tolist(),
            'label': class_names[int(class_ids[i])],
            'score': float(scores[i]),
            'mask': binary_mask
        }
        detected_zones.append(zone_info)
        
    return detected_zones

def _merge_detections(detections: list, iou_threshold: float = 0.2) -> list:
    """
    Fusionne les détections qui se chevauchent physiquement en une seule entité.
    """
    if len(detections) < 2:
        return detections

    num_detections = len(detections)
    adj = [[] for _ in range(num_detections)]
    for i in range(num_detections):
        for j in range(i + 1, num_detections):
            box_i = detections[i]['box']
            box_j = detections[j]['box']
            
            xi1 = max(box_i[0], box_j[0])
            yi1 = max(box_i[1], box_j[1])
            xi2 = min(box_i[2], box_j[2])
            yi2 = min(box_i[3], box_j[3])
            
            intersection_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            
            if intersection_area > 0:
                area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
                area_j = (box_j[2] - box_j[0]) * (box_j[3] - box_j[1])
                union_area = area_i + area_j - intersection_area
                iou = intersection_area / union_area if union_area > 0 else 0

                if iou > iou_threshold:
                    adj[i].append(j)
                    adj[j].append(i)

    visited = [False] * num_detections
    groups_of_indices = []
    for i in range(num_detections):
        if not visited[i]:
            component_indices = []
            q = [i]
            visited[i] = True
            while q:
                u = q.pop(0)
                component_indices.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        q.append(v)
            groups_of_indices.append(component_indices)

    merged_detections = []
    for group_indices in groups_of_indices:
        group = [detections[i] for i in group_indices]
        
        # Fusionner le groupe en une seule détection
        min_x1 = min(d['box'][0] for d in group)
        min_y1 = min(d['box'][1] for d in group)
        max_x2 = max(d['box'][2] for d in group)
        max_y2 = max(d['box'][3] for d in group)
        
        h, w = group[0]['mask'].shape
        merged_mask = np.zeros((h, w), dtype=np.uint8)
        for det in group:
            merged_mask = np.logical_or(merged_mask, det['mask']).astype(np.uint8)
            
        best_det = max(group, key=lambda d: d['score'])
        
        merged_detections.append({
            'box': [min_x1, min_y1, max_x2, max_y2],
            'label': best_det['label'],
            'score': best_det['score'],
            'mask': merged_mask
        })

    print(f"La fusion a réduit le nombre de détections de {len(detections)} à {len(merged_detections)}.")
    return merged_detections


# --- FONCTION PRINCIPALE DU MODULE ---

def detect_and_merge_text_zones(image_path: str) -> list:
    """
    Fonction principale qui orchestre la détection et la fusion de texte sur une image.
    Retourne une liste de détections fusionnées.
    """
    MODEL_PATH = model_path
    CONF_THRESHOLD = 0.25
    IMAGE_SIZE = 1088
    
  
    model = YOLO(MODEL_PATH)
    
    print(f"Analyse de l'image : {image_path}")
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Erreur: Impossible de charger l'image depuis {image_path}")
        return []
        
    original_h, original_w, _ = original_image.shape

    tile_size = IMAGE_SIZE
    overlap = int(tile_size * 0.3)
    stride = tile_size - overlap
    
    all_detections = []
    for y in range(0, original_h, stride):
        for x in range(0, original_w, stride):
            y_end = min(y + tile_size, original_h)
            x_end = min(x + tile_size, original_w)
            tile = original_image[y:y_end, x:x_end]
            if tile.shape[0] < overlap or tile.shape[1] < overlap:
                continue
            tile_detections = _detect_on_tile(tile, model, CONF_THRESHOLD, IMAGE_SIZE)
            for det in tile_detections:
                det['box'][0] += x
                det['box'][1] += y
                det['box'][2] += x
                det['box'][3] += y
                global_mask = np.zeros((original_h, original_w), dtype=np.uint8)
                global_mask[y:y_end, x:x_end] = det['mask']
                det['mask'] = global_mask
                all_detections.append(det)

    if all_detections:
        print(f"\n{len(all_detections)} détections brutes trouvées avant fusion.")
        merged_detections = _merge_detections(all_detections)
    else:
        merged_detections = []
        
    for i, det in enumerate(merged_detections):
        det['id'] = i
            
    return merged_detections

# --- Bloc de test (pour exécuter ce fichier directement) ---

if __name__ == "__main__":
    
    def visualize_merged_detections(image_path: str, merged_detections: list, output_path: str = "output_detection.jpg"):
        image = cv2.imread(image_path)
        overlay = image.copy()

        for detection in merged_detections:
            color = [random.randint(50, 255) for _ in range(3)]
            mask = detection['mask']
            box = detection['box']
            label = f"ID{detection['id']} {detection['score']:.2f}"

            colored_mask_area = np.zeros_like(image, dtype=np.uint8)
            colored_mask_area[mask == 1] = color
            
            mask_boolean = mask.astype(bool)
            overlay[mask_boolean] = cv2.addWeighted(image[mask_boolean], 0.5, colored_mask_area[mask_boolean], 0.5, 0)

            cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), color, 2)
            cv2.putText(overlay, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imwrite(output_path, overlay)
        print(f"Image avec les détections fusionnées sauvegardée sous : {output_path}")

    IMAGE_TO_TEST = "03.jpg"
    
    final_detections = detect_and_merge_text_zones(IMAGE_TO_TEST)

    if final_detections:
        print(f"\n{len(final_detections)} zones de texte uniques détectées.")
        
        first_detection = final_detections[0]
        print("\n--- Exemple de données pour la première zone détectée ---")
        print(f"  ID: {first_detection['id']}")
        print(f"  Boîte: {first_detection['box']}")
        print("------------------------------------------------------\n")

        visualize_merged_detections(IMAGE_TO_TEST, final_detections)
    else:
        print("Aucune détection à visualiser.")

