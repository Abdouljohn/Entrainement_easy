import os
import random
import shutil
import logging

# --- CONFIGURATION ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Chemins basés sur la structure de notre projet de fine-tuning
BASE_DATA_DIR = "mon_dataset"
SOURCE_DATA_DIR = os.path.join(BASE_DATA_DIR, "train_data")
CORRECTED_GT_FILE = os.path.join(SOURCE_DATA_DIR, "gt_final.txt") # Le fichier que vous avez corrigé

# Dossiers de sortie pour l'entraînement et la validation
TRAIN_DIR = os.path.join(BASE_DATA_DIR, "train")
VAL_DIR = os.path.join(BASE_DATA_DIR, "val")

# Ratio de division (85% pour l'entraînement, 15% pour la validation)
VALIDATION_SPLIT = 0.15

# --- SCRIPT PRINCIPAL ---

def split_dataset():
    """
    Lit le fichier ground truth final, mélange les données, et les répartit
    en ensembles d'entraînement et de validation, en déplaçant les images
    correspondantes.
    """
    logger.info("Démarrage du processus de division du jeu de données...")

    # 1. Vérifier que les fichiers et dossiers nécessaires existent
    if not os.path.exists(CORRECTED_GT_FILE):
        logger.error(f"Fichier ground truth corrigé introuvable : {CORRECTED_GT_FILE}")
        logger.error("Veuillez vous assurer que votre fichier corrigé est bien à cet emplacement.")
        return

    # 2. Créer les dossiers de sortie
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    logger.info(f"Dossiers de sortie créés : '{TRAIN_DIR}' et '{VAL_DIR}'")

    # 3. Lire toutes les lignes du fichier ground truth corrigé
    with open(CORRECTED_GT_FILE, 'r', encoding='utf-8') as f:
        all_lines = f.readlines()
    
    # Filtrer les lignes vides
    all_lines = [line for line in all_lines if line.strip()]
    logger.info(f"{len(all_lines)} lignes de données valides lues.")

    # 4. Mélanger les données de manière aléatoire
    random.shuffle(all_lines)

    # 5. Diviser les données en ensembles d'entraînement et de validation
    split_index = int(len(all_lines) * (1 - VALIDATION_SPLIT))
    train_lines = all_lines[:split_index]
    val_lines = all_lines[split_index:]

    logger.info(f"Répartition : {len(train_lines)} exemples pour l'entraînement, {len(val_lines)} pour la validation.")

    # 6. Fonction pour traiter et déplacer les fichiers pour un ensemble de données
    def process_split(lines, output_dir, split_name):
        gt_path = os.path.join(output_dir, f"{split_name}_gt.txt")
        
        with open(gt_path, 'w', encoding='utf-8') as gt_file:
            for line in lines:
                try:
                    relative_path, text = line.strip().split('\t', 1)
                    
                    # Chemin source de l'image du mot
                    image_filename = os.path.basename(relative_path)
                    source_image_path = os.path.join(SOURCE_DATA_DIR, image_filename)
                    
                    # Chemin de destination de l'image du mot
                    dest_image_path = os.path.join(output_dir, image_filename)
                    
                    # Déplacer l'image
                    if os.path.exists(source_image_path):
                        shutil.copy(source_image_path, dest_image_path)
                    else:
                        logger.warning(f"Image non trouvée, ligne ignorée : {source_image_path}")
                        continue
                        
                    # Écrire la nouvelle ligne dans le fichier gt de destination
                    # Le chemin doit être relatif au nouveau dossier
                    new_relative_path = os.path.join(os.path.basename(output_dir), image_filename).replace("\\", "/")
                    gt_file.write(f"{new_relative_path}\t{text}\n")

                except ValueError:
                    logger.warning(f"Ligne mal formatée ignorée : '{line.strip()}'")
        
        logger.info(f"Fichier ground truth pour '{split_name}' créé : {gt_path}")

    # 7. Lancer le processus pour les deux ensembles
    logger.info("Traitement de l'ensemble d'entraînement...")
    process_split(train_lines, TRAIN_DIR, "train")
    
    logger.info("Traitement de l'ensemble de validation...")
    process_split(val_lines, VAL_DIR, "val")

    logger.info("\n--- Division du jeu de données terminée avec succès ! ---")
    logger.info("Vous êtes prêt pour l'étape d'entraînement.")

if __name__ == "__main__":
    split_dataset()
