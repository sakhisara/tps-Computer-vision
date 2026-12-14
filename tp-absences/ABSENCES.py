from pathlib import Path
from datetime import datetime
import csv

import cv2
import face_recognition
import numpy as np


# ---------- PARAMETRES ----------

BASE = Path(__file__).resolve().parent
FICHIER_ETUDIANTS = BASE / "ETUDIANTS.csv"
DOSSIER_VISAGES = BASE / "VISAGES"

CAMERA = 0
SEUIL = 0.50
CONFIRMATIONS = 5  # Reconnaissance sur 5 images successives


# ---------- FONCTIONS CSV ----------

def lire_csv(chemin):
    with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
        # Accepte les virgules et les points-virgules.
        extrait = fichier.read(4096)
        fichier.seek(0)

        try:
            dialecte = csv.Sniffer().sniff(extrait, delimiters=",;")
        except csv.Error:
            dialecte = csv.excel

        lecteur = csv.DictReader(fichier, dialect=dialecte)

        if not {"nom", "dossier"}.issubset(lecteur.fieldnames or []):
            raise ValueError(
                "ETUDIANTS.csv doit contenir les colonnes nom,dossier."
            )

        return [
            {
                cle: (valeur or "").strip()
                for cle, valeur in ligne.items()
                if cle is not None
            }
            for ligne in lecteur
            if any((valeur or "").strip() for valeur in ligne.values())
        ]


def ecrire_csv(chemin, colonnes, lignes):
    with chemin.open("w", encoding="utf-8-sig", newline="") as fichier:
        redacteur = csv.DictWriter(fichier, fieldnames=colonnes)
        redacteur.writeheader()
        redacteur.writerows(lignes)


# ---------- LISTE DES ETUDIANTS ----------

def charger_etudiants():
    etudiants = lire_csv(FICHIER_ETUDIANTS)

    if not etudiants:
        raise ValueError("La liste des etudiants est vide.")

    ids = set()
    dossiers = set()

    for etudiant in etudiants:
        if not etudiant["nom"] or not etudiant["dossier"]:
            raise ValueError("Chaque etudiant doit avoir un nom et un dossier.")

        dossier = etudiant["dossier"].casefold()

        if dossier in dossiers:
            raise ValueError("Deux etudiants utilisent le meme dossier.")

        dossiers.add(dossier)

        identifiant = etudiant.get("id", "")

        if identifiant:
            if identifiant in ids:
                raise ValueError("Deux etudiants ont le meme identifiant.")
            ids.add(identifiant)

    # Attribuer uniquement les identifiants manquants.
    numero = 1

    for etudiant in etudiants:
        if not etudiant.get("id"):
            while f"{numero:03d}" in ids:
                numero += 1

            etudiant["id"] = f"{numero:03d}"
            ids.add(etudiant["id"])

    # Sauvegarder les identifiants pour les prochaines seances.
    lignes = [
        {cle: etudiant[cle] for cle in ("id", "nom", "dossier")}
        for etudiant in etudiants
    ]

    ecrire_csv(
        FICHIER_ETUDIANTS,
        ["id", "nom", "dossier"],
        lignes
    )

    return etudiants


# ---------- SIGNATURES DES VISAGES ----------

def charger_signatures(etudiants):
    signatures = []
    ids_signatures = []

    for etudiant in etudiants:
        dossier = DOSSIER_VISAGES / etudiant["dossier"]
        nombre = 0

        if not dossier.is_dir():
            raise ValueError(f"Dossier introuvable : {dossier}")

        for photo in sorted(dossier.iterdir()):
            if photo.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            image = face_recognition.load_image_file(str(photo))
            positions = face_recognition.face_locations(image, model="hog")

            # Une photo de reference doit contenir exactement un visage.
            if len(positions) != 1:
                print(
                    f"Photo ignoree : {photo.name} "
                    f"({len(positions)} visage(s))."
                )
                continue

            signature = face_recognition.face_encodings(
                image, positions
            )[0]

            signatures.append(signature)
            ids_signatures.append(etudiant["id"])
            nombre += 1

        if nombre == 0:
            raise ValueError(
                f"Aucune photo utilisable pour {etudiant['nom']}."
            )

        print(f"{etudiant['nom']} : {nombre} photo(s) chargee(s).")

    return np.array(signatures), ids_signatures


# ---------- SEANCE DE PRESENCE ----------

def main():
    etudiants = charger_etudiants()
    signatures, ids_signatures = charger_signatures(etudiants)

    par_id = {etudiant["id"]: etudiant for etudiant in etudiants}

    camera = cv2.VideoCapture(CAMERA)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Impossible d'ouvrir la webcam. Essaie CAMERA = 1."
        )

    # Chaque lancement cree une nouvelle seance.
    seance = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    dossier_resultats = BASE / "resultats" / seance
    dossier_resultats.mkdir(parents=True)

    fichier_presences = dossier_resultats / "presences.csv"
    fichier_absences = dossier_resultats / "absences.csv"

    colonnes = ["id", "nom", "date", "heure"]
    presences = {}
    compteurs = {identifiant: 0 for identifiant in par_id}

    fin_normale = False

    print("\nSeance demarree. Appuie sur Q pour terminer.")
    print(f"Resultats : {dossier_resultats}")

    try:
        ecrire_csv(fichier_presences, colonnes, [])

        while True:
            succes, image = camera.read()

            if not succes:
                raise RuntimeError(
                    "Lecture de la webcam interrompue : "
                    "les absences ne seront pas calculees."
                )

            # Reduire la taille pour accelerer le traitement.
            petite = cv2.resize(image, None, fx=0.5, fy=0.5)

            # OpenCV utilise BGR ; face_recognition attend RGB.
            rgb = cv2.cvtColor(petite, cv2.COLOR_BGR2RGB)

            positions = face_recognition.face_locations(rgb, model="hog")
            signatures_camera = face_recognition.face_encodings(
                rgb, positions
            )

            reconnus_image = set()

            for position, signature in zip(positions, signatures_camera):
                distances = face_recognition.face_distance(
                    signatures, signature
                )

                meilleur = int(np.argmin(distances))
                nom = "Inconnu"
                couleur = (0, 0, 255)

                if distances[meilleur] <= SEUIL:
                    identifiant = ids_signatures[meilleur]
                    reconnus_image.add(identifiant)

                    nom = par_id[identifiant]["nom"]
                    couleur = (0, 255, 0)

                haut, droite, bas, gauche = [
                    coordonnee * 2 for coordonnee in position
                ]

                cv2.rectangle(
                    image, (gauche, haut), (droite, bas), couleur, 2
                )

                cv2.putText(
                    image,
                    nom,
                    (gauche, max(20, haut - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    couleur,
                    2
                )

            for identifiant in par_id:
                if identifiant in reconnus_image:
                    compteurs[identifiant] += 1
                else:
                    compteurs[identifiant] = 0

                if (
                    compteurs[identifiant] >= CONFIRMATIONS
                    and identifiant not in presences
                ):
                    maintenant = datetime.now()

                    presences[identifiant] = {
                        "id": identifiant,
                        "nom": par_id[identifiant]["nom"],
                        "date": maintenant.strftime("%Y-%m-%d"),
                        "heure": maintenant.strftime("%H:%M:%S")
                    }

                    ecrire_csv(
                        fichier_presences,
                        colonnes,
                        presences.values()
                    )

                    print(
                        f"Presence enregistree : "
                        f"{par_id[identifiant]['nom']}"
                    )

            cv2.putText(
                image,
                f"Presents : {len(presences)}/{len(etudiants)} | Q : terminer",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Gestion des presences", image)

            touche = cv2.waitKey(1) & 0xFF

            if touche in (ord("q"), ord("Q")):
                fin_normale = True
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    # Calculer les absents uniquement a la fin normale de la seance.
    if fin_normale:
        ids_absents = set(par_id) - set(presences)
        date = datetime.now().strftime("%Y-%m-%d")

        absences = [
            {
                "id": etudiant["id"],
                "nom": etudiant["nom"],
                "date": date,
                "statut": "Absence a verifier"
            }
            for etudiant in etudiants
            if etudiant["id"] in ids_absents
        ]

        ecrire_csv(
            fichier_absences,
            ["id", "nom", "date", "statut"],
            absences
        )

        print(f"\nPresents : {len(presences)}")
        print(f"Absents a verifier : {len(absences)}")
        print(f"Fichiers enregistres dans : {dossier_resultats}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, csv.Error) as erreur:
        print(f"\nERREUR : {erreur}")