import cv2
import numpy as np

LARGEUR = 480
HAUTEUR = 450
FACTEUR = 4

# Canevas blanc en haute résolution
canevas = np.full(
    (HAUTEUR * FACTEUR, LARGEUR * FACTEUR, 3),
    255,
    dtype=np.uint8
)

# Couleurs BGR
rouge = (0, 0, 255)
vert = (0, 255, 0)
bleu = (255, 0, 0)
blanc = (255, 255, 255)
noir = (0, 0, 0)


def point(x, y):
    return (
        int(round(x * FACTEUR)),
        int(round(y * FACTEUR))
    )


def dess_anneau(centre, couleur, debut, fin):
    cv2.ellipse(
        canevas,
        point(*centre),
        point(75, 75),
        0,
        debut,
        fin,
        couleur,
        cv2.FILLED,
        cv2.LINE_AA
    )

    cv2.circle(
        canevas,
        point(*centre),
        30 * FACTEUR,
        blanc,
        cv2.FILLED,
        cv2.LINE_AA
    )


# 1. Dessiner les anneaux
dess_anneau((240, 95), rouge, 120, 420)
dess_anneau((155, 245), vert, 0, 300)
dess_anneau((325, 245), bleu, 300, 600)


# 2. Paramètres du texte dessiné
EPAISSEUR = 8


def bout_arrondi(x, y):
    cv2.circle(
        canevas,
        point(x, y),
        int(round(EPAISSEUR * FACTEUR / 2)),
        noir,
        cv2.FILLED,
        cv2.LINE_AA
    )


def ligne(depart, arrivee):
    cv2.line(
        canevas,
        point(*depart),
        point(*arrivee),
        noir,
        EPAISSEUR * FACTEUR,
        cv2.LINE_AA
    )

    bout_arrondi(*depart)
    bout_arrondi(*arrivee)


def arc(centre, rayons, debut, fin):
    cv2.ellipse(
        canevas,
        point(*centre),
        point(*rayons),
        0,
        debut,
        fin,
        noir,
        EPAISSEUR * FACTEUR,
        cv2.LINE_AA
    )

    # Arrondir les extrémités des arcs ouverts
    if fin - debut < 360:
        for angle in (debut, fin):
            radians = np.deg2rad(angle)
            x = centre[0] + rayons[0] * np.cos(radians)
            y = centre[1] + rayons[1] * np.sin(radians)
            bout_arrondi(x, y)


# 3. Dessiner les lettres « OpenCV »

# O : ellipse fermée
arc((100, 375), (23, 31), 0, 360)

# p : tige et boucle
ligne((137, 363), (137, 424))
arc((157, 384), (20, 21), 0, 360)

# e : ouverture en bas à droite
arc((207, 384), (20, 21), 45, 360)
ligne((187, 384), (227, 384))

# n : même hauteur que le e, de y = 363 à y = 405
ligne((241, 363), (241, 405))
arc((259, 380), (18, 17), 180, 360)
ligne((277, 380), (277, 405))

# C : ellipse ouverte à droite
arc((321, 375), (24, 31), 40, 320)

# V : deux traits obliques
ligne((358, 344), (381, 405))
ligne((381, 405), (404, 344))


# 4. Réduire pour lisser les contours
resultat = cv2.resize(
    canevas,
    (LARGEUR, HAUTEUR),
    interpolation=cv2.INTER_AREA
)

# 5. Enregistrer et afficher
cv2.imwrite("Logo-OpenCV.png", resultat)
cv2.imshow("Logo OpenCV", resultat)

cv2.waitKey(0)
cv2.destroyAllWindows()