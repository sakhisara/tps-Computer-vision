import cv2
import numpy as np

# Dimensions et résolution de dessin
LARGEUR = 670
HAUTEUR = 317
F = 4

image = np.full(
    (HAUTEUR * F, LARGEUR * F, 3),
    218,
    dtype=np.uint8
)

# Couleurs BGR
violet = (125, 40, 55)
bleu = (170, 110, 0)


def polygone(points, couleur):
    points = np.array(points, dtype=np.int32) * F
    cv2.fillPoly(image, [points], couleur, cv2.LINE_AA)


# Symbole A / M
polygone(
    [(27, 166), (145, 87), (143, 104)],
    bleu
)

polygone(
    [
        (138, 59),
        (191, 170),
        (237, 73),
        (235, 59),
        (320, 244),
        (297, 244),
        (237, 106),
        (184, 208),
        (138, 106)
    ],
    bleu
)

polygone(
    [
        (0, 224),
        (66, 73),
        (65, 59),
        (149, 244),
        (126, 244),
        (65, 107)
    ],
    violet
)


# Dessiner un tracé composé de courbes de Bézier
def trace(depart, segments, epaisseur=15):
    points = [np.array(depart, dtype=float)]
    p0 = points[0]

    for controle1, controle2, arrivee in segments:
        p1 = np.array(controle1, dtype=float)
        p2 = np.array(controle2, dtype=float)
        p3 = np.array(arrivee, dtype=float)

        for t in np.linspace(0, 1, 80)[1:]:
            p = (
                (1 - t) ** 3 * p0
                + 3 * (1 - t) ** 2 * t * p1
                + 3 * (1 - t) * t ** 2 * p2
                + t ** 3 * p3
            )
            points.append(p)

        p0 = p3

    contour = np.rint(np.array(points) * F).astype(np.int32)

    cv2.polylines(
        image,
        [contour],
        False,
        violet,
        epaisseur * F,
        cv2.LINE_AA
    )

    # Extrémités arrondies
    for p in (contour[0], contour[-1]):
        cv2.circle(
            image,
            tuple(p),
            round(epaisseur * F / 2),
            violet,
            cv2.FILLED,
            cv2.LINE_AA
        )


# Lettre e
trace(
    (360, 166),
    [
        ((354, 177), (324, 177), (324, 162)),
        ((324, 150), (324, 142), (324, 136)),
        ((324, 119), (362, 117), (362, 134)),
        ((362, 146), (339, 146), (325, 151))
    ]
)

# Lettre n
trace(
    (380, 173),
    [
        ((380, 160), (380, 146), (380, 138)),
        ((380, 117), (419, 117), (419, 138)),
        ((419, 149), (419, 163), (419, 173))
    ]
)

# Lettre s
trace(
    (475, 130),
    [
        ((467, 119), (438, 119), (438, 133)),
        ((438, 145), (475, 144), (476, 159)),
        ((478, 178), (443, 179), (436, 166))
    ]
)

# Lettre a : partie supérieure
trace(
    (497, 130),
    [
        ((505, 118), (535, 120), (535, 135)),
        ((535, 145), (513, 145), (503, 149)),
        ((489, 154), (492, 174), (511, 174)),
        ((527, 174), (535, 167), (535, 154)),
        ((535, 148), (535, 140), (535, 135))
    ]
)

# Lettre m : première arche
trace(
    (554, 173),
    [
        ((554, 161), (554, 147), (554, 138)),
        ((554, 119), (593, 119), (593, 138)),
        ((593, 149), (593, 163), (593, 173))
    ]
)

# Lettre m : deuxième arche
trace(
    (593, 138),
    [
        ((593, 119), (632, 119), (632, 138)),
        ((632, 149), (632, 163), (632, 173))
    ]
)


# Texte secondaire avec OpenCV
texte = "CASABLANCA"
police = cv2.FONT_HERSHEY_SIMPLEX
taille = 0.65
epaisseur = 1

(largeur_texte, _), _ = cv2.getTextSize(
    texte,
    police,
    taille * F,
    epaisseur * F
)

# Aligner le texte à droite sous ensam
x = 640 * F - largeur_texte

cv2.putText(
    image,
    texte,
    (x, 205 * F),
    police,
    taille * F,
    bleu,
    epaisseur * F,
    cv2.LINE_AA
)

# Réduction pour lisser les contours
resultat = cv2.resize(
    image,
    (LARGEUR, HAUTEUR),
    interpolation=cv2.INTER_AREA
)

cv2.imwrite("logo_ensam.png", resultat)
cv2.imshow("Logo ENSAM Casablanca", resultat)

cv2.waitKey(0)
cv2.destroyAllWindows()