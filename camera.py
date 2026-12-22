import random

import cv2
import numpy as np
import time

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

# Vérifier si la webcam est ouverte
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam")
    exit()

# Application de filtres de couleur : 1 : couleurs vivres, 2 : sépia, 3 : noir et blanc
def apply_filter(frame,mode):
    if mode==2:
        sepia = np.array([[0.272, 0.534, 0.131],
                          [0.349, 0.686, 0.168],
                          [0.393, 0.769, 0.189]])
        frame = cv2.transform(frame, sepia)
    if mode==1:
        filter = np.array([[1.05, 0, 0],
                        [0, 1.1, 0],
                        [0, 0, 1.3]])
        frame = cv2.transform(frame, filter)
    if mode==3:
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
    return frame

# Fonctions de détection du visage, des yeux et du haut du corps avec des haarcascades.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
def recog_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
def recog_eyes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

upper_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')
def recog_upperbody(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return upper_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)


# Fonction pour superposer une image avec transparence selon des coordonnées
def add_image(frame,img,coords):
    x, y, w, h = coords

    # Image redimensionnée à la largeur des coordonnées, en gardant les proportions
    new_h = int(img.shape[0] * w / img.shape[1])
    img = cv2.resize(img, (w, new_h))

    # x et y du coin supérieur gauche
    x0 = x
    y0 = y - new_h

    # On calcule les coordonnées de la zone de telle sorte que l'image ne sorte pas de l'écran
    x1, x2 = max(x0, 0), min(x0 + w, frame.shape[1])
    y1, y2 = max(y0, 0), min(y0 + new_h, frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return frame

    # On coupe l'image, puis on définit la zone de la frame à découper
    img = img[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
    roi = frame[y1:y2, x1:x2] 

    # On définit la transparence de l'image, et on mélange les pixels de avec la frame selon celle-ci. On utilise le découpage en tranches pour éviter les boucles trop lentes.
    alpha = img[:, :, 3:4] / 255.0
    roi[:] = (alpha * img[:, :, :3] + (1 - alpha) * roi).astype(np.uint8)
    return frame

# On définit le filtre de couleur pour les objets qui se superposent avec le haut du corps
filtre = np.array([[0, 1, 0],
                    [0, 0, 1.],
                    [1, 0, 0]])

# Cette fonction est similaire à add_image, mais applique un filtre de couleur si chevauchement avec le haut du corps, et ne dessine que sur les pixels de fond
def add_moving_image_in_background(frame, img, bg_mask, uppers, coords, filtre=filtre):
    x, y, w, h = coords

    # x et y du coin supérieur gauche
    x0 = x
    y0 = y - h

    # On calcule les coordonnées de la zone de telle sorte que l'image ne sorte pas de l'écran
    x1, x2 = max(x0, 0), min(x0 + w, frame.shape[1])
    y1, y2 = max(y0, 0), min(y0 + h, frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return frame

    # On coupe l'image, puis on la sépare en image et canal alpha
    img = img[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
    bgr = img[:, :, :3]
    alpha = img[:, :, 3:4] / 255.0

    # Si l'image touche un haut de corps détecté, on applique le filtre
    touche = False
    for (ux, uy, uw, uh) in uppers:
        if x1 < ux + uw and x2 > ux and y1 < uy + uh and y2 > uy:
            touche = True
            break
    if touche:
        bgr = cv2.transform(bgr, filtre) # Utilisation du filtre fourni avec cv2.transform pour appliquer le filtre de couleur

    # On ne dessine que sur les pixels de fond
    alpha = alpha * (bg_mask[y1:y2, x1:x2, np.newaxis] > 127)

    roi = frame[y1:y2, x1:x2]
    roi[:] = (alpha * bgr + (1 - alpha) * roi).astype(np.uint8)
    return frame


# On détecte une main levée en se servant de la détection de visage et du masque de fond. 
# Une main est levée si à gauche ou à droite du visage, il y a une zone de pixels de fond suffisamment grande.
def main_levee(personne, faces):
    hauteur, largeur = personne.shape[:2]
    for (fx, fy, fw, fh) in faces:
        y1 = max(fy - fh // 2, 0)
        y2 = min(fy + int(fh * 0.8), hauteur)
        gauche = personne[y1:y2, max(fx - int(1.2 * fw), 0):max(fx - fw // 6, 0)]
        droite = personne[y1:y2, min(fx + fw + fw // 6, largeur):min(fx + fw + int(1.2 * fw), largeur)]
        for zone in (gauche, droite):
            if zone.size > 0 and np.count_nonzero(zone) > 0.25 * zone.size:
                return True
    return False

# Importation des images à superposer et traitement si nécessaire
clown_hat = cv2.imread("img/clown-hat.png", cv2.IMREAD_UNCHANGED)
clown_nose = cv2.imread("img/clown_nose.png", cv2.IMREAD_UNCHANGED)
balloon = cv2.imread("img/balloon.png", cv2.IMREAD_UNCHANGED)
balloon = cv2.resize(balloon, (50, balloon.shape[0] * 50 // balloon.shape[1]))
unicycle = cv2.imread("img/unicycle.png", cv2.IMREAD_UNCHANGED)
unicycle = cv2.flip(unicycle,1)
unicycle = cv2.resize(unicycle, (100, unicycle.shape[0] * 100 // unicycle.shape[1])) 

# On définit un fond initial en capturant une image après la première seconde de la webcam, pour laisser un temps à la caméra de s'ajuster.
for _ in range(30):
    cap.read()
fond = cv2.flip(cap.read()[1], 1)
hauteur, largeur = fond.shape[:2]


seuil = 20 # Seuil pour la détection de personnes par différence avec le fond

# On définit les variables pour les objets mobiles, leur vitesse et leur durée de vie
dernier = 0
attente = 1.0
max_unicycles = 8
max_balloons = 10
duree_vie = 20
levee_prec = False

# On crée des listes pour stocker les objets qui se déplacent
unicycles = [{"x": 0, "y": fond.shape[0] - 20, "vitesse": 5, "sens": 1,
              "naissance": time.time()}]

balloons = [{"x": random.randint(0,fond.shape[1]), "y": fond.shape[0] -10, "vitesse": 5, "sens": 1,
              "naissance": time.time()}]


def ajouter_unicycle():
    if len(unicycles) >= max_unicycles:
        return
    unicycles.append({
        "x": 0,
        "y": random.randint(hauteur // 2, hauteur - 10),      # y = bas de l'objet
        "vitesse": random.randint(3, 8),
        "sens": 1,                                # 1 = vers la droite, -1 = vers la gauche
        "naissance": time.time(),
    })

def ajouter_ballon():
    if len(balloons) >= max_balloons:
        return
    balloons.append({
        "x": random.randint(0, fond.shape[1]),
        "y": fond.shape[0] + balloon.shape[0] // 2,
        "vitesse": random.randint(3, 8),
        "naissance": time.time(),
    })


noms_filtres = {1: "Couleurs vives", 2: "Sepia", 3: "Noir et blanc"}
etat = {"filtres": set(), "chapeau": True, "nez": True, "objets": True, "visages": False, "yeux": False, "uppers": False}

boutons = [] # Liste des tuples bouton de la forme (action, argument si nécessaire, touche)
for f in noms_filtres:
    boutons.append(("filtre", f, str(f))) # On ajoute un bouton pour chaque filtre, on prend la première lettre du nom du filtre comme touche
boutons += [("chapeau", None, "h"), ("nez", None, "p"), ("visages", None, "v"), ("yeux", None, "y"), ("uppers", None, "u"), 
            ("ajouter", None, "a"), ("vider", None, "c"), ("fond", None, "b"), ("masque", None, "m"), ("photo", None, "f1")]
touches = {}
for action, arg, key in boutons:
    touches[key] = (action, arg) # On stocke les touches dans un dictionnaire

commandes = [] # Liste des commandes, de la forme (action, argument)

# Rectangle par défaut pour les boutons, déclalé selon l'indice
def nouveau_rectangle(i):
    return 10, 10 + i * 25, 170, 22

# Fonction pour détecter les clics sur la fenêtre et ajouter la commande correspondante à la liste commandes si un bouton est cliqué
def clic(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        for i, (action, arg, key) in enumerate(boutons):
            bx, by, bw, bh = nouveau_rectangle(i)
            if bx <= x <= bx + bw and by <= y <= by + bh:
                commandes.append((action, arg))

# Assignation d'un nom et d'un état actif à chaque bouton du menu
def libelle(action, arg):
    if action == "filtre":
        return "Filtre " + noms_filtres[arg], arg in etat["filtres"]
    if action == "chapeau":
        return "Chapeau", etat["chapeau"]
    if action == "nez":
        return "Nez", etat["nez"]
    if action == "objets":
        return "Objets mobiles", etat["objets"]
    if action == "visages":
        return "Détection du visage", etat["visages"]
    if action == "yeux":
        return "Détection des yeux", etat["yeux"]
    if action == "uppers":
        return "Détection haut du corps", etat["uppers"]
    noms = {"ajouter": "Ajouter un objet", "vider": "Vider les objets", "fond": "Nouveau fond", "masque": "Sauvegarder masque", "photo" : "Sauvegarder photo"}
    return noms[action], None # Les boutons sans toggle recoivent None comme état



def dessiner_menu(frame, levee):
    # On crée un bouton composé d'un rectangle avec controur et d'un texte pour chaque action, on change la couleur selon l'état. Actif = vert, inactif = gris, pas d'état = bleu
    for i, (action, arg, key) in enumerate(boutons):
        texte, actif = libelle(action, arg)
        bx, by, bw, bh = nouveau_rectangle(i)
        if actif == True:
            couleur = (0, 110, 0)
        elif actif == False:
            couleur = (50, 50, 50)
        else:
            couleur = (110, 0, 0)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), couleur, -1)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)
        cv2.putText(frame, "[%s] %s" % (key, texte), (bx + 6, by + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (10, frame.shape[0] - 30), (105, frame.shape[0] - 10), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, frame.shape[0] - 30), (105, frame.shape[0] - 10), (255, 255, 255), 1)
    cv2.putText(frame, "Quitter : Esc", (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA) # Texte pour quitter l'application avec Echap
    if levee:
        cv2.putText(frame, "Main levee", (240, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

# Fonction exécutée quand un bouton est cliquée
def executer(action, arg, brut,masque, faces, eyes, uppers, frame):
    global fond
    if action == "filtre":
        etat["filtres"] ^= {arg}
    elif action == "chapeau":
        etat["chapeau"] = not etat["chapeau"]
    elif action == "nez":
        etat["nez"] = not etat["nez"]
    elif action == "objets":
        etat["objets"] = not etat["objets"]
    elif action == "visages":
        etat["visages"] = not etat["visages"]
    elif action == "yeux":
        etat["yeux"] = not etat["yeux"]
    elif action == "uppers":
        etat["uppers"] = not etat["uppers"]
    elif action == "ajouter":
        choix = random.choice(["unicycle", "ballon"])
        if choix == "unicycle":
            ajouter_unicycle()
        else:
            ajouter_ballon()
    elif action == "vider":
        unicycles.clear()
        balloons.clear()
    elif action == "fond":
        fond = brut
    elif action == "masque":
        cv2.imwrite("masque.png", masque) # On sauvegarde le masque du fond dans une image séparée
    elif action == "photo":
        cv2.imwrite("photo.png", frame) # On prend une "photo" : on sauvegarde une image avec tous les traitements appliqués

# On crée une fenêtre vide auquel on assigne les évènements souris 
cv2.namedWindow("Webcam - Projet traitement d'images TD7 - Cirque")
cv2.setMouseCallback("Webcam - Projet traitement d'images TD7 - Cirque", clic)

# Boucle principale
while True:
    # On lit une image de la webcam et on l'assigne à la variable frame
    ret, frame = cap.read()

    # On vérifie si l'image a été lue correctement
    if not ret:
        print("Erreur : Impossible de lire l'image")
        break

    # Retournement de l'image avec cv2.flip
    frame = cv2.flip(frame, 1)
    brut = frame.copy()            # Pour mémoriser une frame sans traitement à part flip qu'on peut utiliser comme fond.

    # Détection des personnes et du fond : on cherche la différence entre la frame actuelle et le fond défini
    diff = cv2.absdiff(frame, fond)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, personnes = cv2.threshold(gray_diff, seuil, 255, cv2.THRESH_BINARY)
    noyau = np.ones((5, 5), np.uint8)
    personnes = cv2.morphologyEx(personnes, cv2.MORPH_OPEN, noyau)
    personnes = cv2.morphologyEx(personnes, cv2.MORPH_CLOSE, noyau)
    masque = 255 - personnes
    
    # On assigne à des variables les résultats des reconnaissances par Haar Cascades
    uppers = recog_upperbody(frame)
    faces = recog_face(frame)
    eyes = recog_eyes(frame)
    zones = list(faces) + list(uppers) 

    # On ajoute les objets mobiles si une main est levée, mais pas plus d'une fois par seconde
    levee = main_levee(personnes, faces)
    if levee and not levee_prec and time.time() - dernier > attente:
        choix = random.choice(["unicycle", "ballon"]) # On choisit aléatoirement entre un monocycle et un ballon
        if choix == "unicycle":
            ajouter_unicycle()
        else:
            ajouter_ballon()
        dernier = time.time()
    levee_prec = levee

    # Boucles sur chacun des visages, yeux et haut du corps détectés
    for face in faces:
        if etat["chapeau"]: # Si le bouton chapeau est appuyé, on ajoute un chapeau de clown sur le visage détecté
            frame = add_image(frame,clown_hat,face)
        if etat["nez"]: # Si le bouton nez est appuyé, on ajoute un nez de clown sur le visage détecté
            fx, fy, fw, fh = face
            nw = fw // 3
            nose = (fx + fw // 2 - nw // 2, fy + int(fh * 0.75), nw, nw) # On place le centre du nez à 75% de la hauteur et à 50 % de la largeur du visage
            frame = add_image(frame,clown_nose,nose)
        if etat["visages"]:
            cv2.rectangle(frame, (face[0], face[1]), (face[0] + face[2], face[1] + face[3]), (255, 0, 0), 2)
    
    for eye in eyes:
        if etat["yeux"]:
            cv2.rectangle(frame, (eye[0], eye[1]), (eye[0] + eye[2], eye[1] + eye[3]), (0, 255, 0), 2)
    for upper in uppers:
        if etat["uppers"]:
            cv2.rectangle(frame, (upper[0], upper[1]), (upper[0] + upper[2], upper[1] + upper[3]), (0, 0, 255), 2)

    # Pour chaque unicycle de la liste, on le déplace de frame en frame et on le supprime si le temps depuis sa naissance a dépassé sa durée de vie
    unicycles[:] = [u for u in unicycles if time.time() - u["naissance"] < duree_vie]
    for u in unicycles:
        img = unicycle if u["sens"] == 1 else cv2.flip(unicycle, 1)
        if etat["objets"]:
            frame = add_moving_image_in_background(frame, img, masque, zones, (u["x"], u["y"], unicycle.shape[1], unicycle.shape[0]))
        u["x"] += u["sens"] * u["vitesse"]
        if u["x"] + unicycle.shape[1] >= frame.shape[1]:
            u["sens"] = -1
        elif u["x"] <= 0:
            u["sens"] = 1

    # Pour chaque ballon de la liste, on le déplace de frame en frame et on le supprime si le temps depuis sa naissance a dépassé sa durée de vie
    balloons[:] = [b for b in balloons if time.time() - b["naissance"] < duree_vie]
    for b in balloons:
        if etat["objets"]:
            frame = add_moving_image_in_background(frame, balloon, masque, zones, (b["x"], b["y"], balloon.shape[1], balloon.shape[0]))
        b["y"] += -1 * b["vitesse"]
        if b["y"] - balloon.shape[0] <= 0:
            b["y"] = frame.shape[0] + balloon.shape[0] // 2


    # Pour chacun des filtres activées, on applique le filtre à la frame. On copie la frame avant le menu, puis on dessine ensuite ce menu.
    for mode in sorted(etat["filtres"]):
        frame = apply_filter(frame, mode)
    photo = frame.copy()
    dessiner_menu(frame, levee)

    # On utilise le même nom de fenêtre que l'appel namedwindow pour synchroniser les évènements souris avec la sortie OpenCV
    cv2.imshow("Webcam - Projet traitement d'images TD7 - Cirque", frame)

    # Quitter avec echap, autres touches = menu
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if key != 255 and chr(key) in touches:
        commandes.append(touches[chr(key)])
    for action, arg in commandes:
        executer(action, arg, brut, masque, faces, eyes, uppers, photo)
    commandes.clear()

# Libérer la webcam et fermer les fenêtres
cap.release()
cv2.destroyAllWindows()
