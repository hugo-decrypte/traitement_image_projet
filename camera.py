import cv2
import numpy as np

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

# Vérifier si la webcam est ouverte
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam")
    exit()

def apply_filter(frame,mode):
    if mode==1:
        frame = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if mode==2:
        frame[:, :, 2] = np.clip(frame[:, :, 2] * 1.3, 0, 255) # +30% Rouge
        frame[:, :, 1] = np.clip(frame[:, :, 1] * 1.1, 0, 255) # +10% Vert
        frame[:, :, 0] = np.clip(frame[:, :, 0] * 0.7, 0, 255) # -30% Bleu
    return frame

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
def recog_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return faces

eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
def recog_eyes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return eyes

def add_image(frame,img,coords):
    x, y, w, h = coords

    # Chapeau de la largeur du visage, en gardant les proportions
    new_h = int(img.shape[0] * w / img.shape[1])
    img = cv2.resize(img, (w, new_h))

    # Position : au-dessus du visage, avec un petit chevauchement
    x0 = x
    y0 = y - new_h

    # Limiter à l'image (évite de sortir de l'écran)
    x1, x2 = max(x0, 0), min(x0 + w, frame.shape[1])
    y1, y2 = max(y0, 0), min(y0 + new_h, frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return frame

    img = img[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
    roi = frame[y1:y2, x1:x2]  # vue sur frame, modifiée sur place

    alpha = img[:, :, 3:4] / 255.0
    roi[:] = (alpha * img[:, :, :3] + (1 - alpha) * roi).astype(np.uint8)
    return frame

def add_moving_image_in_background(frame,img,bg_mask,coords):
    x, y, w, h = coords

    x0 = x
    y0 = y - h

    x1, x2 = max(x0, 0), min(x0 + w, frame.shape[1])
    y1, y2 = max(y0, 0), min(y0 + h, frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return frame

    img = img[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
    zone_masque = bg_mask[y1:y2, x1:x2] > 127
    alpha = 
    roi = frame[y1:y2, x1:x2]  # vue sur frame, modifiée sur place

    for x in range(roi.shape[1]):
        for y in range(roi.shape[0]):
            if zone_masque[y, x]:
                roi[y, x] = img[y, x,:3]
    return frame



clown_hat = cv2.imread("img/clown-hat.png", cv2.IMREAD_UNCHANGED)
clown_nose = cv2.imread("img/clown_nose.png", cv2.IMREAD_UNCHANGED)
unicycle = cv2.imread("img/unicycle.png", cv2.IMREAD_UNCHANGED)
unicycle = cv2.flip(unicycle,1)
unicycle = cv2.resize(unicycle, (100, unicycle.shape[0] * 100 // unicycle.shape[1]))


fond = cap.read()[1]
unicycle_x = 0
unicycle_y = fond.shape[0] - fond.shape[0] // 4
unicycle_left = 0
fond_gray = cv2.cvtColor(fond, cv2.COLOR_BGR2GRAY)
seuil = 20
ret, fond_binary = cv2.threshold(fond_gray, seuil, 255, cv2.THRESH_BINARY)


# Boucle principale
while True:
    # Lire une image depuis la webcam
    ret, frame = cap.read()

    # Vérifier si l'image a été lue correctement
    if not ret:
        print("Erreur : Impossible de lire l'image")
        break

    # Retourner l'image horizontalement pour obtenir un effet miroir
    frame = cv2.flip(frame, 1)


    # frame = recog_eyes(recog_face(frame))
    for face in recog_face(frame):
        frame = add_image(frame,clown_hat,face)
        nose = (face[0]+face[2]//2-20,face[1]+face[3]//2+40,face[3]//2,face[2]//2)
        frame = add_image(frame,clown_nose,nose)

    diff = cv2.absdiff(frame, fond)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, personnes = cv2.threshold(gray_diff, seuil, 255, cv2.THRESH_BINARY)
    masque = 255 - personnes

    frame = add_moving_image_in_background(frame,unicycle,masque,(unicycle_x,unicycle_y,unicycle.shape[1],unicycle.shape[0]))
    if unicycle_left == 0:
        unicycle_x += 5
    else:
        unicycle_x -= 5
    if unicycle_x + unicycle.shape[1] >= frame.shape[1]:
        unicycle_left = 1
        unicycle = cv2.flip(unicycle,1)
    if unicycle_x <= 1:
        unicycle_left = 0
        unicycle = cv2.flip(unicycle,1)
    
    
    frame = apply_filter(frame,2)

    # Afficher l'image dans une fenêtre
    cv2.imshow('Webcam', frame)

    # Quitter avec echap
    if cv2.waitKey(1) & 0xFF == ord('\x1b'):
        break

# Libérer la webcam et fermer les fenêtres
cap.release()
cv2.destroyAllWindows()