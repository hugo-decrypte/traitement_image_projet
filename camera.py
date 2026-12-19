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
    y0 = y - new_h -100 + new_h // 4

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

clown_hat = cv2.imread("clown-hat.png", cv2.IMREAD_UNCHANGED)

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
    
    frame = apply_filter(frame,2)

    # Afficher l'image dans une fenêtre
    cv2.imshow('Webcam', frame)

    # Quitter avec echap
    if cv2.waitKey(1) & 0xFF == ord('\x1b'):
        break

# Libérer la webcam et fermer les fenêtres
cap.release()
cv2.destroyAllWindows()