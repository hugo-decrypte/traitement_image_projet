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

def recog_face(frame):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    for face in faces:
        x,y, w,h = face
        frame = cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
    return frame, faces

def recog_eyes(frame):
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    for eye in eyes:
        x,y, w,h = eye
        frame = cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
    return frame, eyes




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

    frame = apply_filter(frame,2)

    # Afficher l'image dans une fenêtre
    cv2.imshow('Webcam', frame)

    # Quitter avec echap
    if cv2.waitKey(1) & 0xFF == ord('\x1b'):
        break

# Libérer la webcam et fermer les fenêtres
cap.release()
cv2.destroyAllWindows()