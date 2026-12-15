import cv2

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

# Vérifier si la webcam est ouverte
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam")
    exit()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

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
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for face in faces:
        x,y, w,h = face
        frame = cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)

    for eye in eyes:
        x,y, w,h = eye
        frame = cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

    # Afficher l'image dans une fenêtre
    cv2.imshow('Webcam', frame)

    # Quitter avec echap
    if cv2.waitKey(1) & 0xFF == ord('\x1b'):
        break

# Libérer la webcam et fermer les fenêtres
cap.release()
cv2.destroyAllWindows()