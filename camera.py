import cv2

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

# Vérifier si la webcam est ouverte
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam")
    exit()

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

    # Afficher l'image dans une fenêtre
    cv2.imshow('Webcam', frame)

    # Quitter avec echap
    if cv2.waitKey(1) & 0xFF == ord('\x1b'):
        break

# Libérer la webcam et fermer les fenêtres
cap.release()
cv2.destroyAllWindows()