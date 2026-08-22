import cv2
from gesture_module import HandGestureModule

module = HandGestureModule(custom_model_path="models/custom_signs.pkl")
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    text = module.process_frame_to_text(frame)
    if text:
        print(text)
    cv2.imshow("preview", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
module.close()