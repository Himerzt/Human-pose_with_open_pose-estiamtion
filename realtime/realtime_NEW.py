import cv2
import numpy as np
import tensorflow as tf
import pickle
import time
import requests
from collections import Counter
from ultralytics import YOLO
from tkinter import Tk, Label, Button, StringVar, Frame, BOTH, LEFT, RIGHT
from PIL import Image, ImageTk

# ========== Telegram Cấu Hình ==========
TELEGRAM_TOKEN = '8135832992:AAFdxeN6RCnnyTSXCSLAMbNrn2NhB8qArTY'
CHAT_ID = '6703309116'

def send_telegram_message(message):
    url = f'https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage'
    data = {'chat_id': CHAT_ID, 'text': message}
    requests.post(url, data=data)

# ========== Load Model ==========
yolo_model = YOLO('yolov8n-pose.pt')
model = tf.keras.models.load_model('model_combined_classifier_224_last2.h5')

with open('label_mapping_combined_224_last2.pkl', 'rb') as f:
    label_mapping = pickle.load(f)
reverse_mapping = {v: k for k, v in label_mapping.items()}
action_labels = {0: 'STANDING', 1: 'SITTING CORRECT', 2: 'SITTING INCORRECT', 3: 'FALLEN'}

yolo_to_body25_map = {0: 0, 1: 15, 2: 16, 3: 17, 4: 18, 5: 5, 6: 2,
                      7: 6, 8: 3, 9: 7, 10: 4, 11: 12, 12: 9,
                      13: 13, 14: 10, 15: 14, 16: 11}

def map_yolo_to_body25(yolo_keypoints):
    body25_keypoints = np.zeros((25, 3), dtype=np.float32)
    for yolo_idx, body25_idx in yolo_to_body25_map.items():
        x, y = yolo_keypoints[yolo_idx]
        body25_keypoints[body25_idx] = [x, y, 1.0]
    return body25_keypoints

# ========== App Tkinter ==========
class App:
    def __init__(self, window):
        self.window = window
        self.window.title("Human Pose Recognition App")

        self.video_frame = Frame(window, bd=2, relief="groove", width=660, height=500, padx=10, pady=10)
        self.video_frame.pack_propagate(False)
        self.video_frame.pack(side=LEFT, padx=10, pady=10)

        self.label = Label(self.video_frame)
        self.label.pack()

        self.info_frame = Frame(window, bd=2, relief="groove", bg="#f0f0f0", width=200)
        self.info_frame.pack(side=RIGHT, fill=BOTH, padx=10, pady=10)

        self.mode_var = StringVar(value="Both")
        self.status_var = StringVar(value="No Action Detected")

        Label(self.info_frame, text="Status", bg="#f0f0f0", font=("Arial", 12, "bold")).pack(pady=5)
        self.status_value_label = Label(self.info_frame, textvariable=self.status_var,
                                       bg="#f0f0f0", fg="blue", font=("Arial", 12),
                                       width=25, height=2, anchor="center", justify="center")
        self.status_value_label.pack(pady=5)

        Label(self.info_frame, text="Mode", bg="#f0f0f0", font=("Arial", 12, "bold")).pack(pady=5)
        self.mode_value_label = Label(self.info_frame, textvariable=self.mode_var,
                                     bg="#f0f0f0", fg="green", font=("Arial", 12),
                                     width=25, height=2, anchor="center", justify="center")
        self.mode_value_label.pack(pady=5)

        Button(self.info_frame, text="Mode: Full", bg="#4CAF50", fg="white",
               command=lambda: self.set_mode("Full"), height=2).pack(pady=5, ipadx=10, fill=BOTH)
        Button(self.info_frame, text="Mode: Crop", bg="#2196F3", fg="white",
               command=lambda: self.set_mode("Crop"), height=2).pack(pady=5, ipadx=10, fill=BOTH)
        Button(self.info_frame, text="Mode: Both", bg="#FFC107", fg="black",
               command=lambda: self.set_mode("Both"), height=2).pack(pady=5, ipadx=10, fill=BOTH)
        Button(self.info_frame, text="Quit", bg="#f44336", fg="white",
               command=window.quit, height=2).pack(pady=20, ipadx=10, fill=BOTH)

        self.cap = cv2.VideoCapture(0)
        self.last_update_time = time.time()
        self.prediction_buffer = []
        self.last_risk_start_time = None
        self.has_alerted = False
        self.alert_count = 0  
        self.update()

    def set_mode(self, mode):
        self.mode_var.set(mode)

    def update(self):
        ret, frame = self.cap.read()
        if ret:
            frame, action = self.process_frame(frame, self.mode_var.get())
            # Thu thập Voting
            self.prediction_buffer.append(action)
            current_time = time.time()
            # Voting mỗi 10 giây
            if current_time - self.last_update_time >= 10:
                if self.prediction_buffer:
                    most_common = Counter(self.prediction_buffer).most_common(1)[0][0]
                    self.status_var.set(f"Detected: {most_common}")
                    self.prediction_buffer.clear()
                    self.last_update_time = current_time
            # Cảnh báo nếu duy trì quá 10 giây
            if action in ['SITTING INCORRECT', 'FALLEN']:
                if self.last_risk_start_time is None:
                    self.last_risk_start_time = current_time
                    self.has_alerted = False
                elif not self.has_alerted and current_time - self.last_risk_start_time >= 10:
                    send_telegram_message(f"⚠️ Cảnh báo: {action} kéo dài quá 10 giây!")
                    self.has_alerted = True
                    self.alert_count += 1
            else:
                self.last_risk_start_time = None
                self.has_alerted = False
            # Hiển thị số cảnh báo trên khung hình
            cv2.putText(frame, f"Alerts: {self.alert_count}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            frame_resized = cv2.resize(frame, (640, 480))
            img = Image.fromarray(frame_resized)
            imgtk = ImageTk.PhotoImage(image=img)
            self.label.imgtk = imgtk
            self.label.configure(image=imgtk)

        self.window.after(10, self.update)

    def process_frame(self, frame, mode):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        full_img = cv2.resize(frame_rgb, (224, 224))
        full_img_input = np.expand_dims(full_img.astype(np.float32) / 255.0, axis=0)

        results = yolo_model.predict(frame_rgb, save=False, stream=True)
        detected = False
        action_text = "No Person Detected"

        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            keypoints = result.keypoints.xy.cpu().numpy()

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box[:4])
                person_crop = frame_rgb[y1:y2, x1:x2]
                if person_crop.size == 0:
                    continue

                person_img = cv2.resize(person_crop, (224, 224))
                person_img_input = np.expand_dims(person_img.astype(np.float32) / 255.0, axis=0)

                if keypoints.shape[1] != 17:
                    continue

                mapped_kp = map_yolo_to_body25(keypoints[i])
                kp_input = np.expand_dims(mapped_kp.flatten(), axis=0)

                if mode == 'Full':
                    preds = model.predict({'image_input': full_img_input, 'keypoint_input': kp_input}, verbose=0)
                elif mode == 'Crop':
                    preds = model.predict({'image_input': person_img_input, 'keypoint_input': kp_input}, verbose=0)
                else:
                    preds_crop = model.predict({'image_input': person_img_input, 'keypoint_input': kp_input}, verbose=0)
                    preds_full = model.predict({'image_input': full_img_input, 'keypoint_input': kp_input}, verbose=0)
                    preds = preds_crop if preds_crop.max() > preds_full.max() else preds_full

                action_text = action_labels.get(np.argmax(preds), "Unknown")
                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_rgb, action_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

                for kp in mapped_kp:
                    x, y, c = kp
                    if c > 0.5:
                        cv2.circle(frame_rgb, (int(x), int(y)), 3, (0, 255, 255), -1)

                detected = True

        if not detected:
            cv2.putText(frame_rgb, "No Person Detected", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        return frame_rgb, action_text

# Chạy App
root = Tk()
app = App(root)
root.mainloop()
