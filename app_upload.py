import os
import cv2
import numpy as np
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.graphics import Color, Rectangle
from kivy.graphics.texture import Texture
from kivy.uix.popup import Popup
from kivy.uix.filechooser import FileChooserIconView
from kivy.core.window import Window
from kivy.core.clipboard import Clipboard
from tensorflow.keras.models import load_model

model_error = None
try:
    model = load_model('mnist_digit_recognition_model.h5')
except Exception as e:
    model = None
    model_error = str(e)

class ColoredBox(BoxLayout):
    def __init__(self, bg_color=(0, 0, 0, 0), bg_source=None, **kwargs):
        super().__init__(**kwargs)
        with self.canvas.before:
            if bg_source and os.path.exists(bg_source):
                self._rect = Rectangle(source=bg_source, pos=self.pos, size=self.size)
            else:
                Color(*bg_color)
                self._rect = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._update_rect, size=self._update_rect)

    def _update_rect(self, *args):
        self._rect.pos = self.pos
        self._rect.size = self.size

class StyledRoot(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation='vertical', spacing=12, padding=12, **kwargs)
        with self.canvas.before:
            if os.path.exists('assets/bg.png'):
                self._bg = Rectangle(source='assets/bg.png', pos=self.pos, size=self.size)
            else:
                Color(0.10, 0.12, 0.18, 1)
                self._bg = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._update_bg, size=self._update_bg)

    def _update_bg(self, *args):
        self._bg.pos = self.pos
        self._bg.size = self.size

class UploadDigitApp(App):
    def build(self):
        Window.title = "Digit Upload Recognizer"
        Window.clearcolor = (0.06, 0.07, 0.10, 1)
        layout = StyledRoot()

        header = ColoredBox(bg_color=(0.20, 0.25, 0.45, 0.6), size_hint_y=None, height=70)
        self.label = Label(text="Upload an image with handwritten digits, then press Recognize", font_size=22, color=(1,1,1,1))
        header.add_widget(self.label)

        preview_card = ColoredBox(bg_color=(0.15, 0.16, 0.22, 0.8))
        self.img_widget = Image(allow_stretch=True, keep_ratio=True)
        preview_card.add_widget(self.img_widget)

        result_card = ColoredBox(bg_color=(0.25, 0.20, 0.35, 0.8), size_hint_y=None, height=60)
        self.result_label = Label(text="Recognized: —", font_size=24, color=(1, 0.95, 0.9, 1))
        result_card.add_widget(self.result_label)

        controls = BoxLayout(orientation='horizontal', spacing=12, size_hint_y=None, height=60)
        self.upload_btn = Button(text="Upload Image", font_size=20, background_normal="", background_color=(0.20, 0.60, 0.80, 1))
        self.recognize_btn = Button(text="Recognize", font_size=20, background_normal="", background_color=(0.50, 0.30, 0.80, 1))
        self.clear_btn = Button(text="Clear", font_size=20, background_normal="", background_color=(0.85, 0.35, 0.30, 1))
        self.copy_btn = Button(text="Copy", font_size=20, background_normal="", background_color=(0.25, 0.75, 0.45, 1))
        self.upload_btn.bind(on_press=self.open_file_chooser)
        self.recognize_btn.bind(on_press=self.recognize_uploaded)
        self.clear_btn.bind(on_press=self.clear_image)
        self.copy_btn.bind(on_press=self.copy_to_clipboard)

        controls.add_widget(self.upload_btn)
        controls.add_widget(self.recognize_btn)
        controls.add_widget(self.clear_btn)
        controls.add_widget(self.copy_btn)

        layout.add_widget(header)
        layout.add_widget(preview_card)
        layout.add_widget(result_card)
        layout.add_widget(controls)

        self.last_image = None
        if model is None:
            self.label.text = "Model failed to load"
            if model_error:
                self.label.text = f"Model failed: {model_error}"
            self.result_label.text = "Recognized: —"
        return layout

    def open_file_chooser(self, instance):
        chooser = FileChooserIconView(filters=["*.png", "*.jpg", "*.jpeg", "*.bmp"])
        content = BoxLayout(orientation='vertical')
        content.add_widget(chooser)
        btns = BoxLayout(size_hint_y=None, height=50)
        load_btn = Button(text="Load")
        cancel_btn = Button(text="Cancel")
        btns.add_widget(load_btn)
        btns.add_widget(cancel_btn)
        content.add_widget(btns)
        popup = Popup(title="Select Image", content=content, size_hint=(0.9, 0.9))

        def on_load(_):
            if chooser.selection:
                path = chooser.selection[0]
                img = cv2.imread(path)
                if img is None:
                    self.label.text = "Failed to read image"
                    self.result_label.text = "Recognized: —"
                else:
                    self.last_image = img
                    self.label.text = "Image loaded. Press Recognize"
                    self.result_label.text = "Recognized: —"
                    bgr = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    bgr = cv2.flip(bgr, 0)
                    texture = Texture.create(size=(img.shape[1], img.shape[0]), colorfmt='rgb')
                    texture.blit_buffer(bgr.tobytes(), colorfmt='rgb', bufferfmt='ubyte')
                    self.img_widget.texture = texture
            popup.dismiss()

        def on_cancel(_):
            popup.dismiss()

        load_btn.bind(on_press=on_load)
        cancel_btn.bind(on_press=on_cancel)
        popup.open()

    def recognize_uploaded(self, instance):
        if self.last_image is None:
            self.label.text = "No image loaded"
            self.result_label.text = "Recognized: —"
            return
        if model is None:
            self.label.text = "Model not loaded"
            self.result_label.text = "Recognized: —"
            return
        self.predict_and_update(self.last_image)

    def clear_image(self, instance):
        self.last_image = None
        self.img_widget.texture = None
        self.label.text = "Upload an image with handwritten digits, then press Recognize"
        self.result_label.text = "Recognized: —"

    def copy_to_clipboard(self, instance):
        text = self.result_label.text
        value = text.split("Recognized:", 1)[-1].strip() if "Recognized:" in text else text.strip()
        if value and value != "—":
            Clipboard.copy(value)
            self.label.text = "Copied recognized number to clipboard"
        else:
            self.label.text = "No recognized value to copy"

    def predict_and_update(self, bgr_img):
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
            thresh = cv2.dilate(thresh, kernel, iterations=1)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                self.label.text = "No digit found"
                self.result_label.text = "Recognized: —"
                return
        boxes = []
        area_min = (thresh.shape[0] * thresh.shape[1]) * 0.001
        for c in contours:
            x2, y2, w2, h2 = cv2.boundingRect(c)
            if w2 * h2 >= area_min:
                boxes.append((x2, y2, w2, h2))
        if not boxes:
            self.label.text = "No digit found"
            self.result_label.text = "Recognized: —"
            return
        boxes_sorted = sorted(boxes, key=lambda b: b[1])
        row_gap = max(10, int(0.08 * thresh.shape[0]))
        rows = []
        for b in boxes_sorted:
            cy = b[1] + b[3] // 2
            if not rows:
                rows.append([b])
            else:
                last_anchor = rows[-1][0][1] + rows[-1][0][3] // 2
                if abs(cy - last_anchor) <= row_gap:
                    rows[-1].append(b)
                else:
                    rows.append([b])
        for r in rows:
            r.sort(key=lambda b: b[0])
        digits_rows = []
        confs = []
        for row in rows:
            digits = []
            for x2, y2, w2, h2 in row:
                pad = max(2, int(0.05 * max(w2, h2)))
                x3 = max(0, x2 - pad)
                y3 = max(0, y2 - pad)
                w3 = min(thresh.shape[1] - x3, w2 + 2 * pad)
                h3 = min(thresh.shape[0] - y3, h2 + 2 * pad)
                digit = thresh[y3:y3+h3, x3:x3+w3]
                digit = self.deskew(digit)
                h4, w4 = digit.shape
                size = max(h4, w4)
                square = np.zeros((size, size), dtype=np.uint8)
                y_off = (size - h4) // 2
                x_off = (size - w4) // 2
                square[y_off:y_off+h4, x_off:x_off+w4] = digit
                resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
                inp = resized.astype(np.float32) / 255.0
                inp = inp.reshape(1, 28, 28, 1)
                if model is None:
                    self.label.text = "Model not loaded"
                    self.result_label.text = "Recognized: —"
                    return
                pred = model.predict(inp, verbose=0)
                digits.append(str(int(np.argmax(pred))))
                confs.append(float(np.max(pred)))
            digits_rows.append("".join(digits))
        s = " ".join(digits_rows)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        self.result_label.text = f"Recognized: {s}"

    def deskew(self, img):
        m = cv2.moments(img)
        if abs(m['mu02']) < 1e-2:
            return img
        skew = m['mu11'] / m['mu02']
        h, w = img.shape
        M = np.float32([[1, skew, -0.5 * w * skew], [0, 1, 0]])
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def on_stop(self):
        pass

if __name__ == '__main__':
    UploadDigitApp().run()
