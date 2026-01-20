#Import Libraries
from flask import Flask, render_template, request, url_for
from voice_generator import VoiceGenerator
from mascot_cnn import MascotFeatureExtractor
from mascot_animation import MascotAnimator
from emotion_detector import EmotionDetector
import os
import time

app = Flask(__name__, static_folder='static', template_folder='templates')


UPLOAD_FOLDER = os.path.join("static", "uploads")
ANIMATION_FOLDER = os.path.join("static", "animation")
AUDIO_FOLDER = os.path.join("static", "audio")


FOMM_FOLDER = os.path.join("D:/MascotAI/src/first_order_motion_model")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ANIMATION_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

print(f"✅ Using FOMM folder from: {FOMM_FOLDER}")


try:
    emotion_model = EmotionDetector(
        model_path='models/emotion_lstm_model.h5',
        tokenizer_path='models/tokenizer.pkl'
    )
except Exception as e:
    print("⚠️ Emotion model not found. Using dummy detector.")
    class DummyEmotionDetector:
        def predict_emotion(self, text):
            return {"emotion": "joy", "confidence": 1.0}
    emotion_model = DummyEmotionDetector()

feature_extractor = MascotFeatureExtractor()


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        text = request.form['text']
        img_file = request.files.get('mascot_image')

        if img_file and text.strip():
            
            img_path = os.path.join(UPLOAD_FOLDER, img_file.filename)
            img_file.save(img_path)

            
            _ = feature_extractor.extract_features(img_path)

            
            emotion_result = emotion_model.predict_emotion(text)

            
            audio_filename = f"voice_{int(time.time())}.mp3"
            voice_gen = VoiceGenerator(output_dir=AUDIO_FOLDER)
            audio_path = voice_gen.generate_voice(
                text,
                emotion=emotion_result.get("emotion", "joy")
            )

            
            animation_filename = f"anim_{int(time.time())}.mp4"
            animator = MascotAnimator(img_path)

            
            driving_video_path = os.path.join("static", "driving_videos", "default.mp4")
            animator.animate(
                driving_video_path,
                save_path=os.path.join(ANIMATION_FOLDER, animation_filename)
            )

            return render_template(
                "result.html",
                image_file=img_file.filename,
                audio_file=os.path.basename(audio_path),
                animation_file=animation_filename,
                text_output=text,
                emotion=emotion_result
            )

    return render_template("index.html")



if __name__ == "__main__":
    app.run(debug=True)

