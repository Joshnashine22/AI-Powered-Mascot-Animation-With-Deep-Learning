import pyttsx3
import os

class VoiceGenerator:
    def __init__(self, output_dir="static/audio"):
        self.engine = pyttsx3.init()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_voice(self, text, emotion="joy"):
        
        rate = 130       
        volume = 1.0    
        voice_id = self.engine.getProperty('voices')[0].id  

        self.engine.setProperty('rate', rate)
        self.engine.setProperty('volume', volume)
        voices = self.engine.getProperty('voices')
        for i, v in enumerate(voices):
             print(i, v.name, v.id)
             self.engine.setProperty('voice', voices[1].id)  

        # Save audio file
        audio_path = os.path.join(self.output_dir, f"{emotion}.mp3")
        self.engine.save_to_file(text, audio_path)
        self.engine.runAndWait()
        return audio_path
