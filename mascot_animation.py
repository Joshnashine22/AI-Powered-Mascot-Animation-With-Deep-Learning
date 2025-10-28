import os
import torch
import imageio
import sys
import numpy as np
import cv2
import glob

sys.path.append(os.path.join(os.getcwd(), "first_order_motion_model"))
from demo import load_checkpoints, make_animation


class MascotAnimator:

    def __init__(self, img_path):
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"❌ Image not found: {img_path}")
        self.img_path = img_path

      
        fomm_dir = os.path.join(os.getcwd(), "first_order_motion_model")

        checkpoint_files = glob.glob(os.path.join(fomm_dir, "vox-adv-cpk.pth"))
        config_files = glob.glob(os.path.join(fomm_dir, "vox-256*.yaml"))

        if not checkpoint_files:
            raise FileNotFoundError("❌ vox-adv-cpk.pth not found in first_order_motion_model/")
        if not config_files:
            raise FileNotFoundError("❌ vox-256.yaml not found in first_order_motion_model/")

        checkpoint_path = checkpoint_files[0]
        config_path = config_files[0]

        print(f"📘 Using config: {config_path}")
        print(f"📗 Using checkpoint: {checkpoint_path}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚙️ Running on: {self.device}")

        try:
            self.generator, self.kp_detector = load_checkpoints(
                config_path=config_path,
                checkpoint_path=checkpoint_path
            )
        except Exception as e:
            print(f"⚠️ Model loading failed: {e}")
            print("Retrying on CPU...")
            self.generator, self.kp_detector = load_checkpoints(
                config_path=config_path,
                checkpoint_path=checkpoint_path
            )

        self.generator.to(self.device)
        self.kp_detector.to(self.device)

       
        self.animation_dir = os.path.join("static", "animation")
        os.makedirs(self.animation_dir, exist_ok=True)

  
    def preprocess_image(self, img_path):
        """Resize and center-crop mascot image safely for animation"""
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"❌ Could not read image: {img_path}")


        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w, _ = img.shape
        min_side = min(h, w)
        start_x = (w - min_side) // 2
        start_y = (h - min_side) // 2
        img_cropped = img[start_y:start_y + min_side, start_x:start_x + min_side]

     
        img_resized = cv2.resize(img_cropped, (256, 256))

        img_norm = img_resized.astype(np.float32) / 255.0

        debug_path = os.path.join("static", "debug_processed.png")
        cv2.imwrite(debug_path, cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
        print(f"🖼️ Preprocessed mascot image saved at {debug_path}")

        return img_norm

    def animate(self, driving_video_path, save_path=None, apply_cartoon=True):
        """Generate animation using FOMM and optional cartoon filter"""
        if save_path is None:
            save_path = os.path.join(self.animation_dir, "mascot_anim.mp4")

        if not os.path.exists(driving_video_path):
            raise FileNotFoundError(f"❌ Driving video not found: {driving_video_path}")

     
        source_image = self.preprocess_image(self.img_path)

  
        reader = imageio.get_reader(driving_video_path)
        driving_frames = []
        for frame in reader:
            frame = cv2.resize(frame, (256, 256))
            frame = frame.astype(np.float32) / 255.0
            driving_frames.append(frame)
        reader.close()

        print(f"🎬 Loaded {len(driving_frames)} driving frames")

    
        print("🚀 Generating animation...")
        predictions = make_animation(
            source_image,
            driving_frames,
            self.generator,
            self.kp_detector,
            relative=True,
            adapt_movement_scale=True
        )

      
        temp_path = save_path.replace(".mp4", "_temp.mp4")
        writer = imageio.get_writer(temp_path, fps=30)
        for frame in predictions:
            writer.append_data((frame * 255).astype(np.uint8))
        writer.close()

       
        if apply_cartoon:
            self._apply_cartoon_filter(temp_path, save_path)
            os.remove(temp_path)
        else:
            os.rename(temp_path, save_path)

        print(f"✅ Animation saved successfully at: {save_path}")
        return save_path


    def _apply_cartoon_filter(self, video_path, output_path):
        """Apply a mild cartoon effect to smooth animation output"""
        cap = cv2.VideoCapture(video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            color = cv2.bilateralFilter(frame, 9, 150, 150)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 7)
            edges = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY, 9, 9
            )
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            cartoon_frame = cv2.bitwise_and(color, edges_colored)
            out.write(cartoon_frame)

        cap.release()
        out.release()
        print(f" Cartoon effect applied → {output_path}")
