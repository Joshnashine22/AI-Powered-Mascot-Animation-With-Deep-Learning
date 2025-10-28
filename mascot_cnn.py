# src/mascot_cnn.py

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import numpy as np
import os

class MascotFeatureExtractor:
    def __init__(self):
       
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

      
        self.feature_vector_model = Model(inputs=base_model.input, outputs=base_model.output)

        self.feature_map_model = Model(inputs=base_model.input, outputs=base_model.get_layer('block5_conv3').output)

    def extract_feature_vector(self, img_path):
       
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Mascot image not found: {img_path}")

        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        features = self.feature_vector_model.predict(img_array, verbose=0)
        features_flat = np.mean(features, axis=(1, 2)).flatten()  
        return features_flat

    def extract_feature_map(self, img_path):
    
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Mascot image not found: {img_path}")

        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        feature_map = self.feature_map_model.predict(img_array, verbose=0)  
        return feature_map[0]  

    def extract_features(self, img_path):
  
        return self.extract_feature_vector(img_path)
