import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

model = tf.keras.models.load_model("mobilenet_model.h5")

img_path = "lionImage.jpg"
img = image.load_img(img_path, target_size=(224, 224))

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

img_array = preprocess_input(img_array)

predictions = model.predict(img_array)

decoded = decode_predictions(predictions, top=3)[0]

print("Predictions:")
for _, label, confidence in decoded:
    print(label, confidence)
