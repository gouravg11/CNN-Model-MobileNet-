import tensorflow as tf
model = tf.keras.applications.MobileNetV2(
    weights='imagenet',
    input_shape=(224, 224, 3)
)
model.save("mobilenet_model.h5")
