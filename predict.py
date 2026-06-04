import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("flower_model.keras")

class_names = [
    "daisy",
    "dandelion",
    "rose",
    "sunflower",
    "tulip"
]

img = tf.keras.utils.load_img(
    "/Users/s3cube/random/learning ML/test_img/random.jpg",
    target_size=(180,180)
)

img_array = tf.keras.utils.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)

predictions = model.predict(img_array)

score = tf.nn.softmax(predictions[0])

print(
    f"Prediction: {class_names[np.argmax(score)]}"
)
print(
    f"Confidence: {100*np.max(score):.2f}%"
)