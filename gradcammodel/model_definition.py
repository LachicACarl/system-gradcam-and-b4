import tensorflow as tf
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras import layers

# Create DenseNet201 base model without top classification layers
densenet_model = DenseNet201(include_top=False, input_shape=(224,224,3))

# Freeze all layers in the base model
for layer in densenet_model.layers:
    layer.trainable = False

# Add custom classification layers
Flattened_layer = layers.Flatten()(densenet_model.output)
output_layer = layers.Dense(10, activation='softmax')(Flattened_layer)

# Create the final model
final_model = tf.keras.models.Model(inputs=densenet_model.input, outputs=output_layer)