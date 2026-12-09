IMG_SIZE = 128
EPOCHS = 20
BATCH_SIZE = 16

import json
from pathlib import Path
import numpy as np
import tensorflow as tf
tf.keras.utils.set_random_seed(42)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data' / 'ASL_Gestures_36_Classes'
for split in ('train', 'test'):
    if not (DATA_DIR / split).is_dir():
        raise FileNotFoundError(f'Dataset split not found: {DATA_DIR / split}')

def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / split, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        label_mode='categorical', shuffle=shuffle, seed=42,
        interpolation='nearest')

def aggressive(x):
    x = augment(x, training=True)
    blurred = tf.nn.depthwise_conv2d(x, blur_kernel, [1, 1, 1, 1], 'SAME')
    x = tf.where(tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < 0.5, blurred, x)
    return tf.clip_by_value(x, 0, 1)


def originals_plus_augmented(x, y):
    return tf.concat([x, aggressive(x)], 0), tf.concat([y, y], 0)
def representative_data():
    for x, _ in load('train', True).unbatch().take(500):
      yield [tf.cast(x[None], tf.float32) / 255.0]

train_raw = load('train', shuffle=True)
test_raw = load('test', shuffle=False)
CLASS_NAMES = train_raw.class_names

test_ds = test_raw.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)).cache()

augment = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(7 / 360),
    tf.keras.layers.RandomZoom(0.25),
    tf.keras.layers.RandomTranslation(0.15, 0.15),
    tf.keras.layers.RandomBrightness(0.6, value_range=(0, 1)),
    tf.keras.layers.RandomContrast(0.4),
    tf.keras.layers.GaussianNoise(0.15),
])
blur_kernel = tf.tile((tf.constant([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16)[:, :, None, None],
                      [1, 1, 3, 1])

train_ds = (train_raw.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)).map(originals_plus_augmented).prefetch(2))

L = tf.keras.layers
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), alpha=.35, include_top=False, weights='imagenet')
base.trainable = False
inputs = L.Input((IMG_SIZE, IMG_SIZE, 3))
x = L.Rescaling(2.0, offset=-1.0)(inputs)
x = base(x, training=False)
x = L.Conv2D(64, 1, activation='relu')(x)
x = L.Flatten()(x)
x = L.Dropout(0.4)(x)
model = tf.keras.Model(inputs, L.Dense(len(CLASS_NAMES), activation='softmax')(x))


model.compile(tf.keras.optimizers.Adam(1e-3), 'categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])



converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
int8_model = converter.convert()

interp = tf.lite.Interpreter(model_content=int8_model)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
scale, zero = inp['quantization']
correct = total = 0
for x, y in test_raw.unbatch():
    q = np.clip(np.round(x.numpy() / 255.0 / scale + zero), -128, 127).astype(np.int8)
    interp.set_tensor(inp['index'], q[None])
    interp.invoke()
    correct += interp.get_tensor(out['index'])[0].argmax() == np.argmax(y)
    total += 1
print(f'int8 test accuracy: {correct / total:.3f}')


rows = ',\n  '.join(', '.join(f'0x{b:02x}' for b in int8_model[i:i + 16])
                     for i in range(0, len(int8_model), 16))
Path('include/kws_model_data.h').write_text(
    '#pragma once\n#include <cstdint>\n'
    f'alignas(16) const unsigned char kKwsModel[] = {{\n  {rows}\n}};\n'
    f'constexpr int kKwsLabelCount = {len(CLASS_NAMES)};\n'
    'const char* const kKwsLabels[] = {' + ', '.join(json.dumps(c) for c in CLASS_NAMES) + '};\n')