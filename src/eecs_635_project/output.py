from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import img_to_array, load_img


def quantize_input(images, detail):
    scale, zero = detail['quantization']
    return np.clip(
        np.floor(np.asarray(images, np.float32) / scale + zero + 0.5),
        -128,
        127,
    ).astype(np.int8)


def tflite_predict(model_bytes, images):
    interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    assert inp['dtype'] == np.int8
    assert out['dtype'] == np.int8

    results = []
    image_paths = list(getattr(images, 'filepaths', []))
    for path in image_paths:
            image = img_to_array(load_img(path, target_size=(128, 128))) / 255.0
            interpreter.set_tensor(inp['index'], quantize_input(image[None], inp))
            interpreter.invoke()
            probabilities = (
                interpreter.get_tensor(out['index'])[0].astype(np.float32)
                - out['quantization'][1]
            ) * out['quantization'][0]
            results.append(probabilities)

    return np.asarray(results), inp, out


def convert_model(model: tf.keras.Model, training_images,
                  test_images, output_dir: Path = Path('models')) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    float_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    (output_dir / 'asl_model-float32.tflite').write_bytes(float_bytes)

    def representative_data():
        samples = []
        image_paths = list(getattr(training_images, 'filepaths', []))
        for path in image_paths[:160]:
                image = img_to_array(load_img(path, target_size=(128, 128))) / 255.0
                samples.append([np.asarray(image, np.float32)[None]])
        return samples

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_bytes = converter.convert()
    (output_dir / 'asl_model-int8.tflite').write_bytes(int8_bytes)
    print('Float bytes:', len(float_bytes), 'Int8 bytes:', len(int8_bytes))

    probabilities, input_detail, output_detail = tflite_predict(int8_bytes, test_images)
    print('Input:', input_detail['shape'], input_detail['dtype'], input_detail['quantization'])
    print('Output:', output_detail['shape'], output_detail['dtype'], output_detail['quantization'])
    print('Test predictions:', probabilities.shape)
