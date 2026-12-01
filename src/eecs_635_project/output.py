from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import img_to_array, load_img
def export_headers(model, labels, _fixture_index=None, destination=Path('models')):
    """Export a TensorFlow Lite model and its labels as a C++ header."""
    import hashlib
    import json

    from tensorflow.lite.python import schema_py_generated as schema

    graph = schema.Model.GetRootAsModel(model, 0)
    allowed = {schema.BuiltinOperator.CONV_2D, schema.BuiltinOperator.MAX_POOL_2D,
               schema.BuiltinOperator.RESHAPE, schema.BuiltinOperator.FULLY_CONNECTED,
               schema.BuiltinOperator.SOFTMAX, schema.BuiltinOperator.MEAN}
    for i in range(graph.OperatorCodesLength()):
        code = graph.OperatorCodes(i)
        builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
        if builtin not in allowed:
            raise ValueError(f'Unsupported firmware operator: {builtin}; update resolver before exporting')

    label_values = np.asarray(labels)
    if label_values.ndim > 1:
        label_values = np.arange(label_values.shape[-1])
    elif np.issubdtype(label_values.dtype, np.number):
        label_values = np.unique(label_values)
    label_values = list(dict.fromkeys(str(label) for label in label_values))
    if not label_values:
        raise ValueError('At least one label is required')

    def array(ctype, name, values, width=16, alignment=''):
        values = list(values)
        rows = [', '.join(str(v) for v in values[i:i+width]) for i in range(0, len(values), width)]
        return f'{alignment}const {ctype} {name}[] = {{\n  ' + ',\n  '.join(rows) + '\n};\n'

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(model).hexdigest()
    text = f'// Generated model. SHA256: {digest}\n#pragma once\n#include <cstdint>\n'
    text += array('unsigned char', 'kKwsModel', (f'0x{v:02x}' for v in model), alignment='alignas(16) ')
    text += f'constexpr int kKwsLabelCount = {len(label_values)};\n'
    text += 'const char* const kKwsLabels[] = {' + ', '.join(
        json.dumps(label, ensure_ascii=True) for label in label_values
    ) + '};\n'
    (destination/'kws_model_data.h').write_text(text)
    return digest

# exports the model to a .h file to be used in the microcontroller
def export_model(model: tf.keras.Model, training_images, test_images, output_dir: Path = Path('models')) -> bytes:
    int8_tflite = convert_model(model, training_images, test_images, output_dir)
    y_test = getattr(test_images, 'labels', None)
    # get the labels 
    labels = getattr(test_images, 'labels', None)
    if y_test is None:
        raise ValueError("Test images must have labels")  # noqa: TRY003
    fixture_index = int(np.flatnonzero(y_test == 0)[0])     # pyright: ignore[reportAny]
    model_sha = export_headers(int8_tflite, labels, fixture_index)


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
                  test_images, output_dir: Path = Path('models')) -> bytes:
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
    return int8_bytes
