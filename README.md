# ASL Interpreter

Recognizes American Sign Language (ASL) alphabet signs in images. A MobileNetV2 model is trained with transfer learning in TensorFlow and Keras, converted to an 8-bit TensorFlow Lite model, and deployed on a Raspberry Pi 5. Built with [Hunter Pellerin](https://github.com/Hunter-Pellerin).

## How it works

### 1. Transfer learning (`signlanguage.py`)

- Loads the images in `ASL_Alphabet_Dataset/asl_alphabet_train` (one folder per class) at 224 x 224 pixels and splits them 90/10 into training and validation sets.
- Scales the pixels to the range -1 to 1.
- Uses MobileNetV2, pretrained on ImageNet, as a frozen feature extractor and adds a new head: global average pooling, two dense layers of 128 units (ReLU, dropout 0.5) and a softmax layer with one output per class.
- Trains for 20 epochs with Adam (learning rate 0.0001) and sparse categorical cross-entropy, prints the validation accuracy, saves the model to `asl_image_classifier_mobilenetv2_480x480.h5` and plots the training and validation accuracy. If that file already exists, the script loads it and keeps training.

### 2. TensorFlow Lite conversion (`tf_to_tflite.py`)

Converts the Keras model with post-training integer quantization (`TFLITE_BUILTINS_INT8`), calibrated on 100 batches of training images, and writes `my_sign_language_model_quantized_uint8.tflite`.

### 3. Raspberry Pi 5

The code that runs the model on the Pi is not in this repo.

## Files

| File | What it is |
| --- | --- |
| `signlanguage.py` | Training script |
| `tf_to_tflite.py` | Conversion script |
| `asl_image_classifier_mobilenetv2_480x480.h5` | The Keras model `signlanguage.py` trains and saves (11.1 MB) |
| `asl_image_classifier.h5` | Keras model (11.1 MB) |
| `my_sign_language_model_quantized.tflite` | Quantized TensorFlow Lite model (2.6 MB) |
| `my_sign_language_model_quantized_uint8_edgetpu.tflite` | Quantized TensorFlow Lite model (3.0 MB) |

## Run it

Training and conversion need Python with TensorFlow:

```bash
python -m venv .venv
source .venv/bin/activate
pip install tensorflow matplotlib numpy
```

Put the dataset at `ASL_Alphabet_Dataset/asl_alphabet_train/<class>/<images>`, then run:

```bash
python signlanguage.py   # train, or keep training the saved model
python tf_to_tflite.py   # write the quantized .tflite model
```

## Credits

Built with Hunter Pellerin, who updated the training to run on either CPU or GPU, updated the TensorFlow Lite conversion and updated the models.
