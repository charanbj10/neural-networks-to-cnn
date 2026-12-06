"""
STEP 26 — Transfer learning: MobileNetV2 flower classifier   (class notes: Session 85 §7, Session 86 §4, §6)
-------------------------------------------------------------------------------------
"Keep the head, cut the tail": reuse the INPUT side of a network trained on ImageNet, freeze it,
replace the OUTPUT side with your own layer, and train only that.
    1. 5 flower classes; folder names are the labels                 (~3,670 photos, 220 MB download)
    2. resize to 224x224 — the size MobileNetV2 expects; batches of 32 -> (32, 224, 224, 3)
    3. preprocess_input scales pixels to the range the model expects (via .map, lazily)
    4. MobileNetV2(include_top=False) drops ImageNet's classifier -> output 7x7x1280
    5. base_model.trainable = False BEFORE compiling
    6. GlobalAveragePooling2D: 7x7x1280 -> 1,280 numbers
    7. Dense(5): (1,280 + 1) x 5 = 6,405 trainable weights; everything else frozen
    8. Adam + SparseCategoricalCrossentropy(from_logits=True); Dense has no activation -> logits
    9. FINE-TUNING (Session 86 §4: upper layers can be fine-tuned too): unfreeze the last ~20 layers
       of the base, recompile with a tiny learning rate (1e-5) so the pre-trained weights move only
       a little, and train 2 more epochs. Calling base(x, training=False) keeps its batch-norm
       layers in prediction mode even after unfreezing.
Not run by check.py (big download). Run it yourself:  python part5_transfer_learning/26_mobilenet_flowers.py
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from utils.data import quick

URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
IMG = (224, 224)


def flower_dir():
    path = Path(keras.utils.get_file("flower_photos", origin=URL, extract=True))
    return next(p.parent for p in path.rglob("daisy") if p.is_dir())   # folder holding the 5 class folders


def load_datasets(batch_size=32):
    common = dict(directory=flower_dir(), validation_split=0.2, seed=123, image_size=IMG, batch_size=batch_size)
    train = keras.utils.image_dataset_from_directory(subset="training", **common)
    val = keras.utils.image_dataset_from_directory(subset="validation", **common)
    classes = train.class_names
    prep = keras.applications.mobilenet_v2.preprocess_input
    #>> TODO: apply prep to the images with .map(lambda x, y: (prep(x), y)); add .prefetch(tf.data.AUTOTUNE)
    train = train.map(lambda x, y: (prep(x), y)).prefetch(tf.data.AUTOTUNE)
    val = val.map(lambda x, y: (prep(x), y)).prefetch(tf.data.AUTOTUNE)
    #<<
    return train, val, classes


def build_model(n_classes):
    #>> TODO: base = MobileNetV2(input_shape=IMG+(3,), include_top=False, weights="imagenet"); freeze it; Functional: inputs -> base(inputs, training=False) -> GlobalAveragePooling2D -> Dense(n_classes)
    base = keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = keras.Input(IMG + (3,))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(n_classes)(x)
    model = keras.Model(inputs, outputs)
    #<<
    return model, base


def count_trainable(model):
    return sum(int(np.prod(w.shape)) for w in model.trainable_weights)


def fine_tune(model, base, train, val, n_unfreeze=20, epochs=2):
    """Unfreeze the last n_unfreeze layers of base, recompile with Adam(1e-5), train."""
    #>> TODO: base.trainable = True; then set trainable = False for base.layers[:-n_unfreeze]; compile (same loss/metrics, Adam(1e-5)); fit
    base.trainable = True
    for layer in base.layers[:-n_unfreeze]:
        layer.trainable = False
    model.compile(keras.optimizers.Adam(1e-5),
                  keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return model.fit(train, validation_data=val, epochs=epochs)
    #<<


if __name__ == "__main__":
    train, val, classes = load_datasets()
    print("classes:", classes)
    model, base = build_model(len(classes))
    model.summary()
    print("base output shape:", base.output.shape)                       # (None, 7, 7, 1280)
    trainable = count_trainable(model)
    assert trainable == (1280 + 1) * len(classes) == 6405, trainable

    model.compile(keras.optimizers.Adam(1e-3),
                  keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    if quick():
        train, val = train.take(10), val.take(5)
    model.fit(train, validation_data=val, epochs=1 if quick() else 5)

    images, labels = next(iter(val))
    logits = model.predict(images[:5], verbose=0)
    probs = keras.ops.softmax(logits).numpy()
    for l, p, z in zip(labels[:5].numpy(), probs, logits):
        print(f"true {classes[l]:11s} predicted {classes[p.argmax()]:11s} ({p.max():.0%})   raw logits {np.round(z, 1)}")

    before = model.evaluate(val, verbose=0)[1]
    fine_tune(model, base, train, val, n_unfreeze=20, epochs=1 if quick() else 2)
    after_trainable = count_trainable(model)
    print(f"trainable params: {trainable:,} -> {after_trainable:,} after unfreezing the last 20 layers")
    print(f"validation accuracy: {before:.3f} -> {model.evaluate(val, verbose=0)[1]:.3f} after fine-tuning")
    assert after_trainable > trainable, "unfreezing should add trainable weights"
    assert not base.layers[0].trainable and base.layers[-1].trainable
    print("Step 26 passed")
    # THINK: why such a small learning rate for fine-tuning? What could a big one do to the
    #        ImageNet features the base already learned?
    # HOMEWORK (Session 86): swap MobileNetV2 for EfficientNetB0 or a Hugging Face model; read its model card.
