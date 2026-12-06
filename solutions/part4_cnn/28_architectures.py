"""
STEP 28 — Famous CNN architectures: ResNet and Inception blocks    (CNN Study Guide, Modules 11–13)
-------------------------------------------------------------------------------------
How CNN design evolved:
    LeNet-5 (1998)    conv -> pool -> conv -> pool -> dense. Read cheque digits. ~60k params
    AlexNet (2012)    deeper, ReLU, dropout, GPUs; won ImageNet and started the deep-learning boom
    GoogLeNet (2014)  Inception modules: several kernel sizes side by side, 1x1 "bottlenecks"
    ResNet (2015)     residual blocks with skip connections: output = F(x) + x. 152 layers trainable

Ideas you will build with the Functional API:
  * Stack small kernels: two 3x3 convs see a 5x5 area, with FEWER parameters than one 5x5 conv.
  * Residual block:  x -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+ shortcut) -> ReLU
      The shortcut is x itself. When the shape changes (stride 2 or more filters), it becomes a
      1x1 conv with stride 2 (+ BN) so the two branches can be added.
      Why it works: the gradient flows straight back through the "+" (no vanishing gradients),
      and a block can learn F(x) = 0, i.e. "do nothing", if extra depth doesn't help.
  * Inception module: four branches on the same input, concatenated along depth:
      1x1  |  1x1 -> 3x3  |  1x1 -> 5x5  |  3x3 max-pool -> 1x1
      The 1x1 convs first shrink the depth (bottleneck), which makes the 3x3/5x5 convs cheap.
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import layers
from utils.data import fashion_mnist, quick


def conv_params(kh, kw, c_in, filters):
    return (kh * kw * c_in + 1) * filters


def bn():
    # momentum 0.9: the running statistics used at prediction time warm up faster (see step 23)
    return layers.BatchNormalization(momentum=0.9)


def residual_block(x, filters, stride=1):
    """x: a Keras tensor (N, H, W, C) -> (N, H/stride, W/stride, filters)"""
    shortcut = x
    #>> TODO: main path Conv(filters, 3, strides=stride, same, no bias) -> bn() -> ReLU -> Conv(filters, 3, same, no bias) -> bn()
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = bn()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = bn()(y)
    #<<
    #>> TODO: if stride != 1 or the channel count changes: shortcut = Conv(filters, 1, strides=stride, no bias) -> bn()
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(x)
        shortcut = bn()(shortcut)
    #<<
    #>> TODO: add the two branches, then ReLU
    return layers.Activation("relu")(layers.Add()([y, shortcut]))
    #<<


def inception_module(x, f1, f3_reduce, f3, f5_reduce, f5, f_pool):
    """Four parallel branches, concatenated along the channel axis -> f1 + f3 + f5 + f_pool channels."""
    conv = lambda f, k: layers.Conv2D(f, k, padding="same", activation="relu")
    #>> TODO: b1 = 1x1(f1); b2 = 1x1(f3_reduce) -> 3x3(f3); b3 = 1x1(f5_reduce) -> 5x5(f5); b4 = MaxPool(3, strides=1, same) -> 1x1(f_pool); Concatenate(axis=-1)
    b1 = conv(f1, 1)(x)
    b2 = conv(f3, 3)(conv(f3_reduce, 1)(x))
    b3 = conv(f5, 5)(conv(f5_reduce, 1)(x))
    b4 = conv(f_pool, 1)(layers.MaxPooling2D(3, strides=1, padding="same")(x))
    return layers.Concatenate(axis=-1)([b1, b2, b3, b4])
    #<<


def small_resnet(n_classes=10):
    """28x28x1 -> Conv32 -> res(32) -> res(64, /2) -> res(128, /2) -> GlobalAvgPool -> Dense"""
    inputs = keras.Input((28, 28, 1))
    #>> TODO: stem Conv(32, 3, same, relu), then the three residual blocks, GlobalAveragePooling2D, Dense(n_classes, softmax)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 128, stride=2)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    #<<
    return keras.Model(inputs, outputs, name="small_resnet")


if __name__ == "__main__":
    # 1. Small kernels win: two stacked 3x3 (C -> C) vs one 5x5 — same 5x5 view of the input
    C = 64
    two_3x3, one_5x5 = 2 * conv_params(3, 3, C, C), conv_params(5, 5, C, C)
    print(f"two 3x3 convs: {two_3x3:,} params   one 5x5 conv: {one_5x5:,} params")
    assert two_3x3 < one_5x5

    # 2. Residual block shapes and the projection shortcut
    inp = keras.Input((28, 28, 32))
    same = keras.Model(inp, residual_block(inp, 32))
    down = keras.Model(inp, residual_block(inp, 64, stride=2))
    assert same.output.shape[1:] == (28, 28, 32) and down.output.shape[1:] == (14, 14, 64)
    one_by_one = [l for l in down.layers if isinstance(l, layers.Conv2D) and l.kernel_size == (1, 1)]
    assert len(one_by_one) == 1 and one_by_one[0].strides == (2, 2), "stride-2 block needs a 1x1 stride-2 shortcut"
    assert not any(isinstance(l, layers.Conv2D) and l.kernel_size == (1, 1) for l in same.layers), \
        "identity shortcut when the shape doesn't change"

    # 3. Inception module: depth = sum of branch depths, height/width unchanged (the GoogLeNet 3a sizes)
    inp = keras.Input((28, 28, 192))
    inc = keras.Model(inp, inception_module(inp, 64, 96, 128, 16, 32, 32))
    assert inc.output.shape[1:] == (28, 28, 64 + 128 + 32 + 32)
    no_bottleneck = conv_params(3, 3, 192, 128) + conv_params(5, 5, 192, 32)
    with_bottleneck = (conv_params(1, 1, 192, 96) + conv_params(3, 3, 96, 128)
                       + conv_params(1, 1, 192, 16) + conv_params(5, 5, 16, 32))
    print(f"3x3 + 5x5 branches without 1x1 bottlenecks: {no_bottleneck:,} params, with: {with_bottleneck:,}")
    assert with_bottleneck < no_bottleneck

    # 4. Train a small ResNet on Fashion-MNIST
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=False)
    keras.utils.set_random_seed(0)
    model = small_resnet()
    print(f"small ResNet: {model.count_params():,} parameters, {len(model.layers)} layers")
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=2 if quick() else 8, batch_size=64, validation_split=0.1, verbose=2)
    acc = model.evaluate(X_te, y_te, verbose=0)[1]
    print(f"test accuracy {acc:.3f}  (step 22's plain CNN: ~0.91)")
    assert acc > (0.60 if quick() else 0.91)
    print("Step 28 passed")
    # THINK: remove the shortcut (return ReLU(y) only) and train again. With 3 blocks there's little
    #        difference. Why do skip connections matter far more at 50+ layers? (Session 85 §5)
    # TRY:   build a mini-GoogLeNet: stem conv -> 2 inception modules -> GlobalAveragePooling -> Dense.
