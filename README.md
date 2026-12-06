# Neural Networks → CNNs, step by step

A hands-on path from a single neuron to convolutional networks and transfer learning, built around
the class notes for **Sessions 85–87 (Deep Learning and CNNs)**. You build every idea **by hand in
NumPy first**, then use **TensorFlow/Keras** (the framework used in class).

📒 **Class notes:** [Sessions 85-87 Class Notes - Deep Learning and CNNs](https://claude.ai/artifact/5A4T5NVgiSVXpTq7zDWTfo)
· 📘 **Slides:** [CNN Study Guide - Learn One Module at a Time](https://claude.ai/artifact/Lm45cXtZ4jcvTWpzLVsKoF)

In the "Source" column of the study plan, *S85 §5* means session 85, section 5 of the class notes,
and *M8* means module 8 of the CNN Study Guide.

30 small steps in 5 parts (3 of them optional). Each step is one Python file with:
- the concept at the top, with a pointer to the class session it comes from
- `TODO`s for you to fill in
- checks at the bottom that tell you if you got it right

```mermaid
flowchart LR
    P1["Part 1<br/>Foundations<br/>neuron · activations<br/>losses · gradient descent"] --> P2["Part 2<br/>MLP from scratch<br/>backprop · init · batch norm<br/>dropout · optimizers"]
    P2 --> P3["Part 3<br/>Keras<br/>GradientTape · custom layers<br/>training tricks · regularization"]
    P3 --> P4["Part 4<br/>CNN<br/>images · convolution by hand<br/>Fashion-MNIST CNN"]
    P4 --> P5["Part 5<br/>Transfer learning<br/>MobileNetV2 flowers<br/>quantization"]
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python check.py part1          # see what's left to do
```

## How to work through a step

1. Open the step file and read the docstring at the top.
2. Replace each `raise NotImplementedError` with your code. The comment above it is a hint.
3. Run the file: `python part1_foundations/01_neuron.py`. It prints `Step N passed` when correct.
4. Answer the `THINK` / `TRY` questions at the bottom, and note your answers in `notes/`.
5. Stuck for more than 20 minutes? Compare with the same file in `solutions/`.

Check your progress any time:

```bash
python check.py               # every step: PASS / TODO / FAIL
python check.py part3         # one part
python check.py 18            # one step
python check.py --solutions   # run the reference solutions (all should pass)
```

`check.py` runs on reduced data (`QUICK=1`) so it finishes in a few minutes. Running a file
directly uses the full dataset and the accuracy targets from class.

## Repository layout

```
neural-networks-to-cnn/
├── check.py                    progress board for every step
├── requirements.txt
├── utils/                      done for you: datasets, gradient checker, plots
├── notes/                      one page of questions per part: answer in your own words
├── part1_foundations/          01–05
├── part2_mlp_from_scratch/     06–10 + nn/ (your own NumPy framework) + check_nn.py
├── part3_keras/                11–16
├── part4_cnn/                  17–25, 28, 30 + nn_cnn/ (NumPy CNN layers, optional)
├── part5_transfer_learning/    26, 27, 29
├── solutions/                  reference answers, same layout
└── tools/make_exercises.py     regenerates the exercise files from solutions/
```

## Study plan

| Step | File | You can explain afterwards | Source |
|---|---|---|---|
| **Part 1** | **Foundations** | | |
| 01 | `01_neuron.py` | `z = w·x + b`, loop vs vectorised | S86 §1 |
| 02 | `02_activations.py` | sigmoid's 0.25 max slope; ReLU, Leaky ReLU, ELU, SELU; stable softmax | S85 §4–6 |
| 03 | `03_losses.py` | MSE vs cross-entropy; logits and `from_logits=True` | S86 §2, §6 |
| 04 | `04_gradient_descent.py` | learning rate too low, just right, too high | S87-DNN §7 |
| 05 | `05_logistic_regression.py` | the chain rule giving `dL/dw = Xᵀ(p − y)/N`; why XOR fails | S86 §1 |
| **Part 2** | **MLP from scratch** | | |
| — | `nn/*.py` + `check_nn.py` | Dense with Glorot/He/LeCun init, BatchNorm, Dropout, gradient clipping, 6 optimizers | S85 §6, S87-DNN §5, §8 |
| 06 | `06_xor.py` | why a hidden layer creates separable features | S86 §1 |
| 07 | `07_deep_vs_wide.py` | deep beats wide per parameter | S85 §3 |
| 08 | `08_vanishing_gradients.py` | gradient size per layer; how ReLU, He init and batch norm fix it | S85 §5–6 |
| 09 | `09_optimizers_race.py` | SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Nadam, AdamW | S87-DNN §5 |
| 10 | `10_fashion_mnist_mlp.py` | your framework at 87–89% on real images | S87-DNN §3 |
| **Part 3** | **Keras** | | |
| 11 | `11_keras_basics.py` | Sequential vs Functional API; output layer rules | S85 §2, S86 §2 |
| 12 | `12_gradient_tape.py` | autograd; the training loop `fit()` hides | S85 §2 |
| 13 | `13_custom_layer.py` | `__init__` / `build` / `call` / `get_config`; inventing a layer | S85 §1–2 |
| 14 | `14_custom_optimizer.py` | Adam as a Keras optimizer subclass | S85 §2, S87-DNN §5 |
| 15 | `15_training_tricks.py` | sigmoid vs ReLU vs SELU vs batch norm in a 12-layer net | S85 §5–6 |
| 16 | `16_regularization.py` | dropout, L1 (sparsity), L2, max-norm, early stopping, LR on plateau; imbalanced classes: stratified split + `class_weight` | S87-DNN §6–8, S86 §3 |
| **Part 4** | **CNN** | | |
| 17 | `17_images_as_arrays.py` | (H, W, 3), channels, grayscale, tinting | S87-CNN §1–2 |
| 18 | `18_convolution_by_hand.py` | convolution, stride, padding, colour kernels, output size | S86 §5, S87-CNN §3 |
| 19 | `19_filters.py` | blur, sharpen and edge kernels vs `tf.nn.depthwise_conv2d` | S87-CNN §4 |
| 20 | `20_learn_a_filter.py` | gradient descent rediscovers the edge kernel | S87-CNN §5, S87-DNN §1 |
| 21 | `21_pooling_and_params.py` | pooling; reading `model.summary()` by hand (28, 864, 6,405); memory and compute (15,200 params, 225M multiplications, 11.4 MB) | S86 §6, S87-DNN §3, M8 |
| 22 | `22_fashion_mnist_cnn.py` | the class CNN (~92%); overfitting epoch; coat vs shirt | S87-DNN §3 |
| 23 | `23_cnn_improved.py` | augmentation + batch norm + dropout + LR schedule | S87-DNN §3, §8 |
| 24 | `24_visualize.py` | learned filters, feature maps, mistakes | S87-DNN §1, §3 |
| 25 | `25_cnn_numpy.py` *(optional)* | a CNN where you wrote every gradient | — |
| 28 | `28_architectures.py` | LeNet-5 → AlexNet → GoogLeNet → ResNet; residual block with 1x1 shortcut; Inception module; why stacked 3x3 beats 5x5 | M11–13 |
| 30 | `30_other_convs.py` *(optional)* | Conv1D on a time series; Conv2DTranspose 7x7 → 28x28 autoencoder; how SSD/YOLO predict boxes | S86 §5, M14 |
| **Part 5** | **Transfer learning** | | |
| 26 | `26_mobilenet_flowers.py` | keep the head, cut the tail; freezing; logits; fine-tuning the last 20 layers | S85 §7, S86 §4, §6 |
| 27 | `27_quantization.py` | int8 / int4 / binary weights; retraining after quantizing | S87-DNN §6 |
| 29 | `29_pretraining.py` *(optional)* | self-supervised pre-training (predict rotations), then fine-tuning with 500 labels | S87-DNN §4 |

Do step 28 after 24, and 29 after 26. A comfortable pace is one part per week. Part 2 takes the longest, and it's where the
understanding comes from.

## Class homework mapped to steps

| Class homework | Step |
|---|---|
| Write `convolve` without looking; extend to colour and stride 2 (S87-CNN) | 18 |
| Try blur, sharpen and edge kernels on your own photo (S87-CNN) | 17, 19 |
| Build and train the Fashion-MNIST CNN; find where validation loss rises (S87-DNN) | 22 |
| Add batch normalization, dropout and augmentation (S87-DNN) | 23 |
| Build a transfer-learning model on a pre-trained network (S85, S86) | 26 |
| Re-run the flower notebook and explain each line of `model.summary()` (S86) | 21, 26 |
| Optional: a custom layer; a custom Adam optimizer; read up on quantization | 13, 14, 27 |
| Fine-tune the upper layers of a pre-trained model (S86) | 26 |

## Rules for yourself

1. Write the NumPy version before using the Keras one.
2. Every `backward()` must pass `check_nn.py` before you train with it.
3. Write the expected shape in a comment next to each array line.
4. After each part, answer the questions in `notes/` in your own words.
5. Open `solutions/` only after a real attempt.
