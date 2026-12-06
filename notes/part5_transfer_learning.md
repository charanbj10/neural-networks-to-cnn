# Part 5 — Transfer learning and smaller models: my notes

1. "Keep the head, cut the tail": what is kept, what is replaced, what is frozen?
2. Why must the reused model take the same kind of input as your problem?
3. Read the MobileNetV2 summary: explain 864, 7x7x1280 and 6,405.
4. Fine-tuning: what changed when you unfroze the last layers?
5. Quantization: paste your size/accuracy table. Why retrain after quantizing?
6. Fine-tuning (step 26): trainable parameters before and after unfreezing; why such a low learning rate?
7. Self-supervised pre-training (step 29): your scratch vs pre-trained accuracy with 500 labels.
   What other "free label" tasks could you invent for images?
