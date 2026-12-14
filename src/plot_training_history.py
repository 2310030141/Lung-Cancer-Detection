
import os
import matplotlib.pyplot as plt

# Metrics recorded during the original 15-epoch training run
epochs = list(range(1, 16))

training_accuracy = [
    0.7241, 0.7995, 0.8467, 0.8646, 0.8697,
    0.9029, 0.8966, 0.9029, 0.9080, 0.9068,
    0.9234, 0.9080, 0.9144, 0.9144, 0.9170
]

validation_accuracy = [
    0.7134, 0.7134, 0.8535, 0.8790, 0.8726,
    0.8408, 0.9172, 0.9108, 0.9108, 0.9108,
    0.9108, 0.9108, 0.9108, 0.9108, 0.9172
]

training_loss = [
    0.7021, 0.5438, 0.4376, 0.3911, 0.3718,
    0.3309, 0.3239, 0.3087, 0.2930, 0.3019,
    0.2748, 0.2887, 0.2688, 0.2716, 0.2770
]

validation_loss = [
    0.5104, 0.4782, 0.3401, 0.2852, 0.3082,
    0.3251, 0.2434, 0.2385, 0.2440, 0.2311,
    0.2303, 0.2351, 0.2293, 0.2358, 0.2256
]

os.makedirs("outputs", exist_ok=True)

# Accuracy graph
plt.figure(figsize=(9, 5))
plt.plot(epochs, training_accuracy, marker="o",
         label="Training Accuracy")
plt.plot(epochs, validation_accuracy, marker="o",
         label="Validation Accuracy")

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(epochs)
plt.ylim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("outputs/training_accuracy.png", dpi=300)
plt.close()

# Loss graph
plt.figure(figsize=(9, 5))
plt.plot(epochs, training_loss, marker="o",
         label="Training Loss")
plt.plot(epochs, validation_loss, marker="o",
         label="Validation Loss")

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epochs)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("outputs/training_loss.png", dpi=300)
plt.close()

print("Training graphs generated successfully!")
print("Saved: outputs/training_accuracy.png")
print("Saved: outputs/training_loss.png")
