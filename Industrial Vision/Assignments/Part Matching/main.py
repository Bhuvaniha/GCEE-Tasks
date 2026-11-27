import os

import cv2
import numpy as np

import generate_samples
from modules.siamese import SharedEncoder
from modules.training import evaluate, make_batches, pair_distances, train_step
from modules.visualization import distance_histogram, line_chart, pair_sheet

INPUT_DIR = "input"
OUTPUT_DIR = "output"
EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.005
MOMENTUM = 0.9
MARGIN = 2.5


def load_data():
    names = ["train_pairs.npy", "train_pair_labels.npy",
             "test_pairs.npy", "test_pair_labels.npy"]
    need_data = False
    for name in names:
        if not os.path.isfile(os.path.join(INPUT_DIR, name)):
            need_data = True
    if need_data:
        generate_samples.main()

    train_pairs = np.load(os.path.join(INPUT_DIR, "train_pairs.npy"))
    train_targets = np.load(os.path.join(INPUT_DIR, "train_pair_labels.npy"))
    test_pairs = np.load(os.path.join(INPUT_DIR, "test_pairs.npy"))
    test_targets = np.load(os.path.join(INPUT_DIR, "test_pair_labels.npy"))
    return train_pairs, train_targets, test_pairs, test_targets


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_pairs, train_targets, test_pairs, test_targets = load_data()

    encoder = SharedEncoder()
    velocity = []
    for parameter in encoder.parameters():
        velocity.append(np.zeros_like(parameter))

    rng = np.random.default_rng(17)
    losses = []
    accuracies = []

    for epoch in range(EPOCHS):
        total_loss = 0.0
        count = 0
        batch_list = make_batches(train_pairs, train_targets, BATCH_SIZE, rng)

        for pair_batch, targets in batch_list:
            loss = train_step(encoder, velocity, pair_batch, targets,
                              MARGIN, LEARNING_RATE)
            total_loss += loss * len(targets)
            count += len(targets)

        distances = pair_distances(encoder, test_pairs)
        scores = evaluate(distances, test_targets)
        average_loss = total_loss / count
        losses.append(average_loss)
        accuracies.append(scores["accuracy"])
        print("Epoch {:02d}: loss={:.4f} test_acc={:.3f} auc={:.3f} threshold={:.2f}".format(
            epoch + 1, average_loss, scores["accuracy"], scores["auc"], scores["threshold"]
        ))

    distances = pair_distances(encoder, test_pairs)
    scores = evaluate(distances, test_targets)

    cv2.imwrite(os.path.join(OUTPUT_DIR, "training_curve.png"),
                line_chart(losses, "contrastive loss"))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "distance_distribution.png"),
                distance_histogram(distances[test_targets == 1],
                                   distances[test_targets == 0]))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "match_examples.png"),
                pair_sheet(test_pairs, test_targets, distances, scores["threshold"]))

    report = open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w")
    for key in scores:
        report.write("{}: {:.4f}\n".format(key, scores[key]))
    report.write("epochs: {}\n".format(EPOCHS))
    report.write("margin: {:.2f}\n".format(MARGIN))
    report.close()

    print("\nFinal accuracy: {:.3f}, AUC: {:.3f}".format(
        scores["accuracy"], scores["auc"]
    ))

if __name__ == "__main__":
    main()
