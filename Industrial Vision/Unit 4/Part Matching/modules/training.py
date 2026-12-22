import numpy as np

from modules.siamese import contrastive_loss


def update_parameters(parameters, gradients, velocity, learning_rate, momentum=0.9):
    for index in range(len(parameters)):
        velocity[index] = momentum * velocity[index] + gradients[index]
        parameters[index] -= learning_rate * velocity[index]


def make_batches(pairs, targets, batch_size, rng):
    order = rng.permutation(len(targets))
    result = []
    for start in range(0, len(order), batch_size):
        chosen = []
        for position in range(start, min(start + batch_size, len(order))):
            chosen.append(order[position])
        result.append((pairs[chosen], targets[chosen]))
    return result


def train_step(encoder, velocity, pairs, targets, margin, learning_rate):
    images = np.concatenate((pairs[:, 0], pairs[:, 1]), axis=0)
    embeddings = encoder.forward(images)
    half = len(targets)
    loss, dfirst, dsecond = contrastive_loss(
        embeddings[:half], embeddings[half:], targets, margin
    )
    dout = np.concatenate((dfirst, dsecond), axis=0)
    gradients = encoder.backward(dout)
    update_parameters(encoder.parameters(), gradients, velocity, learning_rate)
    return loss


def pair_distances(encoder, pairs, batch_size=128):
    distances = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        images = np.concatenate((batch[:, 0], batch[:, 1]), axis=0)
        embeddings = encoder.forward(images)
        half = len(batch)
        for index in range(half):
            difference = embeddings[index] - embeddings[half + index]
            distances.append(np.sqrt(np.sum(difference * difference) + 0.00000001))
    return np.array(distances, dtype=np.float32)


def evaluate(distances, targets):
    values = []
    values.append(0.0)
    for value in distances:
        values.append(float(value))
    values.append(float(np.max(distances)) + 1.0)
    thresholds = sorted(set(values))

    best_accuracy = -1.0
    best_threshold = 0.0
    for threshold in thresholds:
        correct = 0
        for index in range(len(targets)):
            predicted = distances[index] <= threshold
            if predicted == (targets[index] == 1):
                correct += 1
        accuracy = correct / len(targets)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    predictions = []
    for index in range(len(targets)):
        predictions.append(distances[index] <= best_threshold)

    true_positive = 0
    false_positive = 0
    false_negative = 0
    for index in range(len(targets)):
        if predictions[index] and targets[index] == 1:
            true_positive += 1
        if predictions[index] and targets[index] == 0:
            false_positive += 1
        if not predictions[index] and targets[index] == 1:
            false_negative += 1

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.000001)

    order = np.argsort(distances)
    ranks = np.zeros(len(distances), dtype=np.float32)
    position = 0
    while position < len(distances):
        end = position + 1
        while end < len(distances) and distances[order[end]] == distances[order[position]]:
            end += 1
        average_rank = (position + end - 1) / 2.0 + 1.0
        for place in range(position, end):
            ranks[order[place]] = average_rank
        position = end

    positive_count = 0
    negative_count = 0
    positive_rank_sum = 0.0
    for index in range(len(targets)):
        if targets[index] == 1:
            positive_count += 1
            positive_rank_sum += ranks[index]
        else:
            negative_count += 1

    auc = positive_count * negative_count + positive_count * (positive_count + 1) / 2.0
    auc -= positive_rank_sum
    auc /= max(positive_count * negative_count, 1)

    result = {}
    result["threshold"] = best_threshold
    result["accuracy"] = best_accuracy
    result["precision"] = precision
    result["recall"] = recall
    result["f1"] = f1
    result["auc"] = auc
    return result
