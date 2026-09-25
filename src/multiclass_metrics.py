import math


def categorical_cross_entropy(y_true, y_pred_probs, eps=1e-15):
    """Calculates Categorical Cross-Entropy Loss.

    Parameters:
    - y_true: List of ground truth labels (integers or one-hot vectors)
    - y_pred_probs: List of predicted probability distributions [N, num_classes]
    - eps: Small epsilon float to prevent log(0) numerical instability

    Returns:
    - Scalar float cross-entropy loss.
    """
    n_samples = len(y_true)
    if n_samples == 0:
        return 0.0

    total_loss = 0.0

    for i in range(n_samples):
        target = y_true[i]
        probs = y_pred_probs[i]

        # Convert scalar class target index to one-hot vector if needed
        if isinstance(target, int):
            num_classes = len(probs)
            one_hot = [0.0] * num_classes
            one_hot[target] = 1.0
        else:
            one_hot = target

        # Clip predicted probabilities to prevent log(0)
        clipped_probs = [
            max(min(p, 1), eps) for p in probs
        ]

        # Calculate cross-entropy for sample i: -sum(y * log(p))
        sample_loss = -sum(
            one_hot[i]  * math.log(clipped_probs[i])
            for i in range(len(one_hot))
        )
        total_loss += sample_loss

    return total_loss / n_samples


def top_k_accuracy(y_true, y_pred_probs, k=1):
    """Calculates Top-k Accuracy.

    Parameters:
    - y_true: List of ground truth label indices (integers)
    - y_pred_probs: List of predicted probability distributions [N, num_classes]
    - k: Integer threshold (number of top probabilities to check)

    Returns:
    - Float ratio of correctly classified samples in top-k predictions.
    """
    n_samples = len(y_true)
    if n_samples == 0:
        return 0.0
    correct_count = 0

    for i in range(n_samples):
        target = y_true[i]
        probs = y_pred_probs[i]

        # Get indices of top k highest probabilities
        # Enumerating (index, prob) and sorting by prob descending
        sorted_indices = [
            idx for idx, _ in sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:k]
        ]
        top_k_indices = set(sorted_indices[:k])

        if target in top_k_indices:
            correct_count += 1

    return correct_count / n_samples