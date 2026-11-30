"""Classification metrics with an explicit class order for each model."""

def classification_metrics(targets, predictions, labels):
    labels = list(labels)
    if len(targets) != len(predictions) or not targets:
        raise ValueError("Metrics require equally sized nonempty targets and predictions")
    confusion = [[0] * len(labels) for _ in labels]
    for target, prediction in zip(targets, predictions):
        if target not in range(len(labels)) or prediction not in range(len(labels)):
            raise ValueError("Class index outside the fixed label contract")
        confusion[target][prediction] += 1
    per_class = {}
    f1_values = []
    for index, label in enumerate(labels):
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        tp = confusion[index][index]
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"support": support, "predicted": predicted, "precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)
    return {
        "count": len(targets),
        "accuracy": sum(a == b for a, b in zip(targets, predictions)) / len(targets),
        "macroF1": sum(f1_values) / len(labels),
        "macroF1Definition": "unweighted mean over all fixed classes; undefined precision/recall are zero",
        "balancedAccuracyPresentClasses": sum(per_class[label]["recall"] for label in labels if per_class[label]["support"]) / sum(bool(per_class[label]["support"]) for label in labels),
        "perClass": per_class,
        "confusionMatrix": confusion,
        "confusionMatrixOrder": labels,
        "confusionMatrixRows": "actual",
        "confusionMatrixColumns": "predicted",
        "missingClasses": [label for label in labels if not per_class[label]["support"]],
    }
