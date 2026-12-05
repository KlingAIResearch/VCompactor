"""POPE with LLaVA's eval_pope.py answer parsing: exact string matching would score an answer such as "Yes." as
wrong."""


def pope_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def pope_doc_to_text(doc, lmms_eval_specific_kwargs):
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    return f"{pre_prompt}{doc['question'].strip()}{post_prompt}"


def parse_pope_answer(text):
    """Only the first sentence counts; "No", "not" or "no" in it means no, anything else yes."""
    text = text.strip()
    if "." in text:
        text = text.split(".")[0]
    words = text.replace(",", "").split(" ")
    return "no" if ("No" in words or "not" in words or "no" in words) else "yes"


def pope_process_results(doc, results):
    pred = parse_pope_answer(results[0])
    gt = doc["answer"].lower().strip()
    assert gt in ("yes", "no")
    entry = {"question_id": doc["question_id"], "score": float(pred == gt), "prediction": pred, "ground_truth": gt}
    return {name: entry for name in ("pope_accuracy", "pope_precision", "pope_recall", "pope_f1_score",
                                     "pope_yes_ratio")}


def _counts(results):
    tp = sum(r["prediction"] == "yes" and r["ground_truth"] == "yes" for r in results)
    fp = sum(r["prediction"] == "yes" and r["ground_truth"] == "no" for r in results)
    fn = sum(r["prediction"] == "no" and r["ground_truth"] == "yes" for r in results)
    return tp, fp, fn


def pope_aggregate_accuracy(results):
    return sum(r["score"] for r in results) / len(results)


def pope_aggregate_precision(results):
    tp, fp, _ = _counts(results)
    return tp / (tp + fp) if tp + fp else 0.0


def pope_aggregate_recall(results):
    tp, _, fn = _counts(results)
    return tp / (tp + fn) if tp + fn else 0.0


def pope_aggregate_f1_score(results):
    precision, recall = pope_aggregate_precision(results), pope_aggregate_recall(results)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def pope_aggregate_yes_ratio(results):
    """Fraction of predictions that are "yes"."""
    return sum(r["prediction"] == "yes" for r in results) / len(results) if results else 0.0
