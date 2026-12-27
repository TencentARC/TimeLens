# Copyright (c) 2025 Jun Zhang. Licensed under the BSD-3-Clause License.
# Modified from https://github.com/RenShuhuai-Andy/TimeChat/blob/master/utils/format_tvg.py
import argparse
import ast
import json
import math
from pathlib import Path

from timelens.utils import extract_time, iou, read_json


# read JSONL file
def read_jsonl_return_dict(file_path):
    """Read JSONL file and merge into a single dictionary"""
    data = {}
    with open(file_path, "r") as reader:
        for line in reader:
            item = json.loads(line)
            if isinstance(item, dict):
                data.update(item)
            else:
                raise ValueError("Each line in the JSONL file should be a dictionary.")
    return data


def is_unparsed(span, duration):
    """True for an empty or reversed span, or one starting at/after the video end.

    The last case is the no-answer fallback [duration + 10, duration + 20] written by
    evaluation/eval_dataloader.py.
    """
    return span[0] >= span[1] or span[0] >= duration


def centred_iou(pred, gt, duration):
    """IoU of a ground-truth-length window at the predicted centre, clipped to the video."""
    centre, length = (pred[0] + pred[1]) / 2, gt[1] - gt[0]
    if length <= 0:
        return 0.0
    return iou(gt, (max(0.0, centre - length / 2), min(duration, centre + length / 2)))


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def extra_metrics(rows, miou):
    """Diagnostic columns from (gt_span, predicted_span, duration) rows and mIoU (in %).

    Unparsed predictions count as failures and score 0 cIoU; the two length columns
    average over parsed predictions. The floor is the mIoU of predicting the whole
    video, [0, duration], for every query. A floor of 100 leaves no room
    for improvement, so the normalised score is undefined.
    """
    parsed = [(gt, p, d) for gt, p, d in rows if not is_unparsed(p, d)]
    floor = 100 * _mean([iou(gt, (0.0, d)) for gt, _, d in rows])
    log_errors = [
        abs(math.log((p[1] - p[0]) / (gt[1] - gt[0])))
        for gt, p, _ in parsed
        if gt[1] > gt[0]
    ]
    shares = [(p[1] - p[0]) / d for _, p, d in parsed]
    return {
        "Parse failure (%)": (len(rows) - len(parsed)) * 100 / len(rows),
        "cIOU": sum(centred_iou(p, gt, d) for gt, p, d in parsed) * 100 / len(rows),
        "Length error (mean |log(pred/gt length)|)": _mean(log_errors),
        "Pred share of video (%)": _mean(shares) * 100,
        "Whole-video floor mIOU": floor,
        "Floor-normalised mIOU": (miou - floor) / (100 - floor) if floor < 100 else math.nan,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", default="your_result.json")
    parser.add_argument(
        "--extra_metrics",
        action="store_true",
        help="Also print parse failures, cIoU, length error and the whole-video floor "
        "(needs a 'duration' field in each prediction, as written by eval_dataloader.py).",
    )
    args = parser.parse_args()

    if args.f.endswith(".json"):
        datas = read_json(args.f)
    elif args.f.endswith(".jsonl"):
        datas = read_jsonl_return_dict(args.f)
    else:
        raise ValueError(
            "Unsupported file format. Please provide a .json or .jsonl file."
        )

    num_annos = len(datas)
    ious = []
    rows = []  # (gt_span, predicted span, duration) for --extra_metrics

    # Example of annotation format:
    # anno = {
    #     f'{video_name}>>>{query}>>>{ground_truth_span}': {
    #         "timestamps": [(0, 10)],  # predicted time spans
    #         "answers": "The event happens from 0 - 10 seconds." # raw text answer from the model
    #     }
    # }
    for key, pred in datas.items():
        # The query is free text and can itself contain the separator.
        _, query_and_span = key.split(">>>", 1)
        _, gt_span = query_and_span.rsplit(">>>", 1)
        gt_span = ast.literal_eval(gt_span)

        if type(pred) is dict:
            if "timestamps" in pred:
                timestamps = pred["timestamps"]
            elif "answers" in pred:  # parse the raw answer
                timestamps = extract_time(pred["answers"])
            else:
                raise ValueError(f"Unexpected key in prediction: {pred}")
        else:
            raise ValueError(
                f"Unexpected type for prediction: {type(pred)}. Expected dict or str."
            )

        if len(timestamps) > 1:
            print(
                f"Warning: Multiple timestamp pairs found for prediction '{pred}', using the first pair: {timestamps[0]}"
            )
        elif len(timestamps) == 0:
            print(
                f"Timestamp extraction failed: pred={pred},timestamps={timestamps}, IoU will be 0"
            )
            timestamps = [(-100, -100)]

        timestamps = timestamps[0]  # only use the first pair of timestamps
        if timestamps[0] >= timestamps[1]:
            print(
                f"Warning: Invalid timestamp found in prediction '{pred}', start timestamp >= end timestamp, IoU will be 0"
            )

        ious.append(iou(gt_span, timestamps))
        rows.append((gt_span, timestamps, pred.get("duration")))

    recall = {0.3: 0, 0.5: 0, 0.7: 0}
    for iou_threshold in [0.3, 0.5, 0.7]:
        for cur_iou in ious:
            if cur_iou >= iou_threshold:
                recall[iou_threshold] += 1

    RESULT_STR = "IOU 0.3: {0}\nIOU 0.5: {1}\nIOU 0.7: {2}\nmIOU: {3}".format(
        recall[0.3] * 100 / num_annos,
        recall[0.5] * 100 / num_annos,
        recall[0.7] * 100 / num_annos,
        sum(ious) * 100 / num_annos,  # mean IoU (mIoU)
    )
    if args.extra_metrics:
        if any(d is None for _, _, d in rows):
            RESULT_STR += (
                "\nExtra metrics skipped: each prediction needs a 'duration' field"
                " (video length in seconds)."
            )
        else:
            extra = extra_metrics(rows, sum(ious) * 100 / num_annos)
            RESULT_STR += "".join(f"\n{name}: {value}" for name, value in extra.items())
    print(RESULT_STR)

    # Save the result to a .log file
    log_file_path = Path(args.f).with_suffix(".log")
    with open(log_file_path, "w") as log_file:
        log_file.write(f"Processed file: {args.f}\n")
        log_file.write(RESULT_STR)
