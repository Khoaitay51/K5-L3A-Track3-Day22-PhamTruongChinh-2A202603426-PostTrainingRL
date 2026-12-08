"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (type(label) is not bool or type(truncated) is not bool
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Invalid field types in row.")
        if label is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(
        1 for row in negatives
        if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": weak_fp / n, "strict": strict_fp / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts.")

    dapo_rows: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        if (not isinstance(checkpoint, str) or not checkpoint
                or not isinstance(family, str) or not family
                or not isinstance(task_id, str) or not task_id
                or not isinstance(text, str) or not isinstance(answer, str)
                or type(sample_idx) is not int
                or type(greedy) is not bool or type(truncated) is not bool):
            raise ValueError("Missing or invalid field types in row.")
        if checkpoint == "dapo" and greedy is False:
            dapo_rows.append(row)

    if not dapo_rows:
        return {}

    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_id_deltas: dict[str, list[float]] = defaultdict(list)

    for row in dapo_rows:
        task_id = row["id"]
        family = row["family"]
        sample_idx = row["sample_idx"]
        if task_id in id_to_family and id_to_family[task_id] != family:
            raise ValueError(f"Task {task_id!r} belongs to multiple families.")
        id_to_family[task_id] = family
        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx): {pair!r}")
        seen_pairs.add(pair)

        delta = (
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"])
        )
        by_id_deltas[task_id].append(delta)

    by_family_id_means: dict[str, list[float]] = defaultdict(list)
    for task_id, deltas in by_id_deltas.items():
        fam = id_to_family[task_id]
        by_family_id_means[fam].append(sum(deltas) / len(deltas))

    return {
        fam: sum(id_means) / len(id_means)
        for fam, id_means in sorted(by_family_id_means.items())
    }
