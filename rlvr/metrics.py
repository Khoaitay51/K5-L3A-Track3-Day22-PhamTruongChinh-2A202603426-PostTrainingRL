"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and type(value) is not bool and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, and k must be ints.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be a positive int.")
    if type(seed) is not int:
        raise ValueError("seed must be an int.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, and families must be non-empty dicts with identical keys.")

    by_family: dict[str, list[str]] = defaultdict(list)
    all_deltas: list[float] = []
    for task_id in a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Task IDs must be non-empty strs.")
        val_a = a[task_id]
        val_b = b[task_id]
        fam = families[task_id]
        if not _is_finite_real(val_a) or not _is_finite_real(val_b):
            raise ValueError("Values in a and b must be finite numbers.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strs.")
        by_family[fam].append(task_id)
        all_deltas.append(float(val_a) - float(val_b))

    family_deltas: list[list[float]] = [
        [float(a[tid]) - float(b[tid]) for tid in sorted(by_family[fam])]
        for fam in sorted(by_family)
    ]

    total_ids = len(a)
    point = sum(all_deltas) / total_ids
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point, boot_means[lo_idx], boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts.")
    if isinstance(k_list, (str, bytes, dict)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list must be a sequence of unique positive ints.")
    k_vals = list(k_list)
    if any(type(k) is not int or k < 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must contain unique positive ints.")

    if not rows:
        return {}

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("checkpoint must be a non-empty str.")
        if not isinstance(family, str) or not family:
            raise ValueError("family must be a non-empty str.")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id must be a non-empty str.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, and truncated must be bools.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length must be a non-negative int.")
        grouped[(checkpoint, task_id)].append(row)

    by_checkpoint: dict[str, list[tuple[str, list[dict], dict, list[dict]]]] = defaultdict(list)
    for (checkpoint, _), group_rows in grouped.items():
        families_in_group = {r["family"] for r in group_rows}
        if len(families_in_group) != 1:
            raise ValueError("Each (checkpoint, id) pair must belong to a single family.")
        sample_indices = [r["sample_idx"] for r in group_rows]
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("Duplicate sample_idx within (checkpoint, id).")
        sampled = [r for r in group_rows if not r["greedy"]]
        greedy_rows = [r for r in group_rows if r["greedy"]]
        if len(sampled) < 1 or len(greedy_rows) != 1:
            raise ValueError("Each (checkpoint, id) pair requires >= 1 sampled row and exactly 1 greedy row.")
        if any(k > len(sampled) for k in k_vals):
            raise ValueError("k in k_list exceeds number of sampled rows.")
        family = next(iter(families_in_group))
        by_checkpoint[checkpoint].append((family, sampled, greedy_rows[0], group_rows))

    def _aggregate(items: list[tuple[str, list[dict], dict, list[dict]]]) -> dict:
        metrics: dict[str, float] = {}
        num_tasks = len(items)
        for k in k_vals:
            metrics[f"pass_at_{k}"] = (
                sum(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k)
                    for _, sampled, _, _ in items) / num_tasks
            )
        metrics["greedy_accuracy"] = sum(g["correct"] for _, _, g, _ in items) / num_tasks
        all_rows = [r for _, _, _, grp in items for r in grp]
        total_rows = len(all_rows)
        metrics["format_rate"] = sum(1 for r in all_rows if r["formatted"]) / total_rows
        metrics["truncation_rate"] = sum(1 for r in all_rows if r["truncated"]) / total_rows
        metrics["mean_length"] = sum(r["length"] for r in all_rows) / total_rows
        return metrics

    result: dict = {}
    for checkpoint in sorted(by_checkpoint):
        cp_items = by_checkpoint[checkpoint]
        cp_summary = _aggregate(cp_items)
        per_family_items: dict[str, list[tuple[str, list[dict], dict, list[dict]]]] = defaultdict(list)
        for item in cp_items:
            per_family_items[item[0]].append(item)
        cp_summary["by_family"] = {
            fam: _aggregate(per_family_items[fam])
            for fam in sorted(per_family_items)
        }
        result[checkpoint] = cp_summary
    return result
