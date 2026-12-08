"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import math

from .prompting import prompt_hash


def _is_exact_int(value) -> bool:
    return type(value) is int


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and type(value) is not bool and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_primary = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            if not expect_primary:
                raise ValueError("Unexpected '(' in expression.")
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            if expect_primary:
                raise ValueError("Unexpected ')' in expression.")
            tokens.append(("RPAREN", ")"))
            i += 1
            expect_primary = False
            continue
        if ch in "+*":
            if expect_primary:
                raise ValueError(f"Unexpected binary operator {ch!r}.")
            tokens.append(("OP", ch))
            i += 1
            expect_primary = True
            continue
        if ch == "-":
            if expect_primary:
                j = i + 1
                if j >= n or not ("0" <= expr[j] <= "9"):
                    raise ValueError("Unary '-' must immediately precede an ASCII digit.")
                while j < n and ("0" <= expr[j] <= "9"):
                    j += 1
                tokens.append(("INT", expr[i:j]))
                i = j
                expect_primary = False
                continue
            tokens.append(("OP", "-"))
            i += 1
            expect_primary = True
            continue
        if "0" <= ch <= "9":
            if not expect_primary:
                raise ValueError("Unexpected integer literal.")
            j = i + 1
            while j < n and ("0" <= expr[j] <= "9"):
                j += 1
            tokens.append(("INT", expr[i:j]))
            i = j
            expect_primary = False
            continue
        raise ValueError(f"Invalid character in expression: {ch!r}")
    if not tokens or expect_primary:
        raise ValueError("Empty or incomplete expression.")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str.")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_add_sub():
        left = parse_mul()
        while pos < len(tokens) and tokens[pos] in (("OP", "+"), ("OP", "-")):
            op = tokens[pos][1]
            advance()
            right = parse_mul()
            left = (op, left, right)
        return left

    def parse_mul():
        left = parse_atom()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            advance()
            right = parse_atom()
            left = ("*", left, right)
        return left

    def parse_atom():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression.")
        kind, val = tokens[pos]
        if kind == "INT":
            pos += 1
            return str(int(val))
        if kind == "LPAREN":
            pos += 1
            node = parse_add_sub()
            if pos >= len(tokens) or tokens[pos] != ("RPAREN", ")"):
                raise ValueError("Unmatched '(' in expression.")
            pos += 1
            return node
        raise ValueError(f"Unexpected token {val!r}.")

    def advance():
        nonlocal pos
        pos += 1

    def canonical(node) -> str:
        if isinstance(node, str):
            return node
        op, left, right = node
        l_str = canonical(left)
        r_str = canonical(right)
        if op in ("+", "*") and r_str < l_str:
            l_str, r_str = r_str, l_str
        return f"({l_str}{op}{r_str})"

    tree = parse_add_sub()
    if pos != len(tokens):
        raise ValueError("Trailing tokens in expression.")
    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list of dicts.")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families must be an iterable of family names.")
    heldout_set = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam:
            raise ValueError("Each heldout family must be a non-empty str.")
        heldout_set.add(fam)

    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Row id must be a non-empty str.")
        if not isinstance(family, str) or not family:
            raise ValueError("Row family must be a non-empty str.")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str.")
        if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError("Row prompt must be a list of message dicts.")
        if split not in priority:
            raise ValueError(f"Invalid split: {split!r}")

        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split == "heldout":
            raise ValueError("Non-heldout family cannot have split 'heldout'.")

        fp = expr_fingerprint(expr)
        try:
            p_hash = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Row is not valid JSON: {error}") from error
        prepared.append((
            (task_id, priority[target_split], canonical_row),
            task_id,
            p_hash,
            fp,
            target_split,
            row,
        ))

    prepared.sort(key=lambda item: item[0])
    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, task_id, p_hash, fp, target_split, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_real(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1].")
    if not _is_exact_int(G) or G < 1:
        raise ValueError("G must be an int >= 1.")
    p_f = float(p)
    if p_f == 0.0 or p_f == 1.0 or G == 1:
        return 1.0
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates must be a list of dicts.")
    by_id: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Passrate id must be a non-empty str.")
        if task_id in by_id:
            raise ValueError(f"Duplicate passrate id: {task_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError("Passrate family must be a non-empty str.")
        if not _is_exact_int(c) or not (0 <= c <= 8):
            raise ValueError("Passrate c must be an int in [0, 8].")
        if "n" in row:
            total_n = row["n"]
            if not _is_exact_int(total_n) or total_n != 8:
                raise ValueError("Passrate n, if present, must be 8.")
        by_id[task_id] = (family, c)
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_exact_int(n) or n < 0:
        raise ValueError("n must be a non-negative int.")
    if not _is_exact_int(lo) or not _is_exact_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family must be a bool.")

    by_id = _validate_passrates(passrates)
    eligible = [
        (abs(c - 4), task_id, family)
        for task_id, (family, c) in by_id.items()
        if lo <= c <= hi
    ]
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: {len(eligible)} < {n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (item[0], item[1]))
    if not per_family:
        return [task_id for _, task_id, _ in eligible[:n]]

    buckets: dict[str, deque[str]] = defaultdict(deque)
    for _, task_id, family in eligible:
        buckets[family].append(task_id)

    family_order = sorted(buckets)
    selected: list[str] = []
    while len(selected) < n:
        for family in family_order:
            queue = buckets[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_exact_int(G) or G < 1:
        raise ValueError("G must be an int >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids must be a list of strs.")
    seen: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Each id must be a non-empty str.")
        if task_id in seen:
            raise ValueError(f"Duplicate id requested: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"Missing id in passrates: {task_id!r}")
        seen.add(task_id)
        _, c = by_id[task_id]
        probs.append(zero_std_prob(c / 8.0, G))
    if not probs:
        return 0.0
    return sum(probs) / len(probs)
