"""면접 질문 JSON을 interview_questions 테이블에 등록한다. 다시 실행하면 같은 id의 질문을 바꾼다.

확인만:  python -m interview.import_questions "파일.json" --check
등록:    python -m interview.import_questions "파일.json"
"""

import argparse
import json
from pathlib import Path

from interview import Repository

FIELDS = ("id", "technology", "question", "answer")
BATCH_SIZE = 100


# 파일의 keywords는 답에 들어가야 할 내용이므로 채점 기준(key_points)으로 저장한다.
def to_row(item: dict) -> dict:
    values = {name: str(item.get(name) or "").strip() for name in FIELDS}
    points = [str(point).strip() for point in item.get("keywords") or []]
    points = list(dict.fromkeys(point for point in points if point))
    missing = [name for name, value in values.items() if not value] + ([] if points else ["keywords"])
    if missing:
        raise ValueError(f"{values['id'] or '(id 없음)'}: 비어 있는 값 {', '.join(missing)}")

    technology = values["technology"]
    return {
        "code": values["id"],
        "category": technology,
        "question": values["question"].removeprefix(f"[{technology}]").strip(),
        "answer": values["answer"],
        "keywords": [technology],
        "key_points": points,
    }


def load_rows(path: Path) -> list[dict]:
    rows = [to_row(item) for item in json.loads(path.read_text(encoding="utf-8-sig"))]
    if len({row["code"] for row in rows}) != len(rows):
        raise ValueError("id가 겹치는 질문이 있어요.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="면접 질문 등록")
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true", help="파일만 확인하고 저장하지 않는다")
    args = parser.parse_args()

    rows = load_rows(args.path)
    print(f"질문 {len(rows)}개, 기술 {len({row['category'] for row in rows})}개를 읽었어요.")
    if args.check:
        return

    # 모델을 불러오는 데 시간이 걸려서 등록할 때만 가져온다.
    from embedding.service.utils import model

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        vectors = model.encode_document([f"{row['category']}: {row['question']}" for row in batch])
        Repository.save_questions([{**row, "embedding": vector} for row, vector in zip(batch, vectors)])
        print(f"{min(start + BATCH_SIZE, len(rows))}/{len(rows)}")
    print("등록을 마쳤어요.")


if __name__ == "__main__":
    main()
