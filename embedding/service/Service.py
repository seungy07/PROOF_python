import os
import time

from dotenv import load_dotenv

from core import gemini
from embedding.service.Exceptions import (
    PostingTextMissing,
    RequirementsMissing,
    VersionConflict,
)
# Requirement는 테스트가 Service.Requirement로 참조하므로 함께 가져온다.
from PROOF_python.embedding.service.utils import (
    extract_cover_letter_text,
    extract_requirements,
    get_embedding,
    get_posting_vector,
    load_pdf_paragraphs,
    load_text,
    model,
    Requirement,
    split_chunks,
)
from embedding.service.Repository import (
    load_posting_snapshot,
    save_chunks,
    save_posting,
    search_chunk_rows,
)

load_dotenv()


#=================================
# 자료 본문은 검색에 쓰고, 이력서의 자기소개는 첨삭 입력으로 쓴다.
def ingest_doc(path: str, version_id: int) -> dict:
    text = load_text(path)
    chunks = split_chunks(text)
    if not chunks:
        return {"저장건수": 0}

    vectors = get_embedding(chunks)
    extension = os.path.splitext(path)[1].lower()
    source_path = "README.md" if extension == ".md" else None
    cover_letter_text = (
        extract_cover_letter_text(load_pdf_paragraphs(path)) if extension == ".pdf" else None
    )

    save_chunks(version_id, chunks, vectors, source_path, cover_letter_text)

    return {"저장건수": len(chunks)}


#=================================
# 사용자가 확인해 저장한 DB 본문을 분석하고, 본문이 비어 있을 때만 첨부 파일에서 읽는다.
def ingest_posting(
    path: str | None,
    posting_id: int,
    posting_version: int | None = None,
) -> dict:
    current_version, description = load_posting_snapshot(posting_id)

    if posting_version is not None and posting_version != current_version:
        raise VersionConflict(
            f"공고 {posting_id}의 요청 버전은 v{posting_version}, "
            f"현재 버전은 v{current_version}이에요."
        )

    # 이미지 읽기와 요건 추출을 합쳐 Spring의 응답 대기 시간 안에 끝낸다.
    deadline = time.monotonic() + gemini.TOTAL_TIMEOUT
    if description and description.strip():
        text = description
    else:
        text = load_text(path, timeout=gemini.TOTAL_TIMEOUT / 2) if path else None
    if not text or not text.strip():
        raise PostingTextMissing(
            f"공고 {posting_id}에서 분석할 본문을 찾을 수 없어요."
        )

    requirements = extract_requirements(text, timeout=deadline - time.monotonic())
    if not requirements:
        # 요건 없는 공고가 정상 처리된 것처럼 저장되지 않게 실패로 알린다.
        raise RequirementsMissing(f"공고 {posting_id}에서 요건을 찾지 못했어요.")

    contents = [requirement.content for requirement in requirements]
    requirement_vectors = model.encode_query(contents, normalize_embeddings=True)

    # 대표 벡터는 필수·우대 요건과 담당 업무로 만든다.
    job_indexes = [
        index
        for index, requirement in enumerate(requirements)
        if requirement.kind != "TALENT"
    ]
    posting_vector = get_posting_vector(
        [contents[index] for index in job_indexes],
        [requirement_vectors[index] for index in job_indexes],
    )

    save_posting(
        posting_id,
        current_version,
        text,
        posting_vector,
        requirements,
        requirement_vectors,
    )

    return {"공고버전": current_version, "요건수": len(requirements)}


# 사용자가 선택한 자료 버전에서 코사인 유사도가 높은 청크를 찾는다.
# def search_chunks(query: str, version_ids: list[int], limit: int = 3) -> list[dict]:
#     vector = model.encode_query(query, normalize_embeddings=True)
#     rows = search_chunk_rows(vector, version_ids, limit)

#     return [
#         {
#             "버전ID": row[0],
#             "청크번호": row[1],
#             "원문": row[2],
#             "유사도": float(row[3]),
#         }
#         for row in rows
#     ]
