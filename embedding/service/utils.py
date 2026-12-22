# 임베딩 Service의 대표 함수(ingest_doc, ingest_posting, search_chunks)가 쓰는 보조 함수를 모은다.
# 같이 쓰이는 함수끼리 구역으로 묶고, 구역 안에서는 부르는 함수 바로 아래에 불리는 함수를 둔다.
import logging
import mimetypes
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import pymupdf
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from core import file_crypto, gemini
from embedding.service.onnx_model import OnnxEmbeddingModel

logger = logging.getLogger(__name__)


# ---- 원문 읽기 (ingest_doc · ingest_posting) ----

def load_text(path: str, timeout: float = gemini.TOTAL_TIMEOUT) -> str:
    data = read_file(path)

    if path.lower().endswith(".md"):
        return data.decode("utf-8")

    if path.lower().endswith(".pdf"):
        return load_pdf_text(data, timeout)

    # 공고 이미지의 텍스트는 Gemini로 추출한다.
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    return read_image_text(data, mime_type, timeout)


IMAGE_TEXT_PROMPT = "이미지 속 텍스트를 빠짐없이 그대로 옮겨 적어 줘. 문단은 빈 줄로 구분해 줘."
# PDF에는 글자 없는 장식 그림도 있어서, "텍스트가 없습니다" 같은 안내 문장이 본문에 섞이지 않게 정해진 표시로 답하게 한다.
NO_TEXT = "NO_TEXT"
PDF_IMAGE_PROMPT = f"{IMAGE_TEXT_PROMPT} 텍스트가 없으면 {NO_TEXT} 한 단어만 답해 줘."


def read_image_text(data: bytes, mime_type: str, timeout: float, prompt: str = IMAGE_TEXT_PROMPT) -> str:
    response = gemini.generate(
        [
            types.Part.from_bytes(data=data, mime_type=mime_type),
            prompt,
        ],
        timeout=timeout,
    )
    return response.text or ""


# 글자가 이보다 적고 이미지가 있는 페이지는 스캔본으로 보고 Gemini로 읽는다. 샘플 PDF의 가장 짧은 페이지는 125자다.
SCANNED_PAGE_MAX_CHARS = 50
SCANNED_PAGE_DPI = 150
SCANNED_PAGE_WORKERS = 2  # Gemini 동시 요청 6자리 중 스캔 PDF 하나가 쓰는 자리 수
# 글이 있는 페이지라도 쪽 면적의 이 비율 이상인 그림(구성도 · 그래프 · 스크린샷)은 그 영역만 잘라 Gemini로 읽는다. 아이콘은 걸리지 않는다.
FIGURE_MIN_AREA_RATIO = 0.15
# 문서 하나에서 Gemini로 읽는 이미지(스캔 페이지 + 그림) 수 상한. 2장씩 읽어도 90초 안에 끝나게 한다.
MAX_GEMINI_IMAGES = 12


# 각 페이지의 텍스트 블록 사이에 빈 줄을 넣는다.
# 글자를 직접 읽을 수 있는 부분은 원문 그대로 쓰고, Gemini로는 이미지 속 글자만 읽는다.
# - 글자가 거의 없는 스캔 페이지는 페이지 전체를 읽는다.
# - 글이 있는 페이지의 큰 그림은 그 영역만 읽어 페이지 글 뒤에 붙인다.
# 이미지는 SCANNED_PAGE_WORKERS장씩 동시에 읽고, 모두 timeout 안에 끝나게 하며, MAX_GEMINI_IMAGES장을 넘으면 나머지는 읽지 않는다.
# PDF 문서 객체는 스레드 사이에 나눠 쓰지 않도록 이미지 변환은 이 스레드에서 하고 Gemini 호출만 나눠 보낸다.
def load_pdf_text(data: bytes, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    pages = []
    submitted = 0
    with ThreadPoolExecutor(max_workers=SCANNED_PAGE_WORKERS) as pool:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            for page in document:
                blocks = [block for block in page.get_text("blocks") if block[6] == 0]
                text = "\n\n".join(block[4] for block in blocks)
                if len(text.strip()) < SCANNED_PAGE_MAX_CHARS and page.get_images():
                    clips = [None]
                else:
                    clips = figure_rects(page, blocks)
                images = []
                for clip in clips:
                    if submitted >= MAX_GEMINI_IMAGES:
                        logger.warning("페이지 %d: 이미지가 %d장을 넘어 Gemini로 읽지 않았어요.", page.number + 1, MAX_GEMINI_IMAGES)
                        break
                    image = page.get_pixmap(dpi=SCANNED_PAGE_DPI, clip=clip).tobytes("png")
                    images.append(pool.submit(read_scanned_image, image, page.number + 1, deadline))
                    submitted += 1
                pages.append((text, clips == [None], images))

        texts = []
        for text, scanned, images in pages:
            read = [future.result() for future in images]
            if scanned:
                texts.append(read[0] if read and read[0] else text)
            else:
                texts.append("\n\n".join(part for part in [text, *read] if part))
    return "\n\n".join(text for text in texts if text)


# 쪽 면적의 FIGURE_MIN_AREA_RATIO 이상인 그림 영역을 위에서 아래 순서로 돌려준다. 같은 자리에 겹쳐 놓인 그림은 한 번만 센다.
# 그림 위에 글이 SCANNED_PAGE_MAX_CHARS자 이상 놓여 있으면 같은 글을 두 번 읽게 되므로 건너뛴다. 글이 깔린 배경 그림 속 글자는 읽지 않는다.
def figure_rects(page, blocks) -> list:
    page_area = page.rect.width * page.rect.height
    rects = []
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if rect.is_empty or rect.width * rect.height < page_area * FIGURE_MIN_AREA_RATIO:
            continue
        if any(abs(rect.x0 - other.x0) < 1 and abs(rect.y0 - other.y0) < 1 for other in rects):
            continue
        if text_length_inside(rect, blocks) >= SCANNED_PAGE_MAX_CHARS:
            continue
        rects.append(rect)
    return sorted(rects, key=lambda rect: (rect.y0, rect.x0))


# 면적의 절반 이상이 rect 안에 들어 있는 텍스트 블록의 글자 수를 더한다.
def text_length_inside(rect, blocks) -> int:
    total = 0
    for block in blocks:
        box = pymupdf.Rect(block[:4])
        overlap = box & rect
        if not overlap.is_empty and overlap.width * overlap.height >= box.width * box.height / 2:
            total += len(block[4].strip())
    return total


# Gemini가 다시 시도해도 읽지 못하면 그 페이지는 직접 읽은 글자만 쓴다 (예전과 같은 결과).
def read_scanned_image(image: bytes, page_number: int, deadline: float) -> str:
    remaining = deadline - time.monotonic()
    if remaining < gemini.MIN_CALL_TIMEOUT:
        logger.warning("페이지 %d 이미지: 시간이 모자라 Gemini로 읽지 않았어요.", page_number)
        return ""
    try:
        text = read_image_text(image, "image/png", remaining, PDF_IMAGE_PROMPT).strip()
        return "" if text.startswith(NO_TEXT) else text
    except gemini.GeminiError as error:
        logger.warning("페이지 %d 이미지를 Gemini로 읽지 못했어요: %s", page_number, error)
        return ""


# Spring이 전달한 로컬 경로에서 원본 파일을 읽는다.
# Spring이 암호화해 저장한 파일은 같은 키로 복호화한다 (암호화 전 평문 파일은 그대로).
def read_file(path: str) -> bytes:
    with open(path, "rb") as file:
        return file_crypto.decrypt(file.read())


# ---- 청크 분할·임베딩 (ingest_doc · ingest_posting · search_chunks) ----

MODEL_ID = "Snowflake/snowflake-arctic-embed-m-v2.0"

# 시작할 때 임베딩 모델을 한 번 불러온다.
model = OnnxEmbeddingModel()

# 임베딩 모델과 같은 토크나이저로 청크 길이를 계산한다.
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    model.tokenizer,
    chunk_size=550,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""],
    keep_separator="end",
)


def split_chunks(text: str) -> list[str]:
    return splitter.split_text(text)


def get_embedding(chunks: list[str]):
    return model.encode_document(chunks, normalize_embeddings=True)


# ---- 자기소개서 추출 (ingest_doc) ----

# 제목을 비교할 때만 공백을 제거하므로 원문에는 영향을 주지 않는다.
INTRO_HEADINGS = {
    "자기소개",
    "자기소개서",
    "간단한자기소개",
    "지원동기",
    "입사후포부",
    "성장과정",
    "성격의장단점",
    "직무역량",
}

OTHER_HEADINGS = {
    "인적사항",
    "기본정보",
    "연락처",
    "학력",
    "학력사항",
    "경력",
    "경력사항",
    "프로젝트",
    "프로젝트경험",
    "프로젝트이력",
    "기술스택",
    "보유기술",
    "교육",
    "교육이력",
    "교육사항",
    "자격증",
    "자격사항",
    "수상경력",
    "어학",
    "첨부파일",
    "포트폴리오",
}

# 문항이 아니라 자소서 전체를 가리키는 제목이다.
DOCUMENT_TITLES = {"자기소개서", "자기소개"}

HEADING_PREFIX = re.compile(r"^\s*(?:[•·▪●■▶◆]\s*|\d{1,2}[.)]\s*)")
HEADING_SEPARATOR = re.compile(r"[:：]", maxsplit=0) if False else re.compile(r"[:：]")

# 줄 끝이 문장부호(뒤에 따옴표·괄호 허용)면 문장이 끝난 것으로 본다.
SENTENCE_END = re.compile(r"[.!?…。][\"'”’)\]]*$")
LIST_START = re.compile(r"^(?:[-•·▪●■▶◆]|\d{1,2}[.)](?!\d))\s*")
HANGUL_WRAP = re.compile(r"[가-힣]$")
HANGUL_START = re.compile(r"^[가-힣]")
# 줄 끝이 조사·어미로 끝나면 원래 띄어쓰기 자리로 보고 공백을 넣는다.
WORD_END = re.compile(r"(?:[,은는을를에의서한도와과로고며해면게든데]|면서|하고|하며|에서|으로)$")
# 서명·날짜 줄을 만나면 자기소개 구간을 닫는다.
INTRO_END = re.compile(
    r"^(?:위의?\s*(?:모든\s*)?기재\s*사항|작성자\s*[:：]|\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일$)"
)
# 같은 문단 안 줄 간격(pt). 샘플 PDF는 4.0, 문단·제목 사이는 6.9 이상이다.
SAME_PARAGRAPH_GAP = 5.0
# 제목 줄은 짧으므로, 이 길이 이상인 줄만 다음 페이지로 이어지는 본문으로 본다.
PAGE_CONTINUE_MIN = 30


# 자소서 추출에만 쓰도록 PDF 블록을 문단 단위로 다시 묶어 읽는다. 청크용 load_text는 그대로 둔다.
def load_pdf_paragraphs(path: str) -> str:
    text = ""
    with pymupdf.open(stream=read_file(path), filetype="pdf") as document:
        for page in document:
            page_text = merge_page_blocks(page)
            if not page_text:
                continue

            # 앞 페이지가 긴 줄에서 문장이 끝나지 않았으면 다음 페이지로 이어지는 문단이다.
            last_line = text.rsplit("\n", 1)[-1].rstrip()
            if len(last_line) >= PAGE_CONTINUE_MIN and not SENTENCE_END.search(last_line):
                text += "\n" + page_text
            else:
                text += ("\n\n" if text else "") + page_text

    return text


# 줄마다 블록이 나뉜 PDF에서 위아래로 붙고 시작 위치가 같은 블록은 한 문단으로 잇는다.
def merge_page_blocks(page) -> str:
    blocks = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        lines = [
            (line, "".join(span["text"] for span in line["spans"]))
            for line in block["lines"]
        ]
        lines = [(line, text) for line, text in lines if text.strip()]
        if lines:
            blocks.append((block["bbox"], lines))

    # 본문 오른쪽 끝. 줄이 여기까지 차지 않고 끝났으면 글자가 더 들어갈 자리가 있었다는 뜻이라
    # 단어 경계에서 줄이 바뀐 것으로 보고 줄 끝에 공백을 남긴다.
    right = max((line["bbox"][2] for _, lines in blocks for line, _ in lines), default=0)

    def block_text(lines) -> str:
        texts = []
        for line, text in lines:
            size = max((span["size"] for span in line["spans"]), default=10)
            if (
                right - line["bbox"][2] > size * 1.5
                and not text.endswith(" ")
                and not SENTENCE_END.search(text)
            ):
                text += " "
            texts.append(text)
        return "\n".join(texts)

    # 이 페이지의 기본 줄 간격 = 같은 x에서 시작하는 블록 사이 간격 중 가장 작은 값
    gaps = [
        cur[0][1] - prev[0][3]
        for prev, cur in zip(blocks, blocks[1:])
        if abs(cur[0][0] - prev[0][0]) < 2 and cur[0][1] - prev[0][3] > 0
    ]
    base = min(gaps) if gaps else SAME_PARAGRAPH_GAP
    threshold = max(SAME_PARAGRAPH_GAP, base * 1.4)

    parts: list[str] = []
    prev = None
    first_of_part = False
    for bbox, lines in blocks:
        text = block_text(lines).strip("\r\n")
        if prev is not None and bbox[1] - prev[3] <= threshold:
            indent = prev[0] - bbox[0]
            size = max((s["size"] for s in lines[0][0]["spans"]), default=10)
            same_x = abs(indent) < 2
            # 문단 첫 줄만 들여 쓴 경우: 앞 블록이 문단의 첫 블록이고 글자 3개 폭 이내로 들어가 있음
            first_line_indent = first_of_part and 2 <= indent <= size * 3
            if same_x or first_line_indent:
                parts[-1] += "\n" + text
                prev = bbox
                first_of_part = False
                continue
        parts.append(text)
        prev = bbox
        first_of_part = True
    return "\n\n".join(parts)


# 제목이 확인된 자기소개 문단을 원문 순서대로 모은다.
def extract_cover_letter_text(text: str) -> str | None:
    sections: list[str] = []
    paragraphs: list[str] = []
    in_intro = False

    for line in text.splitlines():
        if in_intro and INTRO_END.match(line.strip()):
            section = join_wrapped_lines(paragraphs)
            if section:
                sections.append(section)

            paragraphs = []
            in_intro = False
            continue

        heading_candidate = HEADING_PREFIX.sub("", line, count=1)
        parts = HEADING_SEPARATOR.split(heading_candidate, maxsplit=1)
        heading = "".join(parts[0].split()).strip("[]【】")

        if heading in INTRO_HEADINGS or heading in OTHER_HEADINGS:
            section = join_wrapped_lines(paragraphs)
            if section:
                sections.append(section)

            paragraphs = []
            in_intro = heading in INTRO_HEADINGS

            # `1. 지원 동기` 같은 문항 제목은 첨삭 맥락이라 남긴다. 문서 제목(자기소개서)만 뺀다.
            keep_title = heading not in DOCUMENT_TITLES or bool(HEADING_PREFIX.match(line))

            # `지원동기: 본문`처럼 제목과 본문이 같은 줄에 있는 경우다.
            if in_intro and len(parts) == 2 and parts[1].strip():
                paragraphs.append(line.strip() if keep_title else parts[1].strip())
            elif in_intro and keep_title:
                # 제목 다음에 빈 줄을 넣어 본문과 이어 붙지 않게 한다.
                paragraphs.extend([line.strip(), ""])

            continue

        if in_intro:
            paragraphs.append(line)

    last_section = join_wrapped_lines(paragraphs)
    if last_section:
        sections.append(last_section)

    return "\n\n".join(sections) or None


# PDF 줄바꿈으로 끊긴 문장은 이어 붙이고, 문장 끝·목록·빈 줄에서만 줄을 나눈다.
def join_wrapped_lines(lines: list[str]) -> str:
    blocks: list[str] = []
    current = ""

    prev_raw = ""
    for raw in lines:
        line = " ".join(raw.split())
        if not line:
            if current:
                blocks.append(current)
                current = ""
            continue

        if not current:
            current = line
        elif SENTENCE_END.search(current) or LIST_START.match(line):
            current += "\n" + line
        # 한글 글자 단위 줄바꿈으로 끊긴 단어는 공백 없이 잇는다.
        # 원래 줄 끝에 공백이 남아 있으면 단어 단위 줄바꿈이므로 띄어 쓴다.
        # 숫자 바로 뒤에서 줄이 바뀐 경우(1.4 / 초)는 단위가 이어지는 것으로 보고 붙인다.
        elif (
            re.search(r"\d$", current)
            and HANGUL_START.match(line)
            and not prev_raw[-1:].isspace()
        ):
            current += line
        elif (
            HANGUL_WRAP.search(current)
            and HANGUL_START.match(line)
            and not WORD_END.search(current)
            and not prev_raw[-1:].isspace()
        ):
            current += line
        else:
            current += " " + line
        prev_raw = raw

    if current:
        blocks.append(current)

    return "\n\n".join(blocks)


# ---- 공고 요건 추출 (ingest_posting) ----

GEMINI_MODEL = "gemini-3.5-flash-lite"


class Requirement(BaseModel):
    kind: Literal["REQUIRED", "PREFERRED", "DUTY", "TALENT"]
    content: str
    keyword: str
    source_text: str


# 공고 본문에서 필수·우대 요건과 담당 업무, 인재상을 추출한다.
def extract_requirements(
    text: str, timeout: float = gemini.TOTAL_TIMEOUT
) -> list[Requirement]:
    response = gemini.generate(
        [
            "아래 채용 공고에서 요건을 한 문장씩 뽑아 줘.\n"
            "- kind: 필수 자격은 REQUIRED, 우대 사항은 PREFERRED, 담당 업무는 DUTY, 인재상은 TALENT\n"
            "- content: 요건 문장 (예: 운영 중 발생한 문제를 해결한 경험)\n"
            "- keyword: 짧게 정규화한 키워드 (예: 테스트 코드, 문제 해결, 배포)\n"
            "- source_text: 그 요건이 나온 공고 본문 문장을 그대로\n\n"
            + text
        ],
        types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=list[Requirement],
        ),
        timeout=timeout,
    )
    return response.parsed or []


# 공고 대표 벡터에 요건 종류별로 반영하는 비율. 인재상(TALENT)은 넣지 않는다.
POSTING_WEIGHTS = {"REQUIRED": 2, "DUTY": 2, "PREFERRED": 1}


# 요건 벡터의 가중 평균으로 공고 대표 벡터를 만든다.
def get_posting_vector(kinds: list[str], req_vectors):
    weights = [POSTING_WEIGHTS.get(kind, 0) for kind in kinds]
    if not any(weights):
        return None

    mean = np.average(req_vectors, axis=0, weights=weights)
    return mean / np.linalg.norm(mean)
