"""PDF 읽기 — 글자 페이지는 직접 읽고, 이미지로만 된 스캔 페이지만 Gemini로 읽는지 확인한다. (Gemini 없이)"""

import threading
import time
from types import SimpleNamespace

import pymupdf

from core import gemini
from embedding.service import utils
from embedding.service.utils import SCANNED_PAGE_DPI, load_pdf_text, load_text

TEXT_PAGE = "Built an order API with Spring Boot and JPA, and cut response time by 40 percent."
SCANNED_TEXT = "Scanned page: deployed the service on AWS ECS."


# 글자 페이지 1장과, 같은 내용을 이미지로만 넣은 스캔 페이지 1장으로 PDF를 만든다.
def make_pdf(scanned_first: bool = False) -> bytes:
    source = pymupdf.open()
    source.new_page().insert_text((72, 72), SCANNED_TEXT, fontsize=14)
    image = source[0].get_pixmap(dpi=100).tobytes("png")

    document = pymupdf.open()
    for kind in (["scan", "text"] if scanned_first else ["text", "scan"]):
        page = document.new_page()
        if kind == "text":
            page.insert_text((72, 72), TEXT_PAGE, fontsize=11)
        else:
            page.insert_image(page.rect, stream=image)
    return document.tobytes()


def fake_generate(calls, text=SCANNED_TEXT):
    def generate(contents, *args, **kwargs):
        calls.append(contents)
        return SimpleNamespace(text=text)
    return generate


def test_only_scanned_page_goes_to_gemini_in_page_order(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls))

    text = load_pdf_text(make_pdf(scanned_first=True), timeout=gemini.TOTAL_TIMEOUT)

    assert len(calls) == 1
    assert calls[0][0].inline_data.mime_type == "image/png"
    assert text.index(SCANNED_TEXT) < text.index(TEXT_PAGE)


def test_text_only_pdf_does_not_call_gemini(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls))
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), TEXT_PAGE, fontsize=11)

    text = load_pdf_text(document.tobytes(), timeout=gemini.TOTAL_TIMEOUT)

    assert calls == []
    assert text.strip() == TEXT_PAGE


# 다시 시도해도 실패하면 그 페이지만 빠지고 나머지 글은 그대로 남는다.
def test_gemini_failure_keeps_other_pages(monkeypatch):
    def fail(*args, **kwargs):
        raise gemini.GeminiError("응답 없음")
    monkeypatch.setattr(gemini, "generate", fail)

    text = load_pdf_text(make_pdf(), timeout=gemini.TOTAL_TIMEOUT)

    assert text.strip() == TEXT_PAGE


def test_no_time_left_skips_gemini(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls))

    text = load_pdf_text(make_pdf(), timeout=gemini.MIN_CALL_TIMEOUT - 1)

    assert calls == []
    assert text.strip() == TEXT_PAGE


# 스캔 페이지가 많아도 Gemini에는 2개까지만 동시에 보낸다.
# 앞쪽 페이지일수록 늦게 답하게 해서 끝나는 순서를 뒤집어도, 글은 페이지 순서대로 이어진다.
def test_scanned_pages_are_read_two_at_a_time_in_page_order(monkeypatch):
    source = pymupdf.open()
    source.new_page().insert_text((72, 72), SCANNED_TEXT, fontsize=14)
    image = source[0].get_pixmap(dpi=50).tobytes("png")
    document = pymupdf.open()
    for index in range(5):
        page = document.new_page(width=300 + 50 * index, height=400)
        page.insert_image(page.rect, stream=image)
    data = document.tobytes()
    # 페이지마다 폭이 달라서, Gemini에 간 이미지의 폭으로 몇 번째 페이지인지 알 수 있다.
    widths = [page.get_pixmap(dpi=SCANNED_PAGE_DPI).width for page in pymupdf.open(stream=data, filetype="pdf")]

    lock = threading.Lock()
    running = peak = 0

    def generate(contents, *args, **kwargs):
        nonlocal running, peak
        index = widths.index(int.from_bytes(contents[0].inline_data.data[16:20], "big"))
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.03 * (5 - index))
        with lock:
            running -= 1
        return SimpleNamespace(text=f"scan page {index}")

    monkeypatch.setattr(gemini, "generate", generate)

    text = load_pdf_text(data, timeout=gemini.TOTAL_TIMEOUT)

    assert peak == 2
    assert text.split("\n\n") == [f"scan page {index}" for index in range(5)]


# 글이 있는 페이지에 그림을 rects 자리마다 넣어 PDF를 만든다. (페이지 크기 600x800)
def make_figure_pdf(*rects) -> bytes:
    source = pymupdf.open()
    source.new_page(width=300, height=200).insert_text((20, 100), "Kafka", fontsize=14)
    image = source[0].get_pixmap(dpi=100).tobytes("png")
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    page.insert_text((50, 40), TEXT_PAGE, fontsize=11)
    for rect in rects:
        page.insert_image(pymupdf.Rect(rect), stream=image, keep_proportion=False)
    return document.tobytes()


# 글 옆의 큰 그림은 그 영역만 잘라 읽고, 읽은 글은 페이지 글 뒤에 붙인다.
def test_large_figure_is_read_after_page_text(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls, "figure text"))
    data = make_figure_pdf((50, 100, 530, 400))  # 쪽 면적의 30%
    page_width = pymupdf.open(stream=data, filetype="pdf")[0].get_pixmap(dpi=SCANNED_PAGE_DPI).width

    text = load_pdf_text(data, timeout=gemini.TOTAL_TIMEOUT)

    assert len(calls) == 1
    assert int.from_bytes(calls[0][0].inline_data.data[16:20], "big") < page_width
    assert text.index(TEXT_PAGE) < text.index("figure text")


def test_small_icon_is_not_read(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls))

    text = load_pdf_text(make_figure_pdf((50, 100, 150, 196)), timeout=gemini.TOTAL_TIMEOUT)  # 쪽 면적의 2%

    assert calls == []
    assert text.strip() == TEXT_PAGE


# 상한을 넘은 그림은 읽지 않지만, 페이지 글은 그대로 남는다.
def test_gemini_images_are_capped(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls, "figure text"))
    monkeypatch.setattr(utils, "MAX_GEMINI_IMAGES", 2)
    data = make_figure_pdf((50, 60, 530, 260), (50, 300, 530, 500), (50, 540, 530, 740))  # 각 20%

    text = load_pdf_text(data, timeout=gemini.TOTAL_TIMEOUT)

    assert len(calls) == 2
    assert text.count("figure text") == 2
    assert TEXT_PAGE in text


# 글자 없는 장식 그림이면 Gemini의 답을 버리고 페이지 글만 남긴다.
def test_figure_without_text_adds_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls, "NO_TEXT"))

    text = load_pdf_text(make_figure_pdf((50, 100, 530, 400)), timeout=gemini.TOTAL_TIMEOUT)

    assert len(calls) == 1
    assert text.strip() == TEXT_PAGE


# 배경 그림 위에 글이 있으면 같은 글이 두 번 들어가지 않게 그림을 읽지 않는다.
def test_background_image_under_text_is_skipped(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls))
    source = pymupdf.open()
    source.new_page()
    image = source[0].get_pixmap(dpi=50).tobytes("png")
    document = pymupdf.open()
    page = document.new_page()
    page.insert_image(page.rect, stream=image)
    page.insert_text((50, 80), TEXT_PAGE, fontsize=11)

    text = load_pdf_text(document.tobytes(), timeout=gemini.TOTAL_TIMEOUT)

    assert calls == []
    assert text.strip() == TEXT_PAGE


# 공고 이미지는 PDF용 문구가 아니라 원래 문구로 읽는다.
def test_posting_image_keeps_original_prompt(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(gemini, "generate", fake_generate(calls))
    path = tmp_path / "posting.png"
    path.write_bytes(b"image")

    assert load_text(str(path)) == SCANNED_TEXT
    assert calls[0][1] == "이미지 속 텍스트를 빠짐없이 그대로 옮겨 적어 줘. 문단은 빈 줄로 구분해 줘."
