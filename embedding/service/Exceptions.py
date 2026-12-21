# 임베딩·공고 분석 중에 Controller가 HTTP 오류로 바꾸는 예외들이다.


class VersionConflict(Exception):
    """공고 버전이 달라졌거나 해당 버전의 요건이 이미 저장된 경우."""


class PostingTextMissing(Exception):
    """공고를 찾을 수 없거나 분석할 본문이 없는 경우."""


class RequirementsMissing(Exception):
    """공고 본문에서 요건을 하나도 추출하지 못한 경우."""
