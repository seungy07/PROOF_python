# 공고 추천·직접 비교 중에 Controller가 HTTP 오류로 바꾸는 예외들이다.


class InvalidVersions(Exception):
    """선택한 자료 버전으로 분석할 수 없는 경우."""


class RecommendationFailed(Exception):
    """요건 판정을 완료하지 못한 경우."""


class PostingUnavailable(Exception):
    """게시 중인 공고를 찾을 수 없는 경우."""


class PostingMatchConflict(Exception):
    """공고 버전이 바뀌었거나 평가할 요건이 준비되지 않은 경우."""
