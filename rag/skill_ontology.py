# 기술 온톨로지(OWL 2 RL)로 Gemini의 "충족"을 확인한다. 설계도와 기술 목록은 rag/ontology/ontology.ttl에 있다.
# 흐름: 자료 → infer_skills(이름 찾기 · 추론) → find_unsupported(요건을 조건으로 바꿔 SPARQL로 질문)
import os
import re
import threading
from pathlib import Path

import owlrl
from rdflib import RDF, RDFS, SKOS, Graph, Literal, Namespace
from rdflib.plugins.sparql import prepareQuery

ONTOLOGY_PATH = Path(__file__).resolve().parent / "ontology" / "ontology.ttl"
P = Namespace("https://proof.local/onto#")

# 조건 가운데 하나라도 채울 기술이 자료에 없는 요건을 찾는다.
UNSUPPORTED = prepareQuery("""
    SELECT DISTINCT ?requirement WHERE {
      ?requirement a :Requirement ; :hasCondition ?condition .
      FILTER NOT EXISTS { ?condition :accepts ?skill . :applicant :hasSkill ?skill }
      FILTER NOT EXISTS { ?condition :acceptsKind ?kind . :applicant :hasSkill ?other . ?other a ?kind }
    }""", initNs={"": P})
# rdflib은 실행 중인 값을 쿼리 객체에 적어 두므로, 공고를 동시에 판정할 때 한 번에 하나씩 실행한다.
QUERY_LOCK = threading.Lock()


# .env의 ONTOLOGY_CHECK=off로 끄면 Gemini 판정을 그대로 쓴다.
def is_enabled() -> bool:
    return os.getenv("ONTOLOGY_CHECK", "on").strip().lower() != "off"


# 자료에서 찾은 기술 이름을 넣고 추론해, 지원자가 가진 기술을 담은 그래프를 만든다. (React → JavaScript)
# 꺼져 있으면 None을 돌려준다.
def infer_skills(chunks: list[tuple]) -> Graph | None:
    if not is_enabled():
        return None
    graph = Graph()
    graph += BASE
    add_applicant(graph, chunks)
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(graph)
    return graph


def add_applicant(graph: Graph, chunks: list[tuple]) -> None:
    graph.add((P.applicant, RDF.type, P.Applicant))
    for _, _, node in find_names("\n".join(content for _, content in chunks)):
        if is_kind(node):
            # "CI/CD를 구축했다"처럼 종류만 적혀 있으면 그 종류의 이름 모를 기술을 가진 것으로 넣는다.
            kind, node = node, P["any" + node.split("#")[1]]
            graph.add((node, RDF.type, kind))
            graph.set((node, RDFS.label, Literal(f"이름 없는 {kind.split('#')[1]}")))
        graph.add((P.applicant, P.mentions, node))


# {요건 ID: (요건, Gemini가 고른 근거 문장)}에서 요건의 기술이 자료에 없는 요건 ID를 찾는다.
def find_unsupported(skills: Graph, confirmed: dict[int, tuple[str, str]]) -> set[int]:
    graph = Graph()
    for requirement_id, (content, quote) in confirmed.items():
        conditions = parse_requirement(content)
        # 종류를 묻는 조건("RDBMS 경험")은 근거 문장에 목록에 없는 이름("Oracle")이 있으면 판단하지 않는다.
        if any(is_open or any(map(is_kind, nodes)) for nodes, is_open in conditions) and has_unknown_name(quote):
            continue
        add_requirement(graph, requirement_id, conditions)
    if not len(graph):
        return set()
    with QUERY_LOCK:
        return {int(row.requirement.split("requirement")[1]) for row in (graph + skills).query(UNSUPPORTED)}


def add_requirement(graph: Graph, requirement_id: int, conditions: list[tuple]) -> None:
    requirement = P[f"requirement{requirement_id}"]
    for index, (nodes, is_open) in enumerate(conditions):
        condition = P[f"condition{requirement_id}_{index}"]
        graph.add((requirement, RDF.type, P.Requirement))
        graph.add((condition, RDF.type, P.Condition))
        graph.add((requirement, P.hasCondition, condition))
        for node in nodes:
            if is_kind(node):
                graph.add((condition, P.acceptsKind, node))
                continue
            graph.add((condition, P.accepts, node))
            if is_open:
                for kind in BASE.objects(node, RDF.type):
                    graph.add((condition, P.acceptsKind, kind))


# 요건 문장을 (인정하는 기술들, 같은 종류도 인정하는지) 조건 목록으로 바꾼다. 조건을 모두 채워야 요건을 채운다.
# 기술 이름이 없거나, 목록에 없는 이름이 섞였거나, 기술이 아닌 선택지가 "또는"으로 붙으면 빈 목록을 돌려준다.
def parse_requirement(content: str) -> list[tuple]:
    tokens = find_names(content)
    if not tokens or has_unknown_name(content):
        return []

    # 괄호 밖에 기술이 있으면 괄호 안은 예시나 다른 이름으로 본다.
    spans = [match.span() for match in re.finditer(r"\([^)]*\)", content)]
    outside = [token for token in tokens if not any(start <= token[0] < end for start, end in spans)]
    if outside:
        tokens = outside
        for start, end in spans:
            content = content[:start] + " " * (end - start) + content[end:]

    either = re.compile(r"\s*(?:또는|혹은|나\s|이나\s)\s*")
    joined = re.compile(r"[\s,·/\-]*|\s*(?:와|과|및)\s*")
    for match in re.finditer(r"또는|혹은", content):
        before = any(not content[end:match.start()].strip() for _, end, _ in tokens if end <= match.start())
        after = any(not content[match.end():start].strip() for start, _, _ in tokens if start >= match.end())
        if not (before and after):
            return []

    # 이어진 이름들을 한 묶음으로 모은다. 묶음 뒤에 "등"이 오면 그중 하나, 또는 같은 종류면 된다.
    runs = [[tokens[0]]]
    for previous, token in zip(tokens, tokens[1:]):
        gap = content[previous[1]:token[0]]
        if joined.fullmatch(gap) or either.fullmatch(gap):
            runs[-1].append(token)
        else:
            runs.append([token])

    # "Java 개발 경험, Kotlin 경험자 우대"는 어디까지 필요한 기술인지 알 수 없다.
    if len(runs) > 1 and "우대" in content:
        return []

    conditions, after_open = [], False
    for run in runs:
        tail = content[run[-1][1]:]
        is_open = re.match(r"\s*(?:등(?:의|을|으로|과|에)?(?![가-힣])|(?:와|과)?\s*같은)", tail) is not None
        if after_open and len(run) == 1 and is_kind(run[0][2]):
            after_open = False  # "Kafka 등 메시지 큐"의 메시지 큐는 앞 조건의 설명이다
            continue
        after_open = is_open
        if is_open:
            conditions.append(({node for _, _, node in run}, True))
            continue
        # "A, B 또는 C", "A/B", "A, B 중 하나"는 그중 하나면 되고, 나머지는 모두 있어야 한다.
        names = [node for _, _, node in run]
        gaps = [content[previous[1]:token[0]] for previous, token in zip(run, run[1:])]
        if any(either.fullmatch(gap) or "/" in gap for gap in gaps) or re.match(r"\s*중\s", tail):
            conditions.append((set(names), False))
        else:
            conditions += [({node}, False) for node in names]
    return conditions


# 글에서 기술 이름을 (시작, 끝, 기술)로 찾는다.
# 긴 이름부터 찾고 찾은 자리는 지워, "React Query"를 "React"로 읽지 않게 한다.
def find_names(text: str) -> list[tuple]:
    found = []
    for pattern, node in NAMES:
        found += [(match.start(), match.end(), node) for match in pattern.finditer(text)]
        text = pattern.sub(lambda match: "\0" * len(match[0]), text)
    return sorted(found)


def has_unknown_name(text: str) -> bool:
    for start, end, _ in find_names(text):
        text = text[:start] + " " * (end - start) + text[end:]
    return re.search(r"[A-Za-z]", text) is not None


# "관계형 데이터베이스"처럼 기술 하나가 아니라 종류(클래스)인지 본다.
def is_kind(node) -> bool:
    return (node, RDFS.subClassOf, None) in BASE


def name_pattern(name: str) -> re.Pattern:
    parts = [re.escape(part) for part in re.split(r"[ .]+", name)]
    return re.compile(r"(?<![A-Za-z가-힣])" + r"[\s._-]*".join(parts) + r"(?:\.?js)?(?![A-Za-z]|스크립트)", re.IGNORECASE)


BASE = Graph().parse(ONTOLOGY_PATH)
NAMES = [
    (name_pattern(name), node)
    for name, node in sorted(
        ((str(label), node) for prop in (RDFS.label, SKOS.altLabel) for node, label in BASE.subject_objects(prop)),
        key=lambda item: (-len(item[0]), item[0]),
    )
]
