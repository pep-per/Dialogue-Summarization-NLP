"""
전처리 모듈 (v2)

v2 전략의 '3. 전처리·노이즈 강건성' 섹션을 구현합니다.
핵심 기능:
1. normalize_dialogue(): \\n, <br>, 화자 토큰 변형 등 정규화
2. inject_noise(): 학습 시 hidden-test 대비 노이즈 증강
3. detect_speaker_style(): 요약문 화자 표기 스타일 감지 (85.9% #Person, 14.1% 실명)
"""
import re
import random
from typing import List, Optional


def normalize_dialogue(text: Optional[str]) -> str:
    """
    대화문 노이즈 정규화.
    hidden-test에 나올 수 있는 노이즈 패턴을 학습 데이터 형식으로 통일합니다.

    처리 대상:
    1) \\n 문자열 -> 개행 문자 복원
    2) <br>, <BR>, <br/> -> 개행 문자
    3) 화자 토큰 변형 (#Person 1#, #person1# 등) -> #Person1#: 정규화
    4) 제로폭 문자 (U+200B~U+FEFF) 제거
    5) 중복 공백 단일화
    6) 개행 주변 공백 정리
    """
    if not isinstance(text, str):
        return text if text is not None else ""

    # 1) \\n 문자열을 개행으로 복원
    text = text.replace('\\n', '\n')

    # 2) <br>, <BR>, <br/> 모두 개행으로
    text = re.sub(r'<\s*br\s*/?\s*>', '\n', text, flags=re.IGNORECASE)

    # 3) 화자 토큰 정규화
    # "#Person 1 # :", "# person1 #:", "#Person1:" 등 모두 "#Person1#:"로
    text = re.sub(r'#\s*[Pp]erson\s*(\d+)\s*#\s*:?', r'#Person\1#:', text)

    # 4) 제로폭 문자 제거 (U+200B, U+200C, U+200D, U+FEFF)
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)

    # 5) 중복 공백 단일화 (개행은 보존)
    text = re.sub(r' {2,}', ' ', text)

    # 6) 개행 주변 불필요 공백 제거
    text = re.sub(r'\n\s*', '\n', text)
    text = re.sub(r'\s*\n', '\n', text)

    return text.strip()


def inject_noise(text: str, prob: float = 0.3) -> str:
    """
    학습 시 노이즈 증강 (확률적).
    hidden-test에 노이즈가 있을 경우를 대비해 학습 데이터 일부를
    노이즈 버전으로 변형합니다.

    Args:
        text: 원본 대화문 (정규화된 상태)
        prob: 노이즈 적용 확률 (default 0.3)

    Returns:
        확률에 따라 노이즈가 주입된 (또는 원본) 대화문
    """
    if not isinstance(text, str) or random.random() > prob:
        return text

    r = random.random()
    if r < 0.4:
        # 40% 케이스: \n -> \\n (문자열 형태)
        return text.replace('\n', '\\n')
    elif r < 0.7:
        # 30% 케이스: \n -> <br>
        return text.replace('\n', '<br>')
    elif r < 0.85:
        # 15% 케이스: 화자 토큰에 공백 주입
        return re.sub(r'#Person(\d+)#:', r'#Person \1 # :', text)
    else:
        # 15% 케이스: 복합 노이즈 (두 개 이상)
        t = text.replace('\n', '\\n')
        return re.sub(r'#Person(\d+)#:', r'#Person \1 #:', t)


def detect_speaker_style(summary: Optional[str]) -> str:
    """
    요약문의 화자 표기 스타일을 감지합니다.

    실측 분포:
    - 85.9%: #Person1#, #Person2# 형식 유지
    - 14.1%: 대화에 등장한 실명 사용 (Mr. Smith, Jack 등)

    이 함수는 Solar API 프롬프트 생성 시 스타일 일관성을 위해 사용됩니다.
    """
    if not isinstance(summary, str):
        return "person_token"

    if '#Person' in summary:
        return "person_token"
    return "real_name"


def get_speaker_style_instruction(style: str) -> str:
    """스타일 코드를 Solar 프롬프트용 한국어 지시문으로 변환"""
    if style == "person_token":
        return "#Person1#, #Person2# 형식을 그대로 유지"
    return "대화 속 실명을 그대로 사용"


def count_speakers(text: str) -> int:
    """대화문 내 화자 수 카운트"""
    if not isinstance(text, str):
        return 0
    return len(set(re.findall(r'#Person\d+#', text)))


def count_turns(text: str) -> int:
    """대화문 내 turn 수 카운트"""
    if not isinstance(text, str):
        return 0
    return len(re.findall(r'#Person\d+#:', text))


def has_masked_tokens(text: str) -> List[str]:
    """
    대화문 내 개인정보 마스킹 토큰 리스트 반환.
    후처리에서 생성문이 이 토큰들을 온전히 보존했는지 검증할 때 사용.
    """
    if not isinstance(text, str):
        return []

    masked_patterns = [
        '#PhoneNumber#', '#Address#', '#PassportNumber#',
        '#Email#', '#CardNumber#', '#DateOfBirth#',
        '#SSN#', '#CarNumber#', '#URL#',
    ]
    return [t for t in masked_patterns if t in text]


# ====== 자체 테스트 ======
if __name__ == "__main__":
    # Test 1: 기본 정규화
    test1 = "#Person1#: 안녕하세요.\\n#Person2#: 반갑습니다.<br>오늘 날씨가 좋네요."
    print("=== Test 1: Normalization ===")
    print("Input :", repr(test1))
    print("Output:", repr(normalize_dialogue(test1)))
    print()

    # Test 2: 화자 토큰 변형
    test2 = "#Person 1 # : hi \n# person2 #:hello"
    print("=== Test 2: Speaker token normalization ===")
    print("Input :", repr(test2))
    print("Output:", repr(normalize_dialogue(test2)))
    print()

    # Test 3: 노이즈 주입
    random.seed(42)
    test3 = "#Person1#: Hello\n#Person2#: World"
    print("=== Test 3: Noise injection (10 trials) ===")
    for i in range(10):
        print(f"  Trial {i}: {repr(inject_noise(test3, prob=0.5))}")
    print()

    # Test 4: 스타일 감지
    print("=== Test 4: Speaker style detection ===")
    print(detect_speaker_style("#Person1#은 #Person2#에게 인사했다."))  # -> person_token
    print(detect_speaker_style("Mr. Smith가 Dr. Hawkins에게 왔다."))   # -> real_name
    print()

    # Test 5: 마스킹 토큰 탐지
    print("=== Test 5: Masked tokens ===")
    test5 = "저의 번호는 #PhoneNumber#이고 주소는 #Address#입니다."
    print(has_masked_tokens(test5))
