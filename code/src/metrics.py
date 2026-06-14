"""
형태소 기반 ROUGE 평가 메트릭 (v2)

v2 전략의 '4. ROUGE 평가 일치화' 섹션을 구현합니다.
baseline의 rouge==1.0.1 패키지는 공백 토큰화 기반이지만,
실제 리더보드는 형태소 분석기 기반 ROUGE로 평가합니다.

이 모듈은 양쪽 방식을 모두 제공해 dev-public 상관을 검증할 수 있게 합니다:
1. compute_rouge_whitespace(): baseline과 동일 (공백 기반)
2. compute_rouge_morph(): 형태소 기반 (리더보드 예상 방식)

사용 tokenizer 우선순위:
- Mecab (빠르고 정확, 권장)
- Kkma (Mecab 설치 실패 시 대체)
- 공백 기반 (fallback)
"""
import os
import warnings
from typing import List, Dict, Callable, Optional

from rouge_score import rouge_scorer
from rouge import Rouge as LegacyRouge  # baseline과 비교용


# ============ Tokenizer 선택 로직 ============
def _get_tokenizer() -> Callable[[str], List[str]]:
    """
    사용 가능한 한국어 형태소 분석기를 자동 선택.
    Mecab > Kkma > whitespace 순으로 fallback.
    """
    # Try Mecab (권장)
    try:
        from konlpy.tag import Mecab
        mecab = Mecab()
        # 실제로 동작하는지 확인
        _ = mecab.morphs("테스트")
        print("[metrics] Using Mecab tokenizer ✓")
        return lambda s: mecab.morphs(str(s)) if s else []
    except Exception as e:
        warnings.warn(f"Mecab 사용 불가 ({e}), Kkma 시도")

    # Try Kkma
    try:
        from konlpy.tag import Kkma
        kkma = Kkma()
        _ = kkma.morphs("테스트")
        print("[metrics] Using Kkma tokenizer ✓")
        return lambda s: kkma.morphs(str(s)) if s else []
    except Exception as e:
        warnings.warn(f"Kkma도 사용 불가 ({e}), 공백 기반 tokenizer로 fallback")

    # Fallback: whitespace
    print("[metrics] ⚠️ Using whitespace tokenizer (형태소 분석기 없음)")
    return lambda s: str(s).split() if s else []


# 전역 tokenizer (lazy init)
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = _get_tokenizer()
    return _tokenizer


def tokenize_ko(text: str) -> str:
    """한국어 텍스트를 형태소 단위로 공백 분리된 문자열로 반환"""
    tokenizer = get_tokenizer()
    return ' '.join(tokenizer(text))


# ============ ROUGE 계산 함수들 ============
def compute_rouge_morph(preds: List[str], refs: List[str]) -> Dict[str, float]:
    """
    형태소 기반 ROUGE (리더보드 호환 예상).

    Args:
        preds: 모델 생성 요약문 리스트
        refs: 정답 요약문 리스트

    Returns:
        dict: {'rouge1': ..., 'rouge2': ..., 'rougeL': ..., 'rouge_avg': ...}
    """
    assert len(preds) == len(refs), f"preds({len(preds)}) != refs({len(refs)})"

    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=False
    )
    scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    for p, r in zip(preds, refs):
        # 빈 문자열 방어
        p_tok = tokenize_ko(p) if p and str(p).strip() else "empty"
        r_tok = tokenize_ko(r) if r and str(r).strip() else "empty"
        s = scorer.score(r_tok, p_tok)
        for k in scores:
            scores[k].append(s[k].fmeasure)

    result = {k: sum(v) / len(v) for k, v in scores.items()}
    result['rouge_avg'] = sum(result.values()) / 3
    return result


def compute_rouge_whitespace(preds: List[str], refs: List[str]) -> Dict[str, float]:
    """
    baseline 동일 방식 (공백 토큰화 기반 ROUGE).
    dev-public 상관 비교용.
    """
    rouge = LegacyRouge()
    # 공백만 있는 문자열 방어
    preds = [p.strip() if p and str(p).strip() else "empty" for p in preds]
    refs = [r.strip() if r and str(r).strip() else "empty" for r in refs]

    results = rouge.get_scores(preds, refs, avg=True)
    result = {k: v['f'] for k, v in results.items()}
    # 키 정규화 (rouge-1 -> rouge1 등)
    result = {k.replace('-', ''): v for k, v in result.items()}
    result['rouge_avg'] = sum(result.values()) / 3
    return result


def compute_rouge_multi_ref(preds: List[str], refs_list: List[List[str]],
                             method: str = 'mean') -> Dict[str, float]:
    """
    Multi-reference ROUGE (대회 실제 평가 방식).

    대회는 3개 정답 요약문에 대한 ROUGE의 평균을 취합니다.
    학습 시 dev 평가에서 multi-ref를 사용하면 리더보드와 더 일치합니다.

    Args:
        preds: 모델 예측 N개
        refs_list: 각 샘플당 M개 reference의 리스트 (shape: [N, M])
        method: 'mean' (평균) | 'max' (최대)

    Returns:
        {rouge1, rouge2, rougeL, rouge_avg}
    """
    assert len(preds) == len(refs_list)

    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=False
    )

    all_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    for pred, refs in zip(preds, refs_list):
        p_tok = tokenize_ko(pred) if pred and str(pred).strip() else "empty"
        per_ref_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        for r in refs:
            r_tok = tokenize_ko(r) if r and str(r).strip() else "empty"
            s = scorer.score(r_tok, p_tok)
            for k in per_ref_scores:
                per_ref_scores[k].append(s[k].fmeasure)

        # Aggregate per-reference scores
        for k in all_scores:
            if method == 'max':
                all_scores[k].append(max(per_ref_scores[k]))
            else:
                all_scores[k].append(sum(per_ref_scores[k]) / len(per_ref_scores[k]))

    result = {k: sum(v) / len(v) for k, v in all_scores.items()}
    result['rouge_avg'] = sum(result.values()) / 3
    return result


# ============ Huggingface Trainer 호환 래퍼 ============
def make_compute_metrics_fn(tokenizer, remove_tokens: Optional[List[str]] = None,
                             method: str = 'morph'):
    """
    Huggingface Seq2SeqTrainer의 compute_metrics 인자로 쓸 함수 생성.

    Args:
        tokenizer: 모델의 tokenizer (decoding용)
        remove_tokens: 생성문에서 제거할 특수 토큰들
        method: 'morph' (형태소) | 'whitespace' (공백) | 'both'

    Returns:
        pred -> dict 형태의 함수
    """
    if remove_tokens is None:
        remove_tokens = ['<usr>', '<s>', '</s>', '<pad>']

    def _compute_metrics(pred):
        predictions = pred.predictions
        labels = pred.label_ids

        # -100 마스크를 pad_token_id로 치환
        predictions[predictions == -100] = tokenizer.pad_token_id
        labels[labels == -100] = tokenizer.pad_token_id

        decoded_preds = tokenizer.batch_decode(
            predictions, clean_up_tokenization_spaces=True
        )
        decoded_labels = tokenizer.batch_decode(
            labels, clean_up_tokenization_spaces=True
        )

        # 특수 토큰 제거
        for token in remove_tokens:
            decoded_preds = [s.replace(token, ' ').strip() for s in decoded_preds]
            decoded_labels = [s.replace(token, ' ').strip() for s in decoded_labels]

        # 샘플 로깅
        print("\n" + "-" * 80)
        for i in range(min(3, len(decoded_preds))):
            print(f"[PRED {i}]: {decoded_preds[i][:120]}")
            print(f"[GOLD {i}]: {decoded_labels[i][:120]}")
            print("-" * 80)

        # ROUGE 계산
        if method == 'morph':
            return compute_rouge_morph(decoded_preds, decoded_labels)
        elif method == 'whitespace':
            return compute_rouge_whitespace(decoded_preds, decoded_labels)
        elif method == 'both':
            m = compute_rouge_morph(decoded_preds, decoded_labels)
            w = compute_rouge_whitespace(decoded_preds, decoded_labels)
            # 둘 다 리턴 (morph를 메인으로)
            return {
                **{f'morph_{k}': v for k, v in m.items()},
                **{f'ws_{k}': v for k, v in w.items()},
                'rouge_avg': m['rouge_avg'],  # Trainer의 metric_for_best_model이 참조
            }
        else:
            raise ValueError(f"Unknown method: {method}")

    return _compute_metrics


# ============ Self-test ============
if __name__ == "__main__":
    preds = [
        "#Person1#은 #Person2#에게 회의가 연기되었다고 알려주었다.",
        "김 대리는 오늘 반차를 쓰고 병원에 다녀왔다.",
    ]
    refs = [
        "#Person1#가 #Person2#에게 회의 일정이 미뤄졌음을 전달했다.",
        "김 대리가 오후에 병원 진료로 반차를 사용했다.",
    ]

    print("\n=== 공백 기반 ROUGE (baseline 방식) ===")
    ws = compute_rouge_whitespace(preds, refs)
    for k, v in ws.items():
        print(f"  {k}: {v:.4f}")

    print("\n=== 형태소 기반 ROUGE (리더보드 예상 방식) ===")
    m = compute_rouge_morph(preds, refs)
    for k, v in m.items():
        print(f"  {k}: {v:.4f}")

    print("\n=== Multi-reference ROUGE ===")
    refs_list = [
        [
            "#Person1#가 #Person2#에게 회의 일정이 미뤄졌음을 전달했다.",
            "회의가 연기되었다는 소식을 #Person1#이 전했다.",
            "#Person1#은 회의가 미뤄진 것을 알렸다.",
        ],
        [
            "김 대리가 오후에 병원 진료로 반차를 사용했다.",
            "김 대리는 반차를 내고 병원에 갔다.",
            "오후 반차로 김 대리가 병원을 방문했다.",
        ],
    ]
    mr = compute_rouge_multi_ref(preds, refs_list, method='mean')
    for k, v in mr.items():
        print(f"  {k}: {v:.4f}")
