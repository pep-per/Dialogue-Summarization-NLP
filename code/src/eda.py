"""
EDA 스크립트 (v2)

제공된 train/dev/test 데이터의 실측 통계를 자동 생성합니다.
Day 1에 반드시 실행하여 v2 전략 문서의 수치를 재현·확인하세요.

사용법:
    python eda.py --data_path ../data/ --output_dir ./eda_output/
"""
import os
import re
import argparse
import json
from collections import Counter

import pandas as pd
import numpy as np

# 동일 디렉토리의 preprocessing 사용
from preprocessing import count_speakers, count_turns, detect_speaker_style


def run_eda(data_path: str, output_dir: str, tokenizer_name: str = None):
    """전체 EDA를 수행하고 결과를 output_dir에 저장"""
    os.makedirs(output_dir, exist_ok=True)
    report = {}

    # ============ 1. 파일 로드 ============
    print("=" * 60)
    print("1. 데이터 파일 로드")
    print("=" * 60)

    train = pd.read_csv(os.path.join(data_path, 'train.csv'))
    dev = pd.read_csv(os.path.join(data_path, 'dev.csv'))
    test = pd.read_csv(os.path.join(data_path, 'test.csv'))
    sample = pd.read_csv(os.path.join(data_path, 'sample_submission.csv'))

    report['file_sizes'] = {
        'train': {'rows': len(train), 'columns': train.columns.tolist()},
        'dev': {'rows': len(dev), 'columns': dev.columns.tolist()},
        'test': {'rows': len(test), 'columns': test.columns.tolist()},
        'sample_submission': {'rows': len(sample), 'columns': sample.columns.tolist()},
    }

    for name, df in [('train', train), ('dev', dev), ('test', test), ('sample_submission', sample)]:
        print(f"{name:20s}: {len(df)} rows, cols={df.columns.tolist()}")

    # ============ 2. 제출 형식 검증 ============
    print("\n" + "=" * 60)
    print("2. 제출 형식 확인 (Unnamed: 0 컬럼 존재 여부)")
    print("=" * 60)

    has_unnamed = 'Unnamed: 0' in sample.columns
    report['submission_format'] = {
        'has_unnamed_0_column': has_unnamed,
        'sample_columns': sample.columns.tolist(),
        'sample_first_row': sample.iloc[0].to_dict(),
    }
    print(f"sample_submission 컬럼: {sample.columns.tolist()}")
    print(f"Unnamed: 0 컬럼 존재: {has_unnamed}")
    if has_unnamed:
        print("⚠️ 주의: baseline의 to_csv(index=False)는 제출 형식과 다릅니다!")
        print("   -> sample_submission 기반 저장 또는 index=True 필요")

    # ============ 3. 길이 분포 ============
    print("\n" + "=" * 60)
    print("3. Dialogue / Summary 길이 분포 (문자 기준)")
    print("=" * 60)

    length_stats = {}
    for name, df, col in [
        ('train_dialogue', train, 'dialogue'),
        ('dev_dialogue', dev, 'dialogue'),
        ('test_dialogue', test, 'dialogue'),
        ('train_summary', train, 'summary'),
        ('dev_summary', dev, 'summary'),
    ]:
        lens = df[col].str.len()
        stats = {
            'mean': float(lens.mean()),
            'p50': float(lens.median()),
            'p95': float(lens.quantile(0.95)),
            'p99': float(lens.quantile(0.99)),
            'max': int(lens.max()),
        }
        length_stats[name] = stats
        print(f"{name:20s}: mean={stats['mean']:.0f}, p50={stats['p50']:.0f}, "
              f"p95={stats['p95']:.0f}, p99={stats['p99']:.0f}, max={stats['max']}")

    report['length_stats_chars'] = length_stats

    # ============ 4. 토큰 길이 추정 ============
    print("\n" + "=" * 60)
    print("4. 토큰 길이 추정 (한국어 기준 1토큰 ≈ 1.5자)")
    print("=" * 60)

    # 간이 추정 (실제로는 tokenizer로 돌려야 정확)
    estimate_tokens = {}
    for key in ['train_dialogue', 'train_summary']:
        s = length_stats[key]
        estimate_tokens[key] = {
            'p95_tokens_est': int(s['p95'] / 1.5),
            'p99_tokens_est': int(s['p99'] / 1.5),
            'max_tokens_est': int(s['max'] / 1.5),
        }
        print(f"{key}: p95≈{estimate_tokens[key]['p95_tokens_est']}, "
              f"p99≈{estimate_tokens[key]['p99_tokens_est']}, "
              f"max≈{estimate_tokens[key]['max_tokens_est']} tokens")

    # 정확한 tokenizer 기반 추정 (옵션)
    if tokenizer_name:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer_name)
            print(f"\n[정확 추정] tokenizer={tokenizer_name}")
            for col in ['dialogue', 'summary']:
                lens = train[col].apply(lambda x: len(tok.encode(str(x))))
                stats = {
                    'p95': int(lens.quantile(0.95)),
                    'p99': int(lens.quantile(0.99)),
                    'max': int(lens.max()),
                }
                estimate_tokens[f'train_{col}_exact'] = stats
                print(f"  train {col}: p95={stats['p95']}, p99={stats['p99']}, max={stats['max']} tokens")
        except Exception as e:
            print(f"Tokenizer 로드 실패: {e}")

    report['token_length_estimate'] = estimate_tokens

    # 권장 설정 제시
    p99_dial = estimate_tokens['train_dialogue']['p99_tokens_est']
    p99_summ = estimate_tokens['train_summary']['p99_tokens_est']
    recommended = {
        'encoder_max_len': 1024 if p99_dial > 768 else (768 if p99_dial > 512 else 512),
        'decoder_max_len': 256 if p99_summ > 128 else 128,
    }
    report['recommended_max_len'] = recommended
    print(f"\n권장 설정: encoder_max_len={recommended['encoder_max_len']}, "
          f"decoder_max_len={recommended['decoder_max_len']}")

    # ============ 5. 화자·턴 분포 ============
    print("\n" + "=" * 60)
    print("5. 화자 / 턴 분포")
    print("=" * 60)

    for name, df in [('train', train), ('test', test)]:
        df['n_speakers'] = df['dialogue'].apply(count_speakers)
        df['n_turns'] = df['dialogue'].apply(count_turns)

    sp_stats = {
        'train_speaker_dist': train['n_speakers'].value_counts().sort_index().to_dict(),
        'test_speaker_dist': test['n_speakers'].value_counts().sort_index().to_dict(),
        'train_turns_stats': {
            'mean': float(train['n_turns'].mean()),
            'p95': float(train['n_turns'].quantile(0.95)),
            'max': int(train['n_turns'].max()),
        },
        'test_turns_stats': {
            'mean': float(test['n_turns'].mean()),
            'p95': float(test['n_turns'].quantile(0.95)),
            'max': int(test['n_turns'].max()),
        },
    }
    report['speaker_turn_stats'] = sp_stats
    print("화자 수 분포 (train):", sp_stats['train_speaker_dist'])
    print("화자 수 분포 (test): ", sp_stats['test_speaker_dist'])
    print(f"Turn 수 (train): mean={sp_stats['train_turns_stats']['mean']:.1f}, "
          f"p95={sp_stats['train_turns_stats']['p95']:.0f}, max={sp_stats['train_turns_stats']['max']}")

    # ============ 6. 마스킹 토큰 분포 ============
    print("\n" + "=" * 60)
    print("6. 개인정보 마스킹 토큰 분포")
    print("=" * 60)

    masked_tokens = [
        '#PhoneNumber#', '#Address#', '#DateOfBirth#', '#Email#',
        '#CardNumber#', '#CarNumber#', '#PassportNumber#', '#SSN#', '#URL#',
    ]
    mask_dist = {}
    for token in masked_tokens:
        train_count = train['dialogue'].str.contains(token, regex=False, na=False).sum()
        test_count = test['dialogue'].str.contains(token, regex=False, na=False).sum()
        mask_dist[token] = {'train': int(train_count), 'test': int(test_count)}
        print(f"  {token:20s}: train={train_count:4d}, test={test_count:4d}")

    report['masked_token_distribution'] = mask_dist

    # ============ 7. 노이즈 패턴 분포 ============
    print("\n" + "=" * 60)
    print("7. 노이즈 패턴 분포")
    print("=" * 60)

    noise_patterns = {
        'literal_backslash_n': r'\\n',
        'br_tag': r'<\s*br\s*/?\s*>',
        'double_space': r'  ',
        'speaker_var_1': r'#\s*[Pp]erson\s+\d+',  # #Person 1# 형식
    }
    noise_dist = {}
    for name, pattern in noise_patterns.items():
        tr = train['dialogue'].str.contains(pattern, regex=True, na=False).sum()
        te = test['dialogue'].str.contains(pattern, regex=True, na=False).sum()
        noise_dist[name] = {'train': int(tr), 'test': int(te)}
        print(f"  {name:25s}: train={tr:4d}, test={te:4d}")

    report['noise_distribution'] = noise_dist

    # ============ 8. 화자 표기 스타일 (요약문) ============
    print("\n" + "=" * 60)
    print("8. 요약문 화자 표기 스타일 분포")
    print("=" * 60)

    train['summary_style'] = train['summary'].apply(detect_speaker_style)
    dev['summary_style'] = dev['summary'].apply(detect_speaker_style)

    style_dist = {
        'train': train['summary_style'].value_counts().to_dict(),
        'dev': dev['summary_style'].value_counts().to_dict(),
    }
    report['summary_style_distribution'] = style_dist
    print("train:", style_dist['train'])
    print("dev:  ", style_dist['dev'])

    # ============ 9. Topic 분포 ============
    print("\n" + "=" * 60)
    print("9. Topic 분포 및 OOD 분석")
    print("=" * 60)

    if 'topic' in train.columns and 'topic' in dev.columns:
        train_topics = set(train['topic'].unique())
        dev_topics = set(dev['topic'].unique())

        topic_stats = {
            'train_unique_topics': len(train_topics),
            'dev_unique_topics': len(dev_topics),
            'dev_topics_in_train': len(dev_topics & train_topics),
            'dev_topics_not_in_train': len(dev_topics - train_topics),
            'dev_ood_ratio': len(dev_topics - train_topics) / len(dev_topics),
            'top_20_train_topics': train['topic'].value_counts().head(20).to_dict(),
        }
        report['topic_stats'] = topic_stats
        print(f"train topics: {topic_stats['train_unique_topics']} unique")
        print(f"dev topics:   {topic_stats['dev_unique_topics']} unique")
        print(f"dev ∩ train:  {topic_stats['dev_topics_in_train']}")
        print(f"dev OOD 비율: {topic_stats['dev_ood_ratio']:.1%}")
        print(f"\nTop 20 train topics:")
        for t, c in list(topic_stats['top_20_train_topics'].items())[:20]:
            print(f"  {c:4d}: {t}")

        if 'topic' not in test.columns:
            print("\n⚠️ test.csv에 topic 컬럼 없음 → test 추론 시 topic 활용 불가")
    else:
        print("topic 컬럼이 train/dev에 없습니다. Skip.")
        report['topic_stats'] = None

    # ============ 10. 압축률 분포 ============
    print("\n" + "=" * 60)
    print("10. 요약 압축률 (summary_len / dialogue_len)")
    print("=" * 60)

    train['compress_ratio'] = train['summary'].str.len() / train['dialogue'].str.len()
    compress_stats = {
        'mean': float(train['compress_ratio'].mean()),
        'p50': float(train['compress_ratio'].median()),
        'p95': float(train['compress_ratio'].quantile(0.95)),
    }
    report['compression_ratio'] = compress_stats
    print(f"mean={compress_stats['mean']:.3f}, p50={compress_stats['p50']:.3f}, "
          f"p95={compress_stats['p95']:.3f}")

    # ============ 결과 저장 ============
    report_path = os.path.join(output_dir, 'eda_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 60)
    print(f"✅ EDA 완료. 결과 저장: {report_path}")
    print("=" * 60)

    # 주요 발견 사항 요약
    print("\n📋 주요 발견 사항 체크리스트:")
    if has_unnamed:
        print("  [⚠️] sample_submission에 Unnamed: 0 컬럼 존재 → 제출 저장 시 반영 필요")
    if recommended['encoder_max_len'] > 512:
        print(f"  [⚠️] encoder_max_len을 {recommended['encoder_max_len']}로 상향 권장 (baseline: 512)")
    missing_tokens = [t for t, v in mask_dist.items() if v['train'] > 0]
    print(f"  [ℹ️] config에 등록해야 할 마스킹 토큰: {missing_tokens}")
    if report['topic_stats']:
        print(f"  [ℹ️] Topic 컬럼 존재 (OOD 비율 {report['topic_stats']['dev_ood_ratio']:.1%}) → aux task 고려")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='../../data/',
                        help='train.csv, dev.csv, test.csv, sample_submission.csv 있는 폴더')
    parser.add_argument('--output_dir', type=str, default='./eda_output/')
    parser.add_argument('--tokenizer_name', type=str, default=None,
                        help='정확한 토큰 길이 측정용 (예: digit82/kobart-summarization)')
    args = parser.parse_args()

    run_eda(args.data_path, args.output_dir, args.tokenizer_name)
