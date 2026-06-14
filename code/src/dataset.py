"""
Dataset 모듈 (v2)

v2 전략의 '5. 데이터 증강' 섹션을 구현합니다.
baseline의 DatasetForTrain/Val/Inference를 유지하면서 다음을 추가:
1. normalize_dialogue 전처리 통합
2. 노이즈 증강 (inject_noise) 옵션
3. MultiRefDataset: multi-reference 학습 지원
4. TopicConditionedDataset: topic aux task 지원
"""
import os
import random
from typing import List, Optional, Dict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing import normalize_dialogue, inject_noise


# =========================================================
# 기본 전처리 클래스 (baseline과 호환)
# =========================================================
class Preprocess:
    """
    baseline의 Preprocess와 동일 인터페이스 유지.
    추가로 normalize_dialogue 전처리를 내부에서 적용합니다.
    """

    def __init__(self, bos_token: str, eos_token: str,
                 apply_normalization: bool = True) -> None:
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.apply_normalization = apply_normalization

    @staticmethod
    def make_set_as_df(file_path: str, is_train: bool = True) -> pd.DataFrame:
        df = pd.read_csv(file_path)
        if is_train:
            # topic 컬럼이 있으면 같이 유지 (aux task용)
            cols = ['fname', 'dialogue', 'summary']
            if 'topic' in df.columns:
                cols.append('topic')
            return df[cols]
        return df[['fname', 'dialogue']]

    def make_input(self, dataset: pd.DataFrame, is_test: bool = False):
        # v2 추가: dialogue 정규화
        if self.apply_normalization:
            dataset = dataset.copy()
            dataset['dialogue'] = dataset['dialogue'].apply(normalize_dialogue)

        if is_test:
            encoder_input = dataset['dialogue']
            decoder_input = [self.bos_token] * len(dataset['dialogue'])
            return encoder_input.tolist(), list(decoder_input)

        encoder_input = dataset['dialogue']
        decoder_input = dataset['summary'].apply(
            lambda x: self.bos_token + str(x)
        )
        decoder_output = dataset['summary'].apply(
            lambda x: str(x) + self.eos_token
        )
        return (encoder_input.tolist(),
                decoder_input.tolist(),
                decoder_output.tolist())


# =========================================================
# baseline과 동일한 Dataset 클래스들 (호환성 유지)
# =========================================================
class DatasetForTrain(Dataset):
    def __init__(self, encoder_input, decoder_input, labels, length):
        self.encoder_input = encoder_input
        self.decoder_input = decoder_input
        self.labels = labels
        self.len = length

    def __getitem__(self, idx):
        item = {k: v[idx].clone().detach() for k, v in self.encoder_input.items()}
        item2 = {k: v[idx].clone().detach() for k, v in self.decoder_input.items()}
        item2['decoder_input_ids'] = item2.pop('input_ids')
        item2['decoder_attention_mask'] = item2.pop('attention_mask')
        item.update(item2)
        item['labels'] = self.labels['input_ids'][idx]
        return item

    def __len__(self):
        return self.len


class DatasetForVal(DatasetForTrain):
    pass


class DatasetForInference(Dataset):
    def __init__(self, encoder_input, test_id, length):
        self.encoder_input = encoder_input
        self.test_id = test_id
        self.len = length

    def __getitem__(self, idx):
        item = {k: v[idx].clone().detach() for k, v in self.encoder_input.items()}
        item['ID'] = self.test_id[idx]
        return item

    def __len__(self):
        return self.len


# =========================================================
# v2 신규: Multi-reference Dataset
# =========================================================
class MultiRefDataset(Dataset):
    """
    Multi-reference 학습용 Dataset.

    각 샘플은 여러 개의 reference summary를 가지며,
    __getitem__에서 랜덤으로 하나를 선택해 학습에 사용합니다.
    이는 평가의 multi-reference 구조와 맞추어 bias를 줄입니다.

    Args:
        dataframe: fname, dialogue, summary (+ ref_1, ref_2, ...) 컬럼 가진 DF
        tokenizer: HuggingFace tokenizer
        encoder_max_len: 입력 최대 길이
        decoder_max_len: 출력 최대 길이
        ref_columns: reference 컬럼 이름들 (기본: ['summary', 'ref_1', 'ref_2'])
        noise_prob: 노이즈 증강 확률 (0이면 비활성)
        strategy: 'random' (매 epoch 다른 ref) | 'first' (항상 summary만)
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer,
        encoder_max_len: int = 768,
        decoder_max_len: int = 128,
        ref_columns: Optional[List[str]] = None,
        noise_prob: float = 0.0,
        strategy: str = 'random',
        apply_normalization: bool = True,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.enc_max = encoder_max_len
        self.dec_max = decoder_max_len
        self.noise_prob = noise_prob
        self.strategy = strategy
        self.apply_normalization = apply_normalization

        # 사용 가능한 reference 컬럼 자동 탐지
        if ref_columns is None:
            ref_columns = ['summary']
            for col in ['ref_1', 'ref_2', 'ref_3']:
                if col in self.df.columns:
                    ref_columns.append(col)
        else:
            # 존재하는 컬럼만 사용
            ref_columns = [c for c in ref_columns if c in self.df.columns]
        self.ref_columns = ref_columns

        print(f"[MultiRefDataset] Using {len(self.ref_columns)} reference columns: {self.ref_columns}")
        print(f"[MultiRefDataset] Strategy: {strategy}, noise_prob: {noise_prob}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Dialogue 준비 (정규화 + 노이즈)
        dialogue = str(row['dialogue'])
        if self.apply_normalization:
            dialogue = normalize_dialogue(dialogue)
        if self.noise_prob > 0:
            dialogue = inject_noise(dialogue, prob=self.noise_prob)

        # Reference 선택
        if self.strategy == 'first':
            ref = str(row[self.ref_columns[0]])
        else:  # 'random'
            col = random.choice(self.ref_columns)
            ref = str(row[col])
            # NaN 방어: reference가 비어있으면 summary로 fallback
            if not ref or ref == 'nan':
                ref = str(row['summary'])

        # Tokenize encoder input
        enc = self.tokenizer(
            dialogue,
            max_length=self.enc_max,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_token_type_ids=False,
        )

        # Tokenize decoder input (bos + ref)
        dec_in = self.tokenizer(
            self.tokenizer.bos_token + ref,
            max_length=self.dec_max,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_token_type_ids=False,
        )

        # Tokenize labels (ref + eos)
        labels = self.tokenizer(
            ref + self.tokenizer.eos_token,
            max_length=self.dec_max,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_token_type_ids=False,
        )

        # Pad 토큰의 loss는 -100으로 마스킹
        labels_ids = labels['input_ids'].squeeze(0)
        labels_ids[labels_ids == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'decoder_input_ids': dec_in['input_ids'].squeeze(0),
            'decoder_attention_mask': dec_in['attention_mask'].squeeze(0),
            'labels': labels_ids,
        }


# =========================================================
# v2 신규: Topic-aware Dataset (aux task용)
# =========================================================
class TopicConditionedDataset(MultiRefDataset):
    """
    Topic auxiliary task용 Dataset.
    MultiRefDataset에 topic_label 추가.
    """

    def __init__(self, *args, topic_to_id: Optional[Dict[str, int]] = None,
                 other_topic_id: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.topic_to_id = topic_to_id or {}
        self.other_topic_id = other_topic_id

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        topic = self.df.iloc[idx].get('topic', None)
        topic_id = self.topic_to_id.get(topic, self.other_topic_id) \
                   if topic else self.other_topic_id
        item['topic_labels'] = torch.tensor(topic_id, dtype=torch.long)
        return item


def build_topic_vocab(train_df: pd.DataFrame, top_n: int = 100) -> Dict[str, int]:
    """
    학습 데이터에서 빈도 상위 N개 topic을 선택해 ID 부여.
    나머지는 'other' (ID=0)로 묶음.

    Returns:
        {topic_name: topic_id} 매핑
    """
    if 'topic' not in train_df.columns:
        return {}
    top_topics = train_df['topic'].value_counts().head(top_n).index.tolist()
    return {'<other>': 0, **{t: i + 1 for i, t in enumerate(top_topics)}}


# =========================================================
# 데이터 준비 헬퍼 (baseline main() 호환)
# =========================================================
def prepare_datasets_v2(config, tokenizer, use_multi_ref: bool = False):
    """
    학습용 train/val Dataset 준비.

    Returns:
        (train_dataset, val_dataset, topic_vocab)
    """
    data_path = config['general']['data_path']
    train_file = os.path.join(data_path, 'train.csv')
    val_file = os.path.join(data_path, 'dev.csv')

    val_df = pd.read_csv(val_file)

    # Multi-reference 파일 우선 로드
    if use_multi_ref:
        multiref_file = config.get('multi_ref', {}).get('multiref_file',
                                                        os.path.join(data_path, 'train_multiref.csv'))
        if os.path.exists(multiref_file):
            train_df = pd.read_csv(multiref_file)
            print(f"[Dataset] Loaded multi-ref train data: {len(train_df)} rows")
        else:
            print(f"[Dataset] multi-ref file not found ({multiref_file}), using original train.csv")
            train_df = pd.read_csv(train_file)
    else:
        train_df = pd.read_csv(train_file)

    # Topic vocab
    topic_vocab = None
    if config.get('topic_aux', {}).get('enabled', False):
        top_n = config['topic_aux'].get('num_top_topics', 100)
        topic_vocab = build_topic_vocab(train_df, top_n=top_n)
        print(f"[Dataset] Topic vocab size: {len(topic_vocab)}")

    enc_max = config['tokenizer']['encoder_max_len']
    dec_max = config['tokenizer']['decoder_max_len']
    noise_prob = config.get('multi_ref', {}).get('noise_prob', 0.0)
    strategy = config.get('multi_ref', {}).get('strategy', 'random')

    DS = TopicConditionedDataset if topic_vocab else MultiRefDataset
    kwargs = {}
    if topic_vocab:
        kwargs['topic_to_id'] = topic_vocab

    train_ds = DS(
        train_df, tokenizer,
        encoder_max_len=enc_max, decoder_max_len=dec_max,
        noise_prob=noise_prob, strategy=strategy if use_multi_ref else 'first',
        **kwargs
    )

    # Validation은 항상 'summary' 하나만 사용 (reproducibility)
    val_ds = DS(
        val_df, tokenizer,
        encoder_max_len=enc_max, decoder_max_len=dec_max,
        noise_prob=0.0, strategy='first',
        **kwargs
    )

    return train_ds, val_ds, topic_vocab


# ============ Self-test ============
if __name__ == "__main__":
    # 간단한 테스트 (실제 tokenizer 필요)
    print("Dataset module loaded.")
    print(f"Available classes:")
    print(f"  - Preprocess (baseline 호환)")
    print(f"  - DatasetForTrain/Val/Inference (baseline 호환)")
    print(f"  - MultiRefDataset (v2 신규)")
    print(f"  - TopicConditionedDataset (v2 신규)")
    print(f"Helpers:")
    print(f"  - build_topic_vocab()")
    print(f"  - prepare_datasets_v2()")
