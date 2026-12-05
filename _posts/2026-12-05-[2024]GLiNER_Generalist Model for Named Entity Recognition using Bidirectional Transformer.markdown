---
layout: post
title:  "[2024]GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer"
date:   2026-12-05 04:59:04 -0000
categories: study
---


{% highlight ruby %}

한줄 요약:

GLiNER는 개체명 인식(NER)을 텍스트 생성이 아닌
개체 유형과 텍스트 Span 간의 임베딩 매칭 문제로 정의한
경량 양방향 Transformer 모델이다.

---


GLiNER is a lightweight bidirectional Transformer model
that reformulates named entity recognition as an embedding
matching problem between entity types and textual spans
rather than a text generation task.

---

짧은 요약(Abstract) :

기존 NER 모델은 사전에 정의된 개체 유형에 제한되며,
LLM 기반 모델은 유연하지만 높은 연산 비용과
순차적 토큰 생성으로 인한 비효율성이 존재한다.

본 논문에서는 양방향 Transformer를 활용하여
임의의 개체 유형을 추출할 수 있는 GLiNER를 제안한다.

GLiNER는 개체 유형과 텍스트 Span을 동일한 잠재 공간에
임베딩하고, 두 표현 사이의 매칭 점수를 계산한다.

약 300M 파라미터를 가진 GLiNER-L은 여러 Zero-shot
NER 벤치마크에서 ChatGPT 및 기존 LLM 기반 NER 모델보다
높은 평균 성능을 달성하였다.

---



Traditional NER models are restricted to predefined entity
types, while LLM-based approaches offer greater flexibility
but suffer from high computational costs and sequential
token generation.

This paper introduces GLiNER, a compact bidirectional
Transformer model capable of extracting arbitrary entity types.

GLiNER projects entity types and textual spans into a shared
latent space and computes matching scores between them.

With approximately 300M parameters, GLiNER-L achieves
higher average performance than ChatGPT and several
LLM-based NER models across zero-shot benchmarks.

---

- Useful sentences :

  (Paraphrased academic expressions)

  - We formulate open NER as a matching problem
    rather than a generation task.

    Open NER을 생성 문제가 아닌 매칭 문제로 정의한다.

  - Entity types and textual spans are embedded
    into a shared latent space.

    개체 유형과 텍스트 구간을 동일한 잠재 공간에 임베딩한다.

  - Bidirectional context enables richer representations.

    양방향 문맥은 더욱 풍부한 표현 학습을 가능하게 한다.

  - The proposed architecture offers a computationally
    efficient alternative to autoregressive models.

    제안된 구조는 자기회귀 모델의 연산 효율적인 대안을 제공한다.

  - Pretraining is particularly beneficial when
    supervised training data is limited.

    사전 학습은 지도학습 데이터가 부족할 때 특히 효과적이다.

{% endhighlight %}

<br/>

[Paper link](https://aclanthology.org/2024.naacl-long.300/)

[GitHub link](https://github.com/urchade/GLiNER)

[Dataset link](https://huggingface.co/datasets/Universal-NER/Pile-NER-type)

~~Lecture link~~

<br/>

# 단어정리

| Vocabulary | Korean Meaning | English Definition |
|---|---|---|
| Named Entity Recognition (NER) | 개체명 인식 | Identifying and classifying entities in text |
| Open NER | 개방형 개체명 인식 | Recognizing entities of arbitrary types |
| Arbitrary | 임의의 | Not restricted to a predefined set |
| Bidirectional | 양방향의 | Processing context in both directions |
| Autoregressive | 자기회귀적 | Generating tokens based on previous tokens |
| Span | 연속적인 텍스트 구간 | A contiguous sequence of words |
| Latent Space | 잠재 공간 | A space of learned representations |
| Contextualized Representation | 문맥화된 표현 | A representation conditioned on surrounding context |
| Delimiter | 구분자 | A token separating different input segments |
| Compatibility | 적합성 | The degree of matching between representations |
| Concatenation | 연결 | Combining multiple vectors into a single vector |
| Backbone | 기반 모델 | The underlying neural network architecture |
| Zero-shot | 대상 데이터 추가 학습 없는 예측 | Prediction without target-specific training |
| Out-of-domain | 학습 외 도메인 | A domain outside the training distribution |
| Negative Sampling | 음성 샘플링 | Sampling incorrect or absent entity types |
| Greedy Decoding | 탐욕적 디코딩 | Selecting the highest-scoring candidate iteratively |
| Nested Entity | 중첩 개체 | An entity contained within another entity |
| Discontinuous Entity | 불연속 개체 | An entity consisting of non-contiguous spans |
| Ablation Study | 구성 요소 제거 실험 | Evaluating the contribution of individual components |
| Robustness | 강건성 | The ability to maintain performance under varying conditions |
| Versatility | 범용성 | The ability to adapt to diverse tasks or domains |
| Positive Transfer | 긍정적 전이 | Performance improvement through previously learned knowledge |
| Resource-constrained | 자원이 제한된 | Having limited computational resources |
| Colloquial | 구어체의 | Characteristic of informal language |

<br/>

# Methodology



### 1. Motivation

기존 NER 모델과 LLM 기반 NER 모델은 다음과 같은 한계를 가진다.

**Traditional NER**

- 사전에 정의된 Entity Type만 추출할 수 있다.
- 새로운 Entity Type을 추가할 경우 추가 학습이 필요할 수 있다.
- 다양한 도메인에 대한 일반화가 어렵다.

**LLM-based NER**

- 자연어 Instruction을 통해 임의의 Entity Type을 추출할 수 있다.
- 수십억 개의 파라미터로 인해 높은 연산 비용이 발생한다.
- Autoregressive Generation 방식으로 인해 순차적인 추론을 수행한다.

GLiNER는 이러한 문제를 해결하기 위해 NER을 Generation
Problem이 아닌 Embedding Matching Problem으로 정의한다.

### 2. Model Architecture

GLiNER는 다음 세 가지 주요 모듈로 구성된다.

1. Pretrained Textual Encoder
2. Entity Representation Module
3. Span Representation Module

Entity Type과 Input Text를 하나의 양방향 Transformer에
입력하여 각각의 문맥화된 표현을 계산한다.

이후 Entity Type Embedding과 Span Embedding 사이의
유사도를 계산하여 개체를 추출한다.

### 3. Input Format

Entity Type Prompt와 Input Text를 하나의 시퀀스로 연결한다.

```text
[ENT] Person
[ENT] Organization
[ENT] Location
[SEP]
Alain Farley works at McGill University
```

- `[ENT]`: 각 Entity Type을 나타내는 학습 가능한 특수 토큰
- `[SEP]`: Entity Type과 Input Text를 분리하는 토큰

양방향 Attention을 사용하기 때문에 Entity Type과
Input Text가 서로의 문맥 정보를 참조할 수 있다.

### 4. Entity Type Representation

Encoder에서 출력된 `[ENT]` 토큰의 Representation을
2-layer Feed Forward Network에 입력한다.

$$
q_t = mathrm{FFN}_{entity}(p_t)
$$

- $p_t$: 초기 Entity Type Representation
- $q_t$: 최종 Entity Type Embedding
- $t$: Entity Type의 인덱스

개체 유형을 고정된 Class ID가 아닌 자연어 표현으로
처리하기 때문에 새로운 개체 유형을 입력할 수 있다.

### 5. Span Representation

텍스트에서 시작 위치 $i$와 끝 위치 $j$를 가지는
Span의 Representation을 계산한다.

$$
S_{ij} = mathrm{FFN}_{span}(h_i oplus h_j)
$$

- $h_i$: Span의 시작 단어 Embedding
- $h_j$: Span의 끝 단어 Embedding
- $oplus$: Concatenation
- $S_{ij}$: 최종 Span Embedding

논문에서는 최대 Span 길이를 12개 단어로 제한한다.

$$
K = 12
$$

이를 통해 후보 Span의 개수를 입력 길이 $N$에 대해
$O(NK)$로 제한할 수 있다.

### 6. Entity Type and Span Matching

Entity Type Embedding과 Span Embedding의 내적을
계산한 후 Sigmoid 함수를 적용한다.

$$
phi(i,j,t) = sigma(S_{ij}^{T}q_t)
$$

- $sigma$: Sigmoid Activation Function
- $phi(i,j,t)$: Span $(i,j)$가 Type $t$에 해당하는 점수

$$
0 leq phi(i,j,t) leq 1
$$

예를 들어 "Alain Farley"라는 Span과 "Person"이라는
Entity Type 사이의 점수가 높다면 Person으로 분류한다.

### 7. Training Objective

Binary Cross-Entropy Loss를 사용한다.

$$
mathcal{L}_{BCE}
=
-sum_{s in S times T}
left[
y_slogphi(s)
+
(1-y_s)log(1-phi(s))
right]
$$

- $S$: 후보 Span 집합
- $T$: Entity Type 집합
- $s$: Span-Type Pair
- $y_s$: 정답 Pair 여부

정답 Span-Type Pair의 Matching Score는 증가시키고,
잘못된 Pair의 Matching Score는 감소시키도록 학습한다.

### 8. Training Dataset

UniversalNER에서 공개한 Pile-NER 데이터셋을 사용한다.

데이터 생성 과정:

1. The Pile에서 50,000개의 텍스트를 샘플링한다.
2. ChatGPT를 사용하여 개체 및 개체 유형을 추출한다.
3. 잘못된 출력을 제거한다.
4. 다양한 도메인과 개체 유형으로 학습 데이터를 구성한다.

| Property | Value |
|---|---:|
| Text passages | 44,889 |
| Entity spans | Approximately 240K |
| Distinct entity types | Approximately 13K |
| Training language | English |

### 9. Negative Entity Sampling

Pile-NER는 텍스트에 실제로 존재하는 Entity Type을
중심으로 구성되어 있다.

그러나 실제 추론 환경에서는 사용자가 지정한 Entity Type이
텍스트에 존재하지 않을 수 있다.

이를 해결하기 위해 동일한 Batch 내 다른 학습 예시에서
Entity Type을 샘플링하여 Negative Type으로 사용한다.

예를 들어 다음 문장이 주어졌다고 가정한다.

```text
Steve Jobs founded Apple.
```

Positive Entity Types:

- Person
- Organization

Negative Entity Types:

- Disease
- Chemical
- Location

이를 통해 모델의 False Positive를 줄이고
일반화 성능을 향상시킨다.

### 10. Entity Type Dropping

학습 과정에서 일부 Entity Type을 무작위로 제거하고
Entity Type의 입력 순서를 변경한다.

이를 통해 모델은 다양한 개수와 순서의 Entity Type에
유연하게 대응할 수 있다.

학습 시 문장당 최대 Entity Type 개수는 25개이다.

### 11. Decoding Algorithm

Matching Score가 0.5를 초과하는 Span-Type Pair를
후보로 선택한다.

$$
phi(i,j,t) > 0.5
$$

이후 Greedy Span Selection을 수행한다.

- Flat NER: 서로 겹치지 않는 Span만 선택한다.
- Nested NER: 다른 Span 내부에 완전히 포함되는 Span을 허용한다.
- 부분적으로 겹치는 Span은 허용하지 않는다.

Priority Queue를 사용한 Decoding의 시간 복잡도는
후보 수 $n$에 대해 $O(nlog n)$이다.

### 12. Hyperparameters

| Hyperparameter | Value |
|---|---|
| Backbone | DeBERTa-v3 |
| Optimizer | AdamW |
| Pretrained layers LR | 1e-5 |
| Non-pretrained layers LR | 5e-5 |
| Maximum training steps | 30,000 |
| Warmup ratio | 10% |
| Scheduler | Cosine decay |
| Non-pretrained layer dimension | 768 |
| Dropout | 0.4 |
| Maximum span width | 12 |
| Maximum entity types | 25 |
| GPU | A100 80GB |
| GLiNER-L training time | 5 hours |

---



### 1. Motivation

Traditional NER and LLM-based NER approaches have
several limitations.

**Traditional NER**

- Restricted to predefined entity types.
- Additional training may be required for new entity types.
- Limited generalization across different domains.

**LLM-based NER**

- Supports arbitrary entity types through natural language instructions.
- Requires substantial computational resources.
- Performs sequential inference due to autoregressive generation.

GLiNER addresses these limitations by reformulating NER
as an embedding matching problem rather than a generation task.

### 2. Model Architecture

GLiNER consists of three main components:

1. Pretrained Textual Encoder
2. Entity Representation Module
3. Span Representation Module

Entity types and input text are jointly encoded by a
bidirectional Transformer.

The model extracts entities by computing matching scores
between entity type embeddings and span embeddings.

### 3. Input Format

Entity type prompts and input text are concatenated
into a unified sequence.

```text
[ENT] Person
[ENT] Organization
[ENT] Location
[SEP]
Alain Farley works at McGill University
```

- `[ENT]`: A learnable special token representing each entity type.
- `[SEP]`: A delimiter separating entity types from the input text.

Bidirectional attention enables interactions between
entity type prompts and input text.

### 4. Entity Type Representation

The representation of each `[ENT]` token is passed
through a two-layer Feed Forward Network.

$$
q_t = mathrm{FFN}_{entity}(p_t)
$$

- $p_t$: Initial entity type representation
- $q_t$: Final entity type embedding
- $t$: Entity type index

Instead of treating entity types as fixed class IDs,
GLiNER represents them as natural language expressions,
allowing new entity types to be provided during inference.

### 5. Span Representation

A span starting at position $i$ and ending at position $j$
is represented as follows:

$$
S_{ij} = mathrm{FFN}_{span}(h_i oplus h_j)
$$

- $h_i$: Starting word embedding
- $h_j$: Ending word embedding
- $oplus$: Concatenation
- $S_{ij}$: Final span embedding

The maximum span width is limited to 12 words.

$$
K = 12
$$

This constraint limits the number of candidate spans
to $O(NK)$ with respect to the input length $N$.

### 6. Entity Type and Span Matching

The matching score is computed using a dot product
followed by a sigmoid activation function.

$$
phi(i,j,t) = sigma(S_{ij}^{T}q_t)
$$

- $sigma$: Sigmoid activation function
- $phi(i,j,t)$: Matching score between span $(i,j)$ and type $t$

$$
0 leq phi(i,j,t) leq 1
$$

For example, if the span "Alain Farley" has a high matching
score with the entity type "Person", it is classified
as a person entity.

### 7. Training Objective

The model is trained using Binary Cross-Entropy Loss.

$$
mathcal{L}_{BCE}
=
-sum_{s in S times T}
left[
y_slogphi(s)
+
(1-y_s)log(1-phi(s))
right]
$$

- $S$: Set of candidate spans
- $T$: Set of entity types
- $s$: Span-type pair
- $y_s$: Binary ground-truth label

The objective increases matching scores for positive
span-type pairs and decreases scores for negative pairs.

### 8. Training Dataset

GLiNER is trained on Pile-NER, a dataset released
by UniversalNER.

Dataset construction process:

1. Sample 50,000 passages from The Pile.
2. Extract entities and their types using ChatGPT.
3. Filter invalid outputs.
4. Construct a dataset covering diverse domains and entity types.

| Property | Value |
|---|---:|
| Text passages | 44,889 |
| Entity spans | Approximately 240K |
| Distinct entity types | Approximately 13K |
| Training language | English |

### 9. Negative Entity Sampling

The original Pile-NER dataset primarily contains
entity types that are present in the input text.

However, during inference, users may specify entity types
that do not appear in the text.

To address this issue, GLiNER samples negative entity types
from other training examples within the same batch.

For example:

```text
Steve Jobs founded Apple.
```

Positive Entity Types:

- Person
- Organization

Negative Entity Types:

- Disease
- Chemical
- Location

This strategy reduces false positive predictions and
improves generalization.

### 10. Entity Type Dropping

During training, the model randomly removes some entity
types and shuffles their order.

This regularization strategy improves adaptability to
different numbers and combinations of entity type prompts.

The maximum number of entity types per sentence
is limited to 25 during training.

### 11. Decoding Algorithm

Span-type pairs with matching scores greater than 0.5
are considered candidate entities.

$$
phi(i,j,t) > 0.5
$$

The model then applies greedy span selection.

- Flat NER: Selects non-overlapping spans.
- Nested NER: Allows spans fully contained within other spans.
- Partially overlapping spans are not permitted.

Using a priority queue, decoding has a time complexity
of $O(nlog n)$ for $n$ candidates.

### 12. Hyperparameters

| Hyperparameter | Value |
|---|---|
| Backbone | DeBERTa-v3 |
| Optimizer | AdamW |
| Pretrained layers LR | 1e-5 |
| Non-pretrained layers LR | 5e-5 |
| Maximum training steps | 30,000 |
| Warmup ratio | 10% |
| Scheduler | Cosine decay |
| Non-pretrained layer dimension | 768 |
| Dropout | 0.4 |
| Maximum span width | 12 |
| Maximum entity types | 25 |
| GPU | A100 80GB |
| GLiNER-L training time | 5 hours |

<br/>

# Results



### 1. Model Size

| Model | Parameters |
|---|---:|
| GLiNER-S | 50M |
| GLiNER-M | 90M |
| GLiNER-L | 300M |

### 2. Zero-shot Out-of-Domain NER

논문 Table 1에서는 7개의 OOD NER 데이터셋을 사용하여
Zero-shot 일반화 성능을 평가한다.

평가 지표는 개체의 경계와 유형이 모두 일치해야 하는
Exact Match F1-score이다.

| Model | Parameters | Average F1 |
|---|---:|---:|
| Vicuna-7B | 7B | 13.0 |
| Vicuna-13B | 13B | 17.5 |
| USM | 300M | 37.8 |
| ChatGPT | - | 47.5 |
| InstructUIE | 11B | 47.2 |
| UniNER-7B | 7B | 53.7 |
| UniNER-13B | 13B | 55.6 |
| GoLLIE | 7B | 58.0 |
| GLiNER-S | 50M | 52.7 |
| GLiNER-M | 90M | 55.4 |
| GLiNER-L | 300M | **60.9** |

주요 결과:

- GLiNER-L은 ChatGPT보다 13.4 F1 points 높다.
- GLiNER-L은 GoLLIE보다 2.9 F1 points 높다.
- GLiNER-M은 UniNER-13B보다 약 144배 작은 모델이지만
  유사한 성능을 달성하였다.
- 50M 파라미터의 GLiNER-S도 ChatGPT보다 높은 성능을 보였다.

### 3. Zero-shot Evaluation on 20 NER Datasets

논문 Table 2의 결과이다.

| Model | Average F1 |
|---|---:|
| ChatGPT | 36.5 |
| UniNER-7B | 45.7 |
| GLiNER-L | **47.8** |

GLiNER-L은 20개의 데이터셋 중 13개에서
비교 대상 모델 가운데 가장 높은 성능을 달성하였다.

다만 Twitter와 같은 비정형적인 소셜 미디어
데이터에서는 UniNER보다 낮은 성능을 보였다.

### 4. Multilingual Zero-shot Evaluation

논문 Table 3에서는 MultiCoNER 데이터셋을 활용하여
다국어 일반화 성능을 평가하였다.

| Language | ChatGPT | GLiNER-En | GLiNER-Multi |
|---|---:|---:|---:|
| German | 37.1 | 35.6 | 39.5 |
| English | 37.2 | 42.4 | 41.7 |
| Spanish | 34.7 | 38.7 | 42.1 |
| Dutch | 35.7 | 35.6 | 38.9 |
| Bengali | 23.3 | 0.89 | 25.9 |
| Persian | 25.9 | 14.9 | 30.2 |
| Hindi | 27.3 | 11.3 | 27.8 |
| Korean | 30.0 | 20.5 | 28.7 |
| Russian | 27.4 | 30.3 | 33.3 |
| Turkish | 31.9 | 22.0 | 30.0 |
| Chinese | 18.8 | 6.59 | 24.3 |
| Average | 29.9 | 23.6 | **32.9** |

GLiNER-Multi는 영어로 구성된 Pile-NER 데이터만으로
NER 학습을 수행했음에도 불구하고 비영어권 언어
10개 중 8개에서 ChatGPT보다 높은 성능을 달성하였다.

다만 한국어와 터키어에서는 ChatGPT보다 낮은 성능을 보였다.

### 5. In-domain Supervised Fine-tuning

논문 Table 4의 결과이다.

| Model | Pile-NER Pretraining | Average F1 |
|---|---|---:|
| InstructUIE | No | 81.2 |
| UniNER-7B | Yes | **84.8** |
| GLiNER-L | Yes | 82.9 |
| GLiNER-L | No | 82.1 |

Pile-NER 사전 학습은 GLiNER의 성능 향상에 기여하였다.

GLiNER는 InstructUIE보다 훨씬 작은 모델이지만
더 높은 평균 성능을 달성하였다.

다만 지도학습 환경에서는 UniNER-7B가
GLiNER보다 높은 성능을 기록하였다.

### 6. Ablation Study

**Negative Entity Sampling**

| Negative Ratio | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0% | 49.3 | 58.1 | 53.3 |
| 50% | 62.3 | 59.7 | **60.9** |
| 75% | 61.1 | 56.5 | 58.6 |

50%의 Negative Sampling 비율에서 가장 높은
F1-score를 달성하였다.

**Entity Type Dropping**

| Configuration | F1 |
|---|---:|
| Full Model | **60.9** |
| Without Entity Dropping | 59.5 |
| Without Negative Sampling | 53.3 |
| Without Both | 52.3 |

Negative Sampling을 제거했을 때 성능 감소 폭이
더 크다는 점을 확인할 수 있다.

### 7. Backbone Comparison

Figure 4에서는 다음 Backbone을 비교한다.

- BERT
- RoBERTa
- ALBERT
- ELECTRA
- DeBERTa-v3

DeBERTa-v3가 두 Zero-shot 벤치마크에서
가장 높은 성능을 달성하였다.

### 8. Effect of Pretraining

Figure 5에서는 학습 데이터 크기에 따른
Pile-NER 사전 학습의 효과를 분석한다.

| Samples per Dataset | F1 Improvement |
|---|---:|
| 100 | +5.6 |
| 500 | +1.6 |
| 1,000 | +1.3 |
| 5,000 | +1.2 |
| 10,000 | +0.6 |

학습 데이터가 부족할수록 Pile-NER 사전 학습의
효과가 크게 나타났다.

---



### 1. Model Size

| Model | Parameters |
|---|---:|
| GLiNER-S | 50M |
| GLiNER-M | 90M |
| GLiNER-L | 300M |

### 2. Zero-shot Out-of-Domain NER

Table 1 evaluates zero-shot generalization across
seven out-of-domain NER datasets.

The evaluation metric is exact-match F1-score,
requiring both entity boundaries and types to match.

| Model | Parameters | Average F1 |
|---|---:|---:|
| Vicuna-7B | 7B | 13.0 |
| Vicuna-13B | 13B | 17.5 |
| USM | 300M | 37.8 |
| ChatGPT | - | 47.5 |
| InstructUIE | 11B | 47.2 |
| UniNER-7B | 7B | 53.7 |
| UniNER-13B | 13B | 55.6 |
| GoLLIE | 7B | 58.0 |
| GLiNER-S | 50M | 52.7 |
| GLiNER-M | 90M | 55.4 |
| GLiNER-L | 300M | **60.9** |

Key findings:

- GLiNER-L outperforms ChatGPT by 13.4 F1 points.
- GLiNER-L outperforms GoLLIE by 2.9 F1 points.
- GLiNER-M achieves comparable performance to UniNER-13B
  despite being approximately 144 times smaller.
- Even GLiNER-S, with only 50M parameters, outperforms ChatGPT.

### 3. Zero-shot Evaluation on 20 NER Datasets

The results are reported in Table 2.

| Model | Average F1 |
|---|---:|
| ChatGPT | 36.5 |
| UniNER-7B | 45.7 |
| GLiNER-L | **47.8** |

GLiNER-L achieves the highest performance among the
compared models on 13 out of 20 datasets.

However, it underperforms UniNER on informal and
noisy social media datasets, such as Twitter-based NER.

### 4. Multilingual Zero-shot Evaluation

Table 3 evaluates multilingual generalization
using the MultiCoNER dataset.

| Language | ChatGPT | GLiNER-En | GLiNER-Multi |
|---|---:|---:|---:|
| German | 37.1 | 35.6 | 39.5 |
| English | 37.2 | 42.4 | 41.7 |
| Spanish | 34.7 | 38.7 | 42.1 |
| Dutch | 35.7 | 35.6 | 38.9 |
| Bengali | 23.3 | 0.89 | 25.9 |
| Persian | 25.9 | 14.9 | 30.2 |
| Hindi | 27.3 | 11.3 | 27.8 |
| Korean | 30.0 | 20.5 | 28.7 |
| Russian | 27.4 | 30.3 | 33.3 |
| Turkish | 31.9 | 22.0 | 30.0 |
| Chinese | 18.8 | 6.59 | 24.3 |
| Average | 29.9 | 23.6 | **32.9** |

Despite being trained for NER on English-only Pile-NER data,
GLiNER-Multi outperforms ChatGPT in 8 out of 10
non-English languages.

However, it underperforms ChatGPT in Korean and Turkish.

### 5. In-domain Supervised Fine-tuning

The results are reported in Table 4.

| Model | Pile-NER Pretraining | Average F1 |
|---|---|---:|
| InstructUIE | No | 81.2 |
| UniNER-7B | Yes | **84.8** |
| GLiNER-L | Yes | 82.9 |
| GLiNER-L | No | 82.1 |

Pretraining on Pile-NER improves the performance of GLiNER.

Despite its substantially smaller model size,
GLiNER achieves higher average performance than InstructUIE.

However, UniNER-7B achieves better performance
in the supervised setting.

### 6. Ablation Study

**Negative Entity Sampling**

| Negative Ratio | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0% | 49.3 | 58.1 | 53.3 |
| 50% | 62.3 | 59.7 | **60.9** |
| 75% | 61.1 | 56.5 | 58.6 |

A negative sampling ratio of 50% achieves
the highest F1-score.

**Entity Type Dropping**

| Configuration | F1 |
|---|---:|
| Full Model | **60.9** |
| Without Entity Dropping | 59.5 |
| Without Negative Sampling | 53.3 |
| Without Both | 52.3 |

Removing negative sampling causes a larger
performance degradation than removing entity type dropping.

### 7. Backbone Comparison

Figure 4 compares the following pretrained backbones:

- BERT
- RoBERTa
- ALBERT
- ELECTRA
- DeBERTa-v3

DeBERTa-v3 achieves the highest performance
across both zero-shot benchmarks.

### 8. Effect of Pretraining

Figure 5 investigates the effectiveness of Pile-NER
pretraining across different training dataset sizes.

| Samples per Dataset | F1 Improvement |
|---|---:|
| 100 | +5.6 |
| 500 | +1.6 |
| 1,000 | +1.3 |
| 5,000 | +1.2 |
| 10,000 | +0.6 |

The benefits of Pile-NER pretraining become more
pronounced when supervised training data is limited.

<br/>

# 예제



### 1. Basic Example

다음 문장에서 인물, 기관, 날짜를 추출한다.

```text
Bill Gates founded Microsoft on April 4, 1975.
```

사용자가 원하는 Entity Type을 직접 지정할 수 있으며,
새로운 유형을 추출하기 위해 반드시 모델을
재학습할 필요는 없다.

| Entity | Entity Type |
|---|---|
| Bill Gates | Person |
| Microsoft | Organization |
| April 4, 1975 | Date |

### 2. Python Implementation

논문 Figure 1에 제시된 사용 예제이다.

```bash
pip install gliner
```

```python
from gliner import GLiNER

model = GLiNER.from_pretrained(
    "urchade/gliner_base"
)

text = "Bill Gates founded Microsoft on April 4, 1975."

labels = ["person", "organization", "date"]

entities = model.predict_entities(text, labels)

for entity in entities:
    print(entity["text"], "=>", entity["label"])
```

Expected Output:

```text
Bill Gates => person
Microsoft => organization
April 4, 1975 => date
```

### 3. Domain-specific Example

다음은 의료 도메인에 적용한 추가적인 응용 예제이다.

```python
text = """
Metformin is commonly used to treat type 2 diabetes.
"""

labels = [
    "drug",
    "disease",
    "symptom",
    "treatment"
]

entities = model.predict_entities(text, labels)

for entity in entities:
    print(entity["text"], "=>", entity["label"])
```

Illustrative Expected Output:

```text
Metformin => drug
type 2 diabetes => disease
```

위 의료 예제는 논문의 실제 실험 결과가 아닌
GLiNER의 활용 가능성을 보여주기 위한 예시이다.

---



### 1. Basic Example

The objective is to extract persons, organizations,
and dates from the following sentence.

```text
Bill Gates founded Microsoft on April 4, 1975.
```

Users can specify arbitrary entity types without
necessarily retraining the model.

| Entity | Entity Type |
|---|---|
| Bill Gates | Person |
| Microsoft | Organization |
| April 4, 1975 | Date |

### 2. Python Implementation

The following example is based on Figure 1 of the paper.

```bash
pip install gliner
```

```python
from gliner import GLiNER

model = GLiNER.from_pretrained(
    "urchade/gliner_base"
)

text = "Bill Gates founded Microsoft on April 4, 1975."

labels = ["person", "organization", "date"]

entities = model.predict_entities(text, labels)

for entity in entities:
    print(entity["text"], "=>", entity["label"])
```

Expected Output:

```text
Bill Gates => person
Microsoft => organization
April 4, 1975 => date
```

### 3. Domain-specific Example

The following example illustrates a potential
application in the medical domain.

```python
text = """
Metformin is commonly used to treat type 2 diabetes.
"""

labels = [
    "drug",
    "disease",
    "symptom",
    "treatment"
]

entities = model.predict_entities(text, labels)

for entity in entities:
    print(entity["text"], "=>", entity["label"])
```

Illustrative Expected Output:

```text
Metformin => drug
type 2 diabetes => disease
```

This medical example is illustrative rather than
an experimentally verified result from the original paper.

<br/>

# 요약



### Problem

- 기존 NER 모델은 고정된 Entity Type에 제한된다.
- LLM 기반 NER은 높은 연산 비용을 요구한다.
- Autoregressive 모델은 순차적으로 토큰을 생성한다.

### Proposed Method

- Bidirectional Transformer Encoder
- Natural Language Entity Type Prompt
- Entity Type Representation
- Span Representation
- Dot Product and Sigmoid Matching
- Binary Cross-Entropy Loss
- Greedy Span Decoding

### Main Contributions

1. Open NER을 텍스트 생성이 아닌 매칭 문제로 재정의하였다.
2. 경량 모델을 활용하여 높은 Zero-shot NER 성능을 달성하였다.
3. 새로운 Entity Type에 유연하게 대응할 수 있는 구조를 제안하였다.
4. 영어 NER 학습 데이터를 활용한 다국어 전이 가능성을 보여주었다.
5. Negative Sampling과 Entity Type Dropping의 효과를 검증하였다.

### Limitations

논문에서 명시한 한계:

- Discontinuous Entity를 추출할 수 없다.
- Exact Match 기반 평가가 부분 일치나 문맥적 의미를
  충분히 반영하지 못한다.

모델 구조와 실험 결과에서 확인할 수 있는 추가적인 한계:

- 최대 Span 길이가 12개 단어로 제한된다.
- 일부 비영어권 언어에서 상대적으로 낮은 성능을 보인다.
- 비정형적인 소셜 미디어 텍스트에서 성능이 저하될 수 있다.
- 모든 평가 환경에서 대규모 LLM보다 우수한 것은 아니다.

### Conclusion

GLiNER는 기존 Encoder 기반 NER의 연산 효율성과
LLM 기반 NER의 유연성을 결합한 모델이다.

정보 추출 작업에서 반드시 대규모 Generative LLM이
필요한 것은 아니며, 작업에 특화된 경량 아키텍처가
효과적인 대안이 될 수 있음을 보여준다.

---



### Problem

- Traditional NER models are restricted to fixed entity types.
- LLM-based NER requires substantial computational resources.
- Autoregressive models generate tokens sequentially.

### Proposed Method

- Bidirectional Transformer Encoder
- Natural Language Entity Type Prompt
- Entity Type Representation
- Span Representation
- Dot Product and Sigmoid Matching
- Binary Cross-Entropy Loss
- Greedy Span Decoding

### Main Contributions

1. Reformulates open NER as a matching problem rather than text generation.
2. Achieves strong zero-shot NER performance with compact models.
3. Introduces an architecture that supports arbitrary entity types.
4. Demonstrates multilingual transfer from English NER training data.
5. Validates the effectiveness of negative sampling and entity type dropping.

### Limitations

Limitations explicitly discussed in the paper:

- The model cannot extract discontinuous entities.
- Exact-match evaluation does not fully capture partial matches
  or context-sensitive interpretations.

Additional limitations observed from the architecture
and experimental results:

- The maximum span width is restricted to 12 words.
- Performance varies across non-English languages.
- The model may struggle with informal social media text.
- GLiNER does not outperform larger LLMs in every evaluation setting.

### Conclusion

GLiNER combines the computational efficiency of traditional
encoder-based NER with the flexibility of LLM-based NER.

The results demonstrate that information extraction
does not necessarily require large generative language models.

Compact, task-specific architectures can provide
an effective alternative to substantially larger models.

<br/>

# 기타(다이어그램, Figures, Tables, Appendix, 인사이트)

## 1. Architecture Diagram

```mermaid
flowchart TD
    A[Entity Type Prompts] --> C[Combined Input]
    B[Input Text] --> C

    C --> D[Bidirectional Transformer]

    D --> E[Entity Type Representation]
    D --> F[Word Representation]

    E --> G[Entity FFN]
    F --> H[Span FFN]

    G --> I[Entity Type Embeddings]
    H --> J[Span Embeddings]

    I --> K[Dot Product + Sigmoid]
    J --> K

    K --> L[Span-Type Matching Matrix]
    L --> M[Greedy Decoding]
    M --> N[Named Entities]
```

## 2. Figures

| Figure | Korean | English |
|---|---|---|
| Figure 1 | GLiNER 사용 예제 | GLiNER usage example |
| Figure 2 | 전체 모델 아키텍처 | Overall model architecture |
| Figure 3 | Pile-NER 생성을 위한 ChatGPT Prompt | ChatGPT prompt for constructing Pile-NER |
| Figure 4 | 다양한 Backbone의 성능 비교 | Performance comparison across different backbones |
| Figure 5 | 데이터 크기에 따른 사전 학습 효과 | Effect of pretraining across different dataset sizes |
| Figure 6 | Entity Type Dropping 및 Negative Sampling 효과 | Effect of entity type dropping and negative sampling |

## 3. Tables

| Table | Korean | English |
|---|---|---|
| Table 1 | OOD Zero-shot NER 성능 | Zero-shot out-of-domain NER performance |
| Table 2 | 20개 NER 데이터셋 평가 | Evaluation across 20 NER datasets |
| Table 3 | 다국어 Zero-shot 성능 | Multilingual zero-shot performance |
| Table 4 | In-domain 지도학습 결과 | In-domain supervised fine-tuning results |
| Table 5 | Negative Sampling 비율 비교 | Effect of negative entity sampling ratios |

## 4. Insights

#

#### Insight 1. Extraction rather than Generation

NER은 새로운 텍스트를 생성하는 작업이라기보다
입력 텍스트에서 필요한 정보를 선택하는 작업이다.

따라서 Generation 대신 Matching 방식으로 문제를
재정의하면 보다 효율적인 아키텍처를 설계할 수 있다.

#### Insight 2. Semantic Label Representation

기존 Classification 모델은 Label을 고정된 Class ID로
처리하지만 GLiNER는 Label 자체를 의미적 정보를 가진
자연어 표현으로 처리한다.

이는 학습 과정에서 사용하지 않았던 Label에 대해서도
Zero-shot 일반화가 가능하도록 한다.

#### Insight 3. Model Size vs. Architecture

GLiNER-M은 UniNER-13B보다 약 144배 작은 모델이지만
OOD 벤치마크에서 유사한 성능을 달성하였다.

이는 모델의 절대적인 크기뿐만 아니라
Task-specific Architecture와 Training Objective가
중요하다는 점을 보여준다.

#### Insight 4. Importance of Negative Sampling

Negative Sampling을 제거하면 F1-score가
60.9에서 53.3으로 감소한다.

Open NER에서는 텍스트에 존재하는 개체 유형뿐만 아니라
존재하지 않는 개체 유형을 구분하는 능력도 중요하다.

#### Insight 5. Low-resource Learning

Pile-NER 사전 학습은 지도학습 데이터가 부족한 환경에서
더욱 큰 효과를 보인다.

데이터셋당 100개의 학습 예시를 사용할 경우
5.6 F1 points의 성능 향상을 달성하였다.

#### Insight 6. Potential Applications

GLiNER의 구조를 활용할 수 있는 응용 분야:

- Biomedical Information Extraction
- Financial Document Analysis
- Knowledge Graph Construction
- RAG Metadata Extraction
- Legal Document Processing
- Personally Identifiable Information Detection

위 응용 분야는 논문의 모델 구조를 바탕으로
추가적으로 고려할 수 있는 활용 가능성이다.

---

#

#### Insight 1. Extraction rather than Generation

NER is fundamentally an information extraction task
rather than a text generation task.

Reformulating the problem as matching instead of
generation enables more efficient architectural designs.

#### Insight 2. Semantic Label Representation

Traditional classification models represent labels
as fixed class IDs.

In contrast, GLiNER treats labels as natural language
expressions containing semantic information.

This enables zero-shot generalization to previously
unseen entity types.

#### Insight 3. Model Size vs. Architecture

GLiNER-M achieves performance comparable to UniNER-13B
on the OOD benchmark despite being approximately
144 times smaller.

This suggests that task-specific architecture and
training objectives can be as important as model scale.

#### Insight 4. Importance of Negative Sampling

Removing negative sampling reduces the F1-score
from 60.9 to 53.3.

For open NER, identifying entity types that are absent
from the text is as important as recognizing those
that are present.

#### Insight 5. Low-resource Learning

Pile-NER pretraining provides greater benefits when
supervised training data is limited.

With only 100 training examples per dataset,
pretraining improves performance by 5.6 F1 points.

#### Insight 6. Potential Applications

Potential applications of the GLiNER architecture include:

- Biomedical Information Extraction
- Financial Document Analysis
- Knowledge Graph Construction
- RAG Metadata Extraction
- Legal Document Processing
- Personally Identifiable Information Detection

These applications represent potential extensions
of the proposed architecture.

<br/>



<br/>

# refer format:

### BibTeX

```
@inproceedings{zaratiana-etal-2024-gliner,
    title = "{GL}i{NER}: Generalist Model for Named Entity Recognition using Bidirectional Transformer",
    author = "Zaratiana, Urchade  and
      Tomeh, Nadi  and
      Holat, Pierre  and
      Charnois, Thierry",
    editor = "Duh, Kevin  and
      Gomez, Helena  and
      Bethard, Steven",
    booktitle = "Proceedings of the 2024 Conference of the {N}orth {A}merican Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 1: Long Papers)",
    month = jun,
    year = "2024",
    address = "Mexico City, Mexico",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.naacl-long.300/",
    doi = "10.18653/v1/2024.naacl-long.300",
    pages = "5364--5376",
    abstract = "Named Entity Recognition (NER) is essential in various Natural Language Processing (NLP) applications. Traditional NER models are effective but limited to a set of predefined entity types. In contrast, Large Language Models (LLMs) can extract arbitrary entities through natural language instructions, offering greater flexibility. However, their size and cost, particularly for those accessed via APIs like ChatGPT, make them impractical in resource-limited scenarios. In this paper, we introduce a compact NER model trained to identify any type of entity. Leveraging a bidirectional transformer encoder, our model, GLiNER, facilitates parallel entity extraction, an advantage over the slow sequential token generation of LLMs. Through comprehensive testing, GLiNER demonstrate strong performance, outperforming both ChatGPT and fine-tuned LLMs in zero-shot evaluations on various NER benchmarks."
}
```

### Chicago style

Zaratiana, Urchade, Nadi Tomeh, Pierre Holat, and Thierry
Charnois. 2024. "GLiNER: Generalist Model for Named Entity
Recognition Using Bidirectional Transformer."
In *Proceedings of the 2024 Conference of the North American
Chapter of the Association for Computational Linguistics:
Human Language Technologies (Volume 1: Long Papers)*,
5364–5376. Association for Computational Linguistics.
https://aclanthology.org/2024.naacl-long.300/.


