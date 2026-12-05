---
layout: post
title:  "[2025]A Survey of Generative Information Extraction"
date:   2026-12-05 05:21:04 -0000
categories: study
---


{% highlight ruby %}





{% highlight ruby %}

한줄 요약 (One-line Summary):

포매팅을 잘해서 llm에 잘 적용하는 서베이 페이퍼..    


생성형 정보 추출(Generative IE)을 PLM과 LLM의 적응성,
일반화, 모델 협업 및 통합 정보 추출 관점에서 분석한 Survey 논문.

---

A comprehensive survey of generative information extraction
from the perspectives of adaptation, generalization,
model collaboration, and unified information extraction
across PLMs and LLMs.

---

짧은 요약(Abstract) :

본 논문은 비정형 텍스트에서 구조화된 정보를 생성하는
Generative Information Extraction의 기존 연구를 분석한다.

PLM과 LLM 기반의 정보 추출 방법론을 적응성과 일반화
관점에서 분류하고, 모델 크기가 정보 추출 성능에 미치는
영향을 분석한다.

또한 성능과 연산 비용의 균형을 위한 모델 간 협업과
다양한 정보 추출 태스크를 하나의 모델로 통합하는
Unified Information Extraction을 논의한다.

---

This paper provides a comprehensive review of generative
information extraction (Generative IE), which aims to
generate structured information from unstructured text.

It categorizes PLM-based and LLM-based approaches
in terms of adaptation and generalization and examines
the impact of model scaling on IE performance.

Furthermore, it discusses model collaboration to balance
performance and computational cost, as well as unified
information extraction for integrating diverse IE tasks
into a single model.

---

- Useful sentences :

1. Generative information extraction (Generative IE) aims
   to generate structured text sequences from unstructured
   text using a generative framework.

   생성형 정보 추출은 생성형 프레임워크를 사용하여
   비정형 텍스트에서 구조화된 텍스트 시퀀스를
   생성하는 것을 목표로 한다.

2. Output linearization bridges the gap between
   structured extraction targets and sequential outputs.

   출력 선형화는 구조화된 정보 추출 대상과
   순차적 출력 사이의 간극을 연결한다.

3. Model collaboration can balance extraction
   performance and computational efficiency.

   모델 간 협업은 정보 추출 성능과 연산 효율성
   사이의 균형을 맞출 수 있다.

4. Unified information extraction facilitates
   knowledge sharing across different IE tasks.

   통합 정보 추출은 서로 다른 정보 추출 태스크 간의
   지식 공유를 촉진한다.

{% endhighlight %}

<br/>

[Paper link](https://aclanthology.org/2025.coling-main.324/)

~~Lecture link~~

<br/>

# 단어정리 (Terminology)

| Term | Korean | English Definition |
| --- | --- | --- |
| Information Extraction (IE) | 정보 추출 | Extracting structured information from unstructured text. |
| Extractive IE | 추출형 정보 추출 | Directly identifying relevant spans in the input text. |
| Generative IE | 생성형 정보 추출 | Generating structured information as text sequences. |
| Named Entity Recognition (NER) | 개체명 인식 | Identifying entities and their corresponding types. |
| Relation Extraction (RE) | 관계 추출 | Identifying relationships between entities. |
| Event Extraction (EE) | 이벤트 추출 | Extracting events, triggers, and arguments. |
| Event Detection (ED) | 이벤트 탐지 | Identifying event triggers and event types. |
| Event Argument Extraction (EAE) | 이벤트 논항 추출 | Identifying event arguments and their roles. |
| Output Linearization | 출력 선형화 | Converting structured information into sequential text. |
| Adaptation | 적응성 | The ability to adapt to new tasks or domains. |
| Generalization | 일반화 | The ability to perform well on unseen data. |
| Model Scaling | 모델 규모 확장 | Increasing the number of model parameters. |
| In-context Learning (ICL) | 문맥 내 학습 | Learning from demonstrations without parameter updates. |
| Chain-of-Thought (CoT) | 단계적 추론 | Performing a task through intermediate reasoning steps. |
| Constrained Decoding | 제약 디코딩 | Restricting the possible tokens during generation. |
| Set Decoding | 집합 디코딩 | Generating unordered sets of structured information. |
| Order Bias | 순서 편향 | Bias introduced by a predefined generation order. |
| Error Propagation | 오류 전파 | The propagation of errors across subsequent steps. |
| Knowledge Distillation | 지식 증류 | Transferring knowledge from a teacher model to a student model. |
| Model Collaboration | 모델 간 협업 | Combining complementary capabilities of multiple models. |
| Unified Information Extraction (UIE) | 통합 정보 추출 | Integrating multiple IE tasks into a unified framework. |
| Open Information Extraction (OpenIE) | 개방형 정보 추출 | Extracting information without predefined schemas. |
| Schema | 스키마 | A predefined structure specifying extraction targets. |

<br/>

# Methodology

## 1. Generative Information Extraction



기존의 Extractive IE는 BERT, RoBERTa 등의 모델을
사용하여 입력 문장에서 특정 토큰이나 Span을 직접 추출한다.

반면 Generative IE는 정보 추출 문제를
Text-to-Text Generation 문제로 변환한다.

이를 통해 NER, RE, EE와 같이 서로 다른 출력 구조를
가지는 태스크를 하나의 생성 프레임워크에서 처리할 수 있다.

주요 장점은 다음과 같다.

- 복잡한 정보 구조를 유연하게 표현할 수 있음
- 태스크별 모델 아키텍처 설계의 필요성 감소
- 서로 다른 IE 태스크 간의 지식 공유
- Unified Information Extraction 구현에 유리

---



Conventional extractive IE directly identifies relevant
tokens or spans from input text using models such as
BERT and RoBERTa.

In contrast, generative IE reformulates information
extraction as a text-to-text generation problem.

This enables different IE tasks, including NER, RE,
and EE, to be handled within a unified generative framework.

The main advantages are:

- Flexible representation of complex information structures.
- Reduced need for task-specific architectures.
- Knowledge sharing across different IE tasks.
- Natural integration of multiple extraction tasks.

<br/>

## 2. Generative Framework



입력 문장 X와 출력 시퀀스 Y를 정의하고,
입력으로부터 출력 시퀀스를 생성하는 함수를 학습한다.

정보 추출의 대상은 본질적으로 집합(Set)이지만,
생성 모델에서는 이를 텍스트 시퀀스로 변환하여 처리한다.

---



Given an input sequence X and a target sequence Y,
the generative framework learns a mapping function
from the input to the target output.

Although information extraction targets are inherently
structured sets, they are converted into text sequences
to enable generation.

### Mathematical Formulation

$$
X = (x_1,x_2,ldots,x_n)
$$

$$
Y = (y_1,y_2,ldots,y_m)
$$

$$
T = {T_1,T_2,ldots,T_k}
$$

$$
f:X rightarrow Y
$$

$$
P(Y|X;theta)
=
prod_{i=1}^{m}
P(y_i|y_{<i},X;theta)
$$

### Task Formulation

| Task | Output Structure | Description |
| --- | --- | --- |
| NER | $(e_i,t_i)$ | Entity and entity type |
| RE | $(s_i,r_i,o_i)$ | Subject, relation, and object |
| EE | $(e_i,t_i,r_{i1},a_{i1},ldots)$ | Event type, trigger, argument roles, and arguments |

<br/>

## 3. Output Linearization



정보 추출의 출력은 순서가 없는 집합(Set)이지만,
생성 모델의 출력은 순서가 있는 시퀀스(Sequence)이다.

이러한 출력 공간의 차이를 해결하기 위해 구조화된 정보를
텍스트 시퀀스로 변환하는 Output Linearization을 사용한다.

논문에서는 다음 세 가지 출력 형식을 소개한다.

1. Natural Language Text Sequence
   - 자연어 문장 형태로 정보를 표현한다.
   - 사전학습 언어 모델의 출력 형식과 유사하다.

2. Special Token Text Sequence
   - 특수 토큰이나 구분자를 사용하여 정보를 표현한다.
   - 구조가 명확하고 Parsing에 유리하다.

3. Code Text Sequence
   - 코드 형식으로 구조화된 정보를 표현한다.
   - Code-based LLM의 생성 능력을 활용할 수 있다.

그러나 순서가 없는 정보 집합을 특정 순서로 변환하면
Order Bias가 발생할 수 있다.

---



Information extraction targets are inherently unordered sets,
whereas generative models produce ordered sequences.

Output linearization addresses this mismatch by converting
structured information into textual sequences.

The paper categorizes linearized representations into
three types.

1. Natural Language Text Sequence
   - Represents extracted information using natural language.
   - Aligns closely with the pre-training format of language models.

2. Special Token Text Sequence
   - Represents information using special tokens or delimiters.
   - Provides explicit structures and facilitates parsing.

3. Code Text Sequence
   - Represents structured information in a code-like format.
   - Leverages the generation capabilities of code-based LLMs.

However, converting unordered sets into predefined sequences
can introduce order bias.

### Example

Input:

Steve Jobs founded Apple.

Natural Language:

Steve Jobs is a person.
Apple is an organization.

Special Token:

<entity> Steve Jobs <type> PER
<entity> Apple <type> ORG

Code:

entities = [
    Person(name="Steve Jobs"),
    Organization(name="Apple")
]

<br/>

## 4. Adaptation and Generalization



논문에서는 생성형 정보 추출 모델의 적응성과
일반화 능력을 향상하는 방법을 세 가지로 분류한다.

### 4.1 Training-based Methods

- Single-task Training
  - 하나의 IE 태스크에 대해 모델을 Fine-tuning한다.
  - Output Linearization과 Task Transformation을 활용한다.

- Multi-task Training
  - 여러 태스크를 동시에 학습한다.
  - Task Integration 및 Task Decomposition을 통해
    지식 공유와 일반화 능력을 향상한다.

- Model Architecture
  - 추가적인 모듈이나 아키텍처를 통해
    태스크에 특화된 정보를 활용한다.

- Prompt Learning
  - Hard Prompt 또는 Soft Prompt를 사용하여
    사전학습 모델의 지식을 효과적으로 활용한다.

- Constrained Decoding
  - 생성 가능한 토큰을 입력 문장이나
    사전 정의된 스키마 범위로 제한한다.

- Set Decoding
  - 순서가 없는 집합 형태로 정보를 생성하여
    Order Bias와 Error Propagation을 완화한다.

### 4.2 Training-free Methods

모델의 파라미터를 추가로 학습하지 않고
LLM의 사전학습 지식을 활용하는 방식이다.

- Zero-shot Inference
  - 태스크 설명과 스키마만 제공한다.

- In-context Learning (ICL)
  - 입력과 출력 예시를 Prompt에 제공한다.
  - 예시 선택과 구성 방식이 중요하다.

- Chain-of-Thought (CoT)
  - 복잡한 정보 추출 문제를 여러 추론 단계로 분해한다.

### 4.3 Data Manipulation

데이터의 품질과 양을 개선하거나
모델 간 지식을 전달하는 방식이다.

- Data Augmentation
- Synthetic Data Generation
- LLM-based Annotation
- Reverse Engineering
- Knowledge Distillation

특히 Knowledge Distillation은 LLM으로 생성하거나
레이블링한 데이터를 사용하여 소형 모델을 학습시키는 방식이다.

---



The paper categorizes methods for improving adaptation
and generalization in generative IE into three groups.

### 4.1 Training-based Methods

- Single-task Training
  - Fine-tunes a model on a specific IE task.
  - Utilizes output linearization and task transformation.

- Multi-task Training
  - Jointly trains a model on multiple tasks.
  - Improves knowledge sharing and generalization through
    task integration and task decomposition.

- Model Architecture
  - Incorporates additional modules or architectural
    modifications to exploit task-specific information.

- Prompt Learning
  - Utilizes hard or soft prompts to effectively leverage
    knowledge acquired during pre-training.

- Constrained Decoding
  - Restricts token generation according to the source
    text or a predefined schema.

- Set Decoding
  - Generates unordered sets to alleviate order bias
    and error propagation.

### 4.2 Training-free Methods

These approaches exploit the pre-trained knowledge of LLMs
without additional parameter updates.

- Zero-shot Inference
  - Provides task descriptions and schemas without examples.

- In-context Learning (ICL)
  - Provides input-output demonstrations within prompts.
  - Demonstration selection and construction are important.

- Chain-of-Thought (CoT)
  - Decomposes complex extraction tasks into intermediate
    reasoning steps.

### 4.3 Data Manipulation

These approaches improve the quality and quantity of
training data or transfer knowledge between models.

- Data Augmentation
- Synthetic Data Generation
- LLM-based Annotation
- Reverse Engineering
- Knowledge Distillation

Knowledge distillation can transfer the capabilities of
LLMs to smaller models through synthetic or annotated data.

<br/>

## 5. Model Collaboration



LLM은 높은 적응성과 일반화 능력을 가지고 있지만,
학습 및 추론 과정에서 높은 연산 비용이 발생한다.

반면 특정 태스크에 Fine-tuning된 소형 PLM은
상대적으로 적은 비용으로 높은 성능을 달성할 수 있다.

논문에서는 두 가지 모델 협업 방식을 소개한다.

### 5.1 PLMs-extractive and LLMs-auxiliary

PLM(Pre-trained Language Model)이 주요 정보 추출 작업을 수행하고,
LLM이 보조적인 역할을 수행한다.

LLM의 역할:

- Data Generator
- Data Annotator
- Discriminator
- Error Corrector

### 5.2 LLMs-extractive and PLMs-auxiliary

LLM이 주요 정보 추출 작업을 수행하고,
PLM이 태스크에 특화된 지식을 제공한다.

PLM의 역할:

- Knowledge Retrieval
- Candidate Scoring
- Task-specific Prediction
- Result Calibration

이를 통해 정보 추출 성능과 연산 비용 사이의
균형을 맞출 수 있다.

---



Although LLMs demonstrate strong adaptation and
generalization capabilities, their training and inference
can incur substantial computational costs.

In contrast, smaller task-specific PLMs can achieve
competitive extraction performance at relatively low costs.

The paper introduces two model collaboration strategies.

### 5.1 PLMs-extractive and LLMs-auxiliary

PLMs perform the primary information extraction tasks,
while LLMs provide auxiliary assistance.

The roles of LLMs include:

- Data generation
- Data annotation
- Discrimination
- Error correction

### 5.2 LLMs-extractive and PLMs-auxiliary

LLMs perform the primary information extraction tasks,
while PLMs provide task-specific knowledge.

The roles of PLMs include:

- Knowledge retrieval
- Candidate scoring
- Task-specific prediction
- Result calibration

These collaboration strategies aim to balance extraction
performance and computational efficiency.

<br/>

## 6. Unified Information Extraction (UIE)



기존의 정보 추출 방법은 NER, RE, EE 등
서로 다른 태스크에 대해 별도의 모델을 설계하는 경우가 많았다.

이러한 방식은 다음과 같은 문제를 가진다.

- 태스크 간 지식 공유 부족
- 태스크별 아키텍처 설계 필요
- 높은 개발 및 학습 비용

Unified Information Extraction은 다양한 IE 태스크를
하나의 생성 모델로 통합하는 접근 방식이다.

Output Linearization, Instruction Tuning,
Task Decomposition 등을 통해 서로 다른 정보 추출
태스크를 공통된 프레임워크에서 처리할 수 있다.

---



Conventional information extraction approaches often
require separate models for different tasks, such as
NER, RE, and EE.

This introduces several limitations:

- Limited knowledge sharing across tasks.
- The need for task-specific architectures.
- Increased development and training costs.

Unified Information Extraction integrates multiple
IE tasks into a single generative model.

Through output linearization, instruction tuning,
and task decomposition, different extraction tasks
can be handled within a common framework.

### Framework

Input Text + Instruction + Schema
                |
                v
    Unified Generative Model
                |
                v
    Structured Information
       /        |        
     NER        RE        EE

<br/>

# Results

## 1. Model Scaling



논문의 Figure 2에서는 서로 다른 크기의 언어 모델을
사용하여 ICL 기반 정보 추출 성능을 비교한다.

모델 크기는 124M부터 70B까지이며,
GPT-2, OpenLLaMA, LLaMA-2 계열의 모델을 사용한다.

실험 결과, 약 1.5B를 초과하는 모델 구간에서는
모델 크기가 증가함에 따라 정보 추출 성능이
향상되는 경향이 관찰되었다.

특히 CoNLL-2003 NER 태스크에서
상대적으로 큰 성능 향상이 나타났다.

그러나 모델 크기를 증가시키더라도 ICL 기반 성능이
기존의 태스크 특화 SOTA에 항상 도달하지는 못했다.

또한 모델 크기 증가에 따라 연산 비용도 증가하므로,
모델 규모와 실제 활용 가능성을 함께 고려해야 한다.

---



Figure 2 compares the in-context learning performance
of language models with different parameter sizes
across multiple information extraction tasks.

The evaluated models range from 124M to 70B parameters
and include GPT-2, OpenLLaMA, and LLaMA-2 models.

The results indicate that IE performance generally
improves with increasing model size beyond approximately
1.5 billion parameters in the reported experiments.

A particularly substantial improvement is observed
on the CoNLL-2003 NER task.

However, increasing model size does not necessarily
allow ICL-based approaches to reach the performance
of existing task-specific state-of-the-art methods.

Furthermore, larger models introduce greater computational
costs, highlighting the importance of balancing
performance and practical efficiency.

### Experimental Setup

| Model | Parameters |
| --- | --- |
| GPT-2 Base | 124M |
| GPT-2 Medium | 335M |
| GPT-2 Large | 774M |
| GPT-2 XL | 1.5B |
| OpenLLaMA-3B-v2 | 3B |
| LLaMA-2-7B | 7B |
| LLaMA-2-13B | 13B |
| LLaMA-2-70B | 70B |

### Evaluation Datasets

| Dataset | Task |
| --- | --- |
| CoNLL-2003 | NER |
| ACE2005 | NER |
| CoNLL-2004 | RE |
| ACE2005 | ED |
| ACE2005 | EAE |

### Evaluation Metrics

$$
Precision = frac{TP}{TP+FP}
$$

$$
Recall = frac{TP}{TP+FN}
$$

$$
F1 = frac{2 times Precision times Recall}
{Precision+Recall}
$$

<br/>

## 2. Main Findings



- Output Linearization은 생성형 정보 추출의 핵심 요소이다.
- 모델 크기의 증가는 적응성과 일반화 능력을
  향상하는 데 기여할 수 있다.
- 학습 방식, Prompt 설계, Decoding 전략,
  데이터 품질이 정보 추출 성능에 영향을 미친다.
- PLM과 LLM의 협업은 성능과 비용 사이의
  균형을 맞추는 데 활용될 수 있다.
- 다양한 IE 태스크를 하나의 생성 프레임워크로
  통합하는 연구가 발전하고 있다.

---



- Output linearization is a fundamental component
  of generative information extraction.
- Model scaling can contribute to improved adaptation
  and generalization capabilities.
- Training strategies, prompt design, decoding methods,
  and data quality influence extraction performance.
- Collaboration between PLMs and LLMs can help balance
  performance and computational costs.
- Unified generative frameworks are an important
  direction for integrating multiple IE tasks.

<br/>

# 예제 (Examples)

## Input Text

Steve Jobs founded Apple in California in 1976.

## 1. Named Entity Recognition (NER)



입력 문장에서 개체명과 해당 개체의 유형을 추출한다.

---



Identify named entities and their corresponding entity
types from the input sentence.

### Output

(Steve Jobs, PER)
(Apple, ORG)
(California, LOC)
(1976, DATE)

## 2. Relation Extraction (RE)



입력 문장에 등장하는 개체 간의 의미적 관계를 추출한다.

---



Identify semantic relationships between entities
mentioned in the input sentence.

### Output

(Steve Jobs, founder_of, Apple)

## 3. Event Extraction (EE)



문장에서 이벤트 유형과 Trigger를 식별하고,
각 이벤트에 해당하는 Argument와 Role을 추출한다.

---



Identify the event type and trigger, and extract
the corresponding event arguments and their roles.

### Output

Event Type: Organization Founding
Trigger: founded
Founder: Steve Jobs
Organization: Apple
Location: California
Time: 1976

## 4. Unified Information Extraction (UIE)



하나의 생성 모델을 사용하여 개체, 관계,
이벤트 정보를 통합된 형식으로 추출한다.

---



Extract entities, relations, and events using a single
generative model and a unified output representation.

### Output

```json
{
    "entities": [
        {"text": "Steve Jobs", "type": "PER"},
        {"text": "Apple", "type": "ORG"},
        {"text": "California", "type": "LOC"},
        {"text": "1976", "type": "DATE"}
    ],
    "relations": [
        {
            "subject": "Steve Jobs",
            "relation": "founder_of",
            "object": "Apple"
        }
    ],
    "events": [
        {
            "type": "Organization Founding",
            "trigger": "founded",
            "founder": "Steve Jobs",
            "organization": "Apple",
            "location": "California",
            "time": "1976"
        }
    ]
}
```

Note: These examples are illustrative and do not necessarily
follow the exact label schemas of the original benchmarks.

<br/>

# 요약 (Summary)



본 논문은 PLM 및 LLM 기반의 생성형 정보 추출 연구를
체계적으로 정리한 Survey 논문이다.

기존 Extractive IE와 달리 Generative IE는
구조화된 정보를 텍스트 시퀀스로 변환하여
서로 다른 정보 추출 태스크를 통합할 수 있다.

논문의 핵심은 다음 네 가지로 정리할 수 있다.

1. Output Linearization
   - 구조화된 정보와 생성 모델의 출력 공간을 연결한다.

2. Adaptation and Generalization
   - Training, Prompting, Decoding, Data Manipulation을
     활용하여 모델의 정보 추출 능력을 향상한다.

3. Model Collaboration
   - PLM의 효율성과 LLM의 범용적 능력을 결합한다.

4. Unified Information Extraction
   - 다양한 정보 추출 태스크를 하나의 모델로 통합한다.

결론적으로 Generative IE의 발전을 위해서는
단순한 모델 규모 확장뿐만 아니라 정보 표현 방식,
학습 전략, 디코딩 방식 및 모델 간 협업을
종합적으로 고려해야 한다.

---



This paper provides a systematic survey of generative
information extraction approaches based on PLMs and LLMs.

Unlike conventional extractive IE, generative IE converts
structured information into textual sequences, enabling
different extraction tasks to be integrated within a
unified framework.

The main contributions can be summarized into four aspects.

1. Output Linearization
   - Bridges the gap between structured information
     and the output space of generative models.

2. Adaptation and Generalization
   - Improves extraction capabilities through training,
     prompting, decoding, and data manipulation.

3. Model Collaboration
   - Combines the efficiency of PLMs with the general
     capabilities of LLMs.

4. Unified Information Extraction
   - Integrates diverse IE tasks into a single model.

In conclusion, advancing generative IE requires not only
larger models but also careful consideration of information
representation, training strategies, decoding mechanisms,
and collaboration between models.

<br/>

# 기타(다이어그램, Figures, Tables, Appendix, 인사이트)

## 1. Overall Taxonomy

```text
Generative Information Extraction
│
├── Adaptation and Generalization
│   │
│   ├── Training
│   │   ├── Single-task Training
│   │   ├── Multi-task Training
│   │   ├── Model Architecture
│   │   ├── Prompt Learning
│   │   └── Decoding
│   │       ├── Constrained Decoding
│   │       └── Set Decoding
│   │
│   ├── Training-free
│   │   ├── Zero-shot Inference
│   │   ├── In-context Learning
│   │   └── Chain-of-Thought
│   │
│   └── Data Manipulation
│       ├── Data Generation
│       └── Knowledge Distillation
│
├── Model Collaboration
│   ├── PLMs-extractive / LLMs-auxiliary
│   └── LLMs-extractive / PLMs-auxiliary
│
└── Task Integration
    ├── Single IE
    └── Unified IE
```

<br/>

## 2. Important Figures and Tables

| Figure / Table | Korean Description | English Description |
| --- | --- | --- |
| Figure 1 | 생성형 정보 추출 관련 논문 수 변화 | Publication trends in generative IE |
| Figure 2 | 모델 크기에 따른 정보 추출 성능 변화 | IE performance across model sizes |
| Figure 3 | 생성형 정보 추출 방법론의 전체 분류 | Overall taxonomy of generative IE methods |
| Figure 5 | NER, RE, EE의 정보 구조 예시 | Examples of different IE task structures |
| Figure 11 | Autoregressive, Set, Constrained Decoding 비교 | Comparison of different decoding strategies |
| Table 7 | 다양한 출력 선형화 형식 | Examples of linearized text representations |

<br/>

## 3. Research Limitations



- Extractive IE를 제외하고 Generative IE에 집중한다.
- 다양한 기존 연구를 포괄하기 위해 개별 방법론에 대한
  상세한 설명은 상대적으로 제한적이다.
- 주로 사전 정의된 스키마를 사용하는 Closed IE를 다룬다.
- 제시된 향후 연구 방향이 모든 발전 가능성을
  포괄하지는 못할 수 있다.

---



- The survey focuses on generative IE rather than
  extractive IE.
- Individual methods are described relatively briefly
  to provide comprehensive coverage.
- The survey primarily examines closed IE scenarios
  with predefined schemas.
- The proposed future directions may not comprehensively
  cover all potential developments in the field.

<br/>

## 4. Future Research Directions



논문에서 제시하는 주요 향후 연구 방향은 다음과 같다.

1. Long Document IE
   - 법률 문서와 같은 긴 문서에서 복잡한 정보를 추출하는 연구.

2. Open Information Extraction
   - 사전 정의된 스키마 없이 구조화된 정보를 추출하는 연구.

3. Low-resource IE
   - 제한된 학습 데이터 환경에서 정보 추출 성능을 향상하는 연구.

4. Multimodal IE
   - 텍스트뿐만 아니라 이미지, 오디오, 비디오 등
     다양한 모달리티에서 정보를 추출하는 연구.

---



The paper identifies four major future research directions.

1. Long Document IE
   - Extracting complex information from long documents,
     such as legal documents.

2. Open Information Extraction
   - Extracting structured information without predefined schemas.

3. Low-resource IE
   - Improving extraction performance under limited
     training data conditions.

4. Multimodal IE
   - Extracting information across multiple modalities,
     including text, images, audio, and video.

<br/>

## 5. Personal Insights



1. Generative IE의 핵심은 단순히 LLM을 사용하는 것이 아니라
   구조화된 정보를 어떻게 표현하고 생성할 것인가에 있다.

2. 정보 추출의 정답은 순서가 없는 집합이라는 점에서,
   일반적인 Autoregressive Generation은 구조적인
   한계를 가질 수 있다.

3. 정보 추출에서는 자연스러운 텍스트 생성뿐만 아니라
   Schema Compliance와 Factual Consistency가 중요하다.

4. 대형 모델을 모든 정보 추출 과정에 사용하는 것보다,
   소형 모델이 기본적인 추출을 수행하고 대형 모델이
   복잡한 사례를 보조하는 구조를 고려할 수 있다.

5. Unified IE는 Knowledge Graph Construction,
   RAG, Document Understanding 등의 시스템에서
   활용할 수 있는 기반 기술이 될 수 있다.

---



1. The fundamental challenge of generative IE is not
   merely using LLMs, but determining how structured
   information should be represented and generated.

2. Since information extraction targets are unordered
   sets, conventional autoregressive generation may
   introduce structural limitations.

3. Information extraction requires not only fluent
   text generation but also schema compliance and
   factual consistency.

4. Instead of employing large models throughout the
   extraction process, smaller models can handle routine
   extraction while larger models assist with complex cases.

5. Unified IE may serve as a foundational technology
   for knowledge graph construction, retrieval-augmented
   generation, and document understanding.

<br/>




<br/>

# refer format:

### BibTeX

```
@inproceedings{zhang-etal-2025-survey,
    title = "A Survey of Generative Information Extraction",
    author = "Zhang, Zikang  and
      You, Wangjie  and
      Wu, Tianci  and
      Wang, Xinrui  and
      Li, Juntao  and
      Zhang, Min",
    editor = "Rambow, Owen  and
      Wanner, Leo  and
      Apidianaki, Marianna  and
      Al-Khalifa, Hend  and
      Eugenio, Barbara Di  and
      Schockaert, Steven",
    booktitle = "Proceedings of the 31st International Conference on Computational Linguistics",
    month = jan,
    year = "2025",
    address = "Abu Dhabi, UAE",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.coling-main.324/",
    pages = "4840--4870",
    abstract = "Generative information extraction (Generative IE) aims to generate structured text sequences from unstructured text using a generative framework. Scaling in model size yields variations in adaptation and generalization, and also drives fundamental shifts in the techniques and approaches used within this domain. In this survey, we first review generative information extraction (IE) methods based on pre-trained language models (PLMs) and large language models (LLMs), focusing on their adaptation and generalization capabilities. We also discuss the connection between these methods and these two aspects. Furthermore, to balance task performance with the substantial computational demands associated with LLMs, we emphasize the importance of model collaboration. Finally, given the advanced capabilities of LLMs, we explore methods for integrating diverse IE tasks into unified models."
}

```

### Chicago style

Zhang, Zikang, Wangjie You, Tianci Wu, Xinrui Wang,
Juntao Li, and Min Zhang. 2025.
"A Survey of Generative Information Extraction."
In Proceedings of the 31st International Conference
on Computational Linguistics, 4840–4870.
Association for Computational Linguistics.
https://aclanthology.org/2025.coling-main.324/.

