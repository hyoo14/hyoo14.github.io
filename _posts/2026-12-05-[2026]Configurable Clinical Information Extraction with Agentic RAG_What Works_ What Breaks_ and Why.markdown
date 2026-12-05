---
layout: post
title:  "[2026]Configurable Clinical Information Extraction with Agentic RAG: What Works, What Breaks, and Why"
date:   2026-12-05 05:09:04 -0000
categories: study
---





{% highlight ruby %}

한줄 요약:


RAG의 검색 결과를 LLM이 검토하고, 검색을 지속할지 종료할지 LLM이 결정.. 그래서 agentic rag..   

실제 병원 데이터의 불완전한 메타데이터 문제를 Agentic RAG와
의료진의 검증을 통해 해결하고, 96.5%의 임상 정보 추출
수용률을 달성한 연구.

---

One-line Summary:

An on-premise Agentic RAG system that addresses unreliable
clinical metadata and achieves 96.5% clinician-verified
acceptance in clinical information extraction.

---

짧은 요약(Abstract) :

실제 환자의 의료 기록은 수백 개의 비정형 문서와 수천 개의
정형 데이터로 구성되어 있지만, 검색에 필요한 메타데이터가
누락되거나 부정확한 경우가 많다.

기존 RAG는 이러한 환경에서 시간적 추론(Temporal Reasoning),
문서 간 의존성(Cross-document Dependencies),
메타데이터 누락 문제를 효과적으로 처리하지 못한다.

본 연구에서는 ACIE(Agentic Clinical Information Extraction)라는
On-premise 기반 Agentic RAG 시스템을 제안한다.

ACIE는 환자의 전체 의료 기록을 반복적으로 검색하고 추론하며,
모든 추출 결과에 대한 원문 근거를 제공한다.

의료진은 개발자의 개입 없이 추출 대상과 데이터 타입을
직접 정의할 수 있다.

99명의 림프종 환자와 74개의 추출 필드를 대상으로
총 7,326건의 평가를 수행한 결과, 96.5%의 의료진 수용률을
달성하였다.

다만 날짜와 테이블 형태의 정보 추출에서는 상대적으로
낮은 성능을 보였으며, 복잡한 시간적 추론이 주요 병목으로
확인되었다.

---

Short Summary (Abstract):

Real-world patient records consist of hundreds of
heterogeneous documents and thousands of structured
data points, yet the metadata required for retrieval
is often missing or unreliable.

Conventional RAG struggles with temporal reasoning,
cross-document dependencies, and missing metadata.

This paper introduces ACIE (Agentic Clinical Information
Extraction), an on-premise Agentic RAG system deployed
at University Medicine Essen.

ACIE iteratively searches and reasons over complete
patient contexts while grounding extracted values
in source passages.

Clinicians can configure extraction targets and data
types without developer involvement.

An evaluation involving 99 lymphoma patients,
74 extraction fields, and 7,326 clinician judgments
achieved an overall acceptance rate of 96.5%.

However, date and tabular extraction remain challenging,
with complex temporal reasoning identified as a major
performance bottleneck.

---

- Useful sentences :

1. "The data dictates the architecture."

   데이터가 아키텍처를 결정한다.

2. "Reasoning must move into the retrieval loop."

   추론 과정이 검색 루프 내부로 들어가야 한다.

3. "Grounding every value in source passages shifts the
   clinician’s role from compiling to verifying."

   모든 추출값을 원문 근거에 연결함으로써 의료진의 역할을
   정보 수집에서 정보 검증으로 전환한다.

4. "The driver of error is thus how much temporal
   reasoning the answer demands over the full record."

   오류를 결정하는 주요 요인은 전체 기록에 걸쳐
   얼마나 많은 시간적 추론이 필요한가이다.

{% endhighlight %}

<br/>

[Paper link](https://aclanthology.org/2026.emnlp-industry.50/)

~~Lecture link~~

<br/>

# 단어정리 (Vocabulary)



| Word | Meaning |
|---|---|
| Agentic RAG | Agent가 능동적으로 검색과 추론을 반복하는 RAG |
| Clinical Information Extraction (IE) | 임상 기록에서 필요한 정보를 구조화하여 추출하는 작업 |
| Patient Context | 특정 환자에 대한 전체 임상 문서 및 정형 데이터 |
| EHR | Electronic Health Record, 전자건강기록 |
| FHIR | 의료 데이터 교환 및 상호운용성을 위한 표준 |
| Metadata Gap | 필요한 메타데이터와 실제 제공되는 메타데이터 사이의 격차 |
| Temporal Reasoning | 사건의 발생 시점과 시간적 관계를 고려한 추론 |
| Cross-document Dependencies | 여러 문서에 분산된 정보 사이의 의존 관계 |
| Encounter | 환자의 진료 및 의료 서비스 이용 단위 |
| Grounding | 모델의 답변을 실제 데이터나 원문 근거에 연결하는 과정 |
| Source Attribution | 추출한 정보의 출처를 명시하는 과정 |
| Abstention | 충분한 근거가 없을 때 답변을 생성하지 않는 것 |
| Deduplication | 중복 데이터 제거 |
| Dense Retriever | 임베딩 벡터 유사도를 기반으로 정보를 검색하는 모델 |
| Semantic Chunking | 의미적 단위를 기준으로 문서를 분할하는 방법 |
| Typed Schema | 각 추출 필드의 데이터 타입을 명시한 스키마 |
| On-premise | 기관 내부 인프라에서 시스템을 운영하는 방식 |
| Provenance | 데이터의 출처 및 생성 이력 |
| Triage | 중요도와 관련성을 기준으로 정보를 선별하는 과정 |
| Retrospective Study | 기존에 수집된 데이터를 활용하는 후향적 연구 |
| eCRF | Electronic Case Report Form, 전자 증례기록서 |
| Serialization | 데이터를 특정 표현 형식으로 변환하는 과정 |
| Automation Bias | 자동화 시스템의 결과를 과도하게 신뢰하는 편향 |
| Inter-rater Reliability | 평가자 간 판단의 일치도 |
| Hallucination | 인용된 출처가 뒷받침하지 않는 정보의 생성 |

---



| Word | Meaning |
|---|---|
| Agentic RAG | RAG that uses agents to perform iterative retrieval and reasoning |
| Clinical Information Extraction (IE) | Extracting structured information from clinical records |
| Patient Context | The complete collection of a patient's clinical documents and structured data |
| EHR | Electronic Health Record |
| FHIR | A standard for healthcare data exchange and interoperability |
| Metadata Gap | The discrepancy between required and available metadata |
| Temporal Reasoning | Reasoning about events and their relationships over time |
| Cross-document Dependencies | Relationships between information distributed across multiple documents |
| Encounter | An interaction between a patient and a healthcare provider |
| Grounding | Supporting generated outputs with source evidence |
| Source Attribution | Identifying the original source of extracted information |
| Abstention | Returning no value when sufficient evidence is unavailable |
| Deduplication | Removing duplicate information |
| Dense Retriever | A retrieval model based on embedding similarity |
| Semantic Chunking | Dividing documents into semantically meaningful segments |
| Typed Schema | A schema defining the data type of each extraction field |
| On-premise | Deployment within an organization's internal infrastructure |
| Provenance | The origin and history of data |
| Triage | Prioritizing information according to relevance |
| Retrospective Study | A study based on previously collected records |
| eCRF | Electronic Case Report Form |
| Serialization | Converting data into a particular representation |
| Automation Bias | Excessive reliance on automated system outputs |
| Inter-rater Reliability | The degree of agreement between different evaluators |
| Hallucination | Generated information unsupported by cited sources |

<br/>

# Methodology



## 1. Problem Definition

기존 RAG를 실제 임상 데이터에 적용할 경우 다음과 같은
문제가 발생한다.

- 문서 메타데이터의 누락 및 부정확성
- 동일한 의료 기록의 중복 저장
- 문서 작성 날짜와 실제 임상 사건 발생 날짜의 불일치
- 여러 문서에 분산된 환자 정보
- 서로 충돌하는 임상 정보
- 환자별 데이터 규모의 편차
- 개인정보 보호에 따른 외부 LLM 사용 제한

기존 Retrieve-then-Generate 방식은 메타데이터 기반
필터링을 통해 검색 범위를 제한한다.

그러나 메타데이터가 부정확할 경우 실제로 중요한 문서가
검색 단계에서 제외될 수 있다.

이를 해결하기 위해 문서의 실제 내용에 기반하여 반복적으로
검색하고 추론하는 Agentic RAG를 도입한다.

## 2. ACIE Architecture

ACIE는 Agentic Clinical Information Extraction의 약자로,
환자의 전체 의료 기록에서 구조화된 정보를 추출하는 시스템이다.

### Step 1. Patient Context Construction

병원의 FHIR R4 서버를 통해 환자 데이터를 수집한다.

Unstructured Data:

- 퇴원 기록
- 영상의학 보고서
- 검사 결과
- 수술 기록
- 의뢰서

Structured Data:

- 검사 수치
- 약물 정보
- 진단 정보
- 관찰 기록

이후 중복 문서를 제거하고, 스캔 문서에 대해서는 OCR을
수행한다. OCR 품질이 기준 이하인 문서는 제외한다.

### Step 2. Dual-granularity Chunking

문서를 두 가지 수준으로 Chunking한다.

| Chunk Type | Description |
|---|---|
| Retrieval Chunk | 주변 문맥을 유지하는 비교적 큰 검색 단위 |
| Citation Chunk | 구체적인 출처를 제공하는 세밀한 인용 단위 |

검색에 적합한 Chunk 크기와 근거 인용에 적합한 Chunk 크기가
서로 다르다는 점을 고려한 설계이다.

### Step 3. Length-penalized Retrieval Score

Dense Retriever는 정보량이 적은 짧은 문서 조각에
높은 유사도 점수를 부여하는 경향이 있다.

이를 완화하기 위해 Chunk 길이를 고려한 패널티를 적용한다.

$$
s(q,c) = sim(q,c) cdot p(ell)
$$

$$
p(ell) =
frac{2}{3}minleft(frac{ell}{tau},1right)
+frac{1}{3}
$$

- q: Query
- c: Document Chunk
- sim(q,c): Cosine Similarity
- l: Chunk의 문자 길이
- tau: 길이 기준값, 40 characters

Chunk 길이가 짧으면 검색 점수를 감소시키지만
검색 대상에서 완전히 제거하지는 않는다.

예를 들어 10자 길이의 Chunk에는 0.5의 패널티가
적용되며, 40자 이상인 경우에는 1이 적용된다.

### Step 4. Clinician-defined Extraction Schema

의료진이 개발자의 개입이나 코드 수정 없이
추출할 필드와 데이터 타입을 직접 정의한다.

| Data Type | Number of Fields |
|---|---:|
| Categorical | 45 |
| Numerical | 9 |
| Boolean | 8 |
| Date | 6 |
| Free Text | 3 |
| Tabular | 3 |
| Total | 74 |

데이터 타입에 따라 Agent의 Prompt와 출력 검증 방식이
달라진다.

동일한 시스템을 스키마 변경만으로 다양한 임상 연구 및
의료 문서 작성 업무에 적용할 수 있다.

### Step 5. Agentic Retrieval

각 추출 대상에 대해 Tool-calling Agent가 환자의 전체
의료 기록을 탐색한다.

Agent가 사용하는 주요 기능은 다음과 같다.

| Tool Capability | Description |
|---|---|
| Semantic Search | 전체 환자 기록에서 관련 정보 검색 |
| Document Listing | 관련 문서 목록 및 요약 조회 |
| Document Inspection | 특정 문서의 상세 내용 확인 |
| Structured Data Query | 정형화된 FHIR 데이터 조회 |

Agent는 충분한 근거를 확보할 때까지 검색과 추론을
반복적으로 수행한다.

기존 RAG가 검색을 한 번 수행한 후 답변을 생성하는 것과
달리, Agent는 현재까지 확보한 정보를 기반으로 추가적인
검색이 필요한지 판단할 수 있다.

### Step 6. Query-relevant Document Summarization

환자의 모든 문서를 직접 읽는 것은 비효율적이다.

따라서 Query와 관련성이 높은 Citation Chunk를 선택하고,
문서 내 원래 순서에 따라 결합하여 최소 200단어가
확보되도록 문서 미리보기를 구성한다.

Agent는 해당 미리보기를 기반으로 문서 전체를
읽을 필요가 있는지 판단한다.

고정된 문서 요약이 아니라 Query에 따라 달라지는
동적 요약 방식이라는 점이 특징이다.

### Step 7. Grounded Answer Generation

Agent는 다음 요소를 포함하는 결과를 생성한다.

- Extracted Value
- Schema-conformant Data Type
- Cited Source Passages

추출된 값마다 실제 임상 기록의 근거 구절을 제공한다.

충분한 근거가 없는 경우에는 값을 비워 둘 수 있다
(Abstention).

### Step 8. Human-in-the-loop Verification

의료진은 추출 결과와 인용된 원문 근거를 함께 확인한다.

- Accept: 올바른 추출 결과 승인
- Reject: 잘못된 추출 결과 거부 및 오류 유형 기록

검증을 통과한 결과만 임상 문서에 반영한다.

따라서 ACIE는 의료진을 대체하는 Autonomous Agent가
아니라 의료진의 정보 수집 업무를 보조하는 시스템이다.

## 3. Markdown over JSON

환자 메타데이터를 JSON 형식으로 제공했을 때
특정 환자에서 반복적으로 잘못된 Tool Call이 발생했다.

저자들은 데이터 표현 방식을 JSON에서 Markdown으로
변경하여 관찰된 Tool-calling 오류를 해결했다.

이는 데이터의 내용뿐만 아니라 데이터 표현 형식도
Agent의 동작에 영향을 줄 수 있음을 보여준다.

다만 모든 모델에서 Markdown이 JSON보다 우수하다는
일반적인 결론을 입증한 것은 아니다.

## 4. Deployment

| Component | Configuration |
|---|---|
| Extraction Model | Qwen3.6-35B-A3B |
| Model Architecture | Mixture of Experts (MoE) |
| OCR Model | PaddleOCR-VL 1.5 |
| Extraction GPU | 4 x NVIDIA H100 |
| OCR GPU | 1 x NVIDIA H100 |
| Infrastructure | Kubernetes |
| Deployment | On-premise |
| Data Integration | FHIR R4 |

모든 데이터 처리와 모델 추론은 병원 내부에서 수행되며,
환자 데이터는 외부 네트워크로 전송되지 않는다.

---



## 1. Problem Definition

Applying conventional RAG to real-world clinical records
introduces several challenges:

- Missing or unreliable document metadata
- Duplicate clinical documents
- Inconsistent clinical and administrative timestamps
- Information distributed across multiple documents
- Conflicting clinical values
- Highly variable patient context sizes
- Privacy-related restrictions on external LLM usage

Conventional retrieve-then-generate pipelines often
restrict the retrieval scope through metadata-based
filtering.

However, unreliable metadata can exclude important
documents before reasoning begins.

ACIE addresses this limitation through iterative,
content-based agentic retrieval and reasoning.

## 2. ACIE Architecture

ACIE stands for Agentic Clinical Information Extraction,
a system designed to extract structured information
from complete patient contexts.

### Step 1. Patient Context Construction

Clinical data is collected through the hospital's
FHIR R4 server.

Unstructured Data:

- Discharge letters
- Radiology reports
- Laboratory findings
- Operative notes
- Referral letters

Structured Data:

- Laboratory values
- Medications
- Conditions
- Clinical observations

Duplicate documents are removed, and scanned documents
are processed through OCR.

Documents falling below the OCR quality threshold
are excluded.

### Step 2. Dual-granularity Chunking

Documents are processed at two different granularities.

| Chunk Type | Description |
|---|---|
| Retrieval Chunk | Larger segments preserving surrounding context for retrieval |
| Citation Chunk | Fine-grained passages supporting precise source attribution |

The design recognizes that optimal chunk sizes for
retrieval and citation are not necessarily identical.

### Step 3. Length-penalized Retrieval Score

Dense retrievers tend to favor excessively short
fragments containing limited information.

ACIE applies a length-based penalty to mitigate
this retrieval bias.

$$
s(q,c) = sim(q,c) cdot p(ell)
$$

$$
p(ell) =
frac{2}{3}minleft(frac{ell}{tau},1right)
+frac{1}{3}
$$

- q: Query
- c: Document Chunk
- sim(q,c): Cosine Similarity
- l: Chunk length in characters
- tau: Length threshold, 40 characters

The penalty reduces the retrieval scores of short
fragments without completely excluding them.

For example, a 10-character chunk receives a penalty
of 0.5, whereas chunks of at least 40 characters
receive a penalty of 1.

### Step 4. Clinician-defined Extraction Schema

Clinicians define extraction targets and data types
without developer involvement or code modification.

| Data Type | Number of Fields |
|---|---:|
| Categorical | 45 |
| Numerical | 9 |
| Boolean | 8 |
| Date | 6 |
| Free Text | 3 |
| Tabular | 3 |
| Total | 74 |

The data type determines how the agent is prompted
and how its outputs are validated.

The same system can support different clinical
workflows through schema configuration alone.

### Step 5. Agentic Retrieval

For each extraction target, a tool-calling agent
searches the complete patient context.

The agent provides the following capabilities:

| Tool Capability | Description |
|---|---|
| Semantic Search | Search relevant information across the complete patient context |
| Document Listing | Retrieve document lists and relevant summaries |
| Document Inspection | Examine individual documents in detail |
| Structured Data Query | Query structured FHIR resources directly |

The agent iteratively performs retrieval and reasoning
until sufficient evidence is collected.

Unlike single-pass RAG, the agent determines whether
additional retrieval is necessary based on the
information already collected.

### Step 6. Query-relevant Document Summarization

Reading every document in a patient's medical history
would be computationally inefficient.

ACIE dynamically constructs document previews by
assembling the highest-scoring citation chunks
in their original document order until at least
200 words are accumulated.

The agent uses these previews to determine whether
full document inspection is necessary.

Unlike static document summaries, these previews
are adapted to the current query.

### Step 7. Grounded Answer Generation

The agent produces outputs containing:

- Extracted Value
- Schema-conformant Data Type
- Cited Source Passages

Every extracted value is attributed to supporting
passages from the patient's clinical records.

The system can abstain when sufficient supporting
evidence cannot be found.

### Step 8. Human-in-the-loop Verification

Clinicians review both extracted values and their
supporting evidence.

- Accept: Approve the extracted result
- Reject: Reject the result and assign an error category

Only verified outputs are incorporated into clinical
documentation.

ACIE is therefore an assistive system rather than
an autonomous replacement for clinicians.

## 3. Markdown over JSON

The authors observed repeated malformed tool calls
for specific patients when patient metadata was
serialized in JSON.

Switching the representation from JSON to Markdown
eliminated the observed failures.

This suggests that data representation, in addition
to data content, can influence agent behavior.

However, the observation does not establish that
Markdown universally outperforms JSON.

## 4. Deployment

| Component | Configuration |
|---|---|
| Extraction Model | Qwen3.6-35B-A3B |
| Model Architecture | Mixture of Experts (MoE) |
| OCR Model | PaddleOCR-VL 1.5 |
| Extraction GPU | 4 x NVIDIA H100 |
| OCR GPU | 1 x NVIDIA H100 |
| Infrastructure | Kubernetes |
| Deployment | On-premise |
| Data Integration | FHIR R4 |

All data processing and model inference are performed
within the hospital infrastructure.

Patient data never leaves the hospital network.

<br/>

# Results



## 1. Experimental Setup

| Item | Value |
|---|---:|
| Total FHIR Resources | 1.97 Billion |
| Unique Individuals | 1,747,135 |
| Clinical Documents | 84 Million |
| Data Quality Analysis | 10,000 Patients |
| Evaluation Cohort | 99 Patients |
| Extraction Fields | 74 |
| Total Judgments | 7,326 |

평가는 독립적인 후향적 림프종 Registry Study와 함께
수행되었다.

기존 임상 연구의 전자 증례기록서(eCRF)를 활용하였으며,
추출 대상은 ACIE 개발 이전에 독립적으로 정의되었다.

두 명의 핵의학 전문의가 검증에 참여했으며,
각 추출 결과는 두 전문의 중 한 명이 평가하였다.

## 2. Metadata Quality Analysis

| Metadata / Data Quality | Result |
|---|---:|
| Document Relationships Present | 0.52% |
| Unique Identifiers Present | 27.8% |
| Authorship Present | 1.9% |
| Document Subtypes Present | 41.87% |
| Structured Conclusions Present | 0.45% |
| Median Deduplication Rate | 33.5% |
| Median OCR Rejection Rate | 10.3% |
| Timestamp Same-day Agreement | 58.8% |
| Timestamp Difference > 1 Day | 36.5% |
| Documents Outside Encounter Period | 56.5% |

FHIR와 같은 표준화된 의료 데이터 인프라에서도
검색에 필요한 메타데이터는 충분하지 않았다.

특히 메타데이터 기반 날짜와 문서 본문에서 추출한
날짜의 일치율은 58.8%에 불과했다.

본문에서 날짜를 확인할 수 없는 경우 메타데이터 날짜를
사용했으므로, 해당 수치는 실제 일치율의 상한이다.

## 3. Overall Extraction Performance

| Metric | Result |
|---|---:|
| Total Judgments | 7,326 |
| Accepted | 7,073 |
| Rejected | 253 |
| Overall Acceptance | 96.5% |
| Returned-value Precision | 96.4% |
| Correct Abstention | 96.8% |
| Extraction-attributable Acceptance | 96.7% |
| Empty Outputs | 39.4% |
| Flagged Hallucinations | 0 |

전체 의료진 수용률은 96.5%이다.

실제 값을 반환한 경우의 Precision은 96.4%이며,
값을 반환하지 않은 경우의 올바른 판단 비율은 96.8%이다.

전체 수용률에는 올바르게 빈 값을 반환한 경우도 포함된다.

따라서 96.5%를 일반적인 Extraction Accuracy나 Recall과
동일하게 해석해서는 안 된다.

## 4. Performance by Field Type

| Field Type | Judgments | Acceptance | Empty |
|---|---:|---:|---:|
| Categorical | 4,455 | 98.6% | 35.1% |
| Numerical | 891 | 98.3% | 76.1% |
| Boolean | 792 | 98.6% | 21.8% |
| Free Text | 297 | 96.0% | 59.9% |
| Date | 594 | 84.3% | 34.0% |
| Tabular | 297 | 79.8% | 31.0% |
| Total | 7,326 | 96.5% | 39.4% |

Categorical, Numerical, Boolean 타입에서는 98% 이상의
높은 수용률을 보였다.

반면 Date와 Tabular 타입에서는 상대적으로 낮은 성능을
보였다.

여러 문서에 존재하는 사건의 시간적 관계를 추론하는 것이
단순한 정보 추출보다 어렵기 때문이다.

## 5. Returned Values vs. Abstention

| Field Type | Returned Value | Abstention |
|---|---:|---:|
| Categorical | 98.3% | 99.1% |
| Numerical | 98.1% | 98.4% |
| Boolean | 98.4% | 99.4% |
| Free Text | 93.3% | 97.8% |
| Date | 91.8% | 69.8% |
| Tabular | 71.2% | 98.9% |
| Total | 96.4% | 96.8% |

Date 타입에서는 실제 정보가 존재함에도 값을 반환하지 않는
문제가 상대적으로 많이 발생하였다.

Tabular 타입에서는 값을 반환했을 때 누락된 행,
잘못된 날짜, 불필요한 행 추가 등의 문제가 발생하였다.

즉, 데이터 타입에 따라 실패 패턴이 서로 다르다.

## 6. Error Analysis

| Error Category | Count |
|---|---:|
| Incorrect Value | 221 |
| Fully Incorrect | 7 |
| Missed Extraction | 9 |
| Missing Reference | 3 |
| Extraneous Extraction | 1 |
| Hallucination | 0 |
| Missing Information | 2 |
| Excess Information | 1 |
| Configuration Error | 9 |
| Total | 253 |

전체 253건의 거부 결과 중 241건은 추출 오류,
3건은 편집 관련 문제, 9건은 스키마 설정 문제였다.

가장 일반적인 오류는 근거가 없는 정보를 생성하는 것이
아니라 실제 근거에서 잘못된 값을 선택하거나 해석하는
것이었다.

Hallucination으로 분류된 사례는 없었다.

다만 이는 본 평가에서 해당 오류로 분류된 사례가 없다는
의미이며, 시스템이 Hallucination을 절대 발생시키지
않는다는 의미는 아니다.

## 7. Most Difficult Extraction Fields

| Field | Rejected / 99 |
|---|---:|
| Date of Death / Last Follow-up | 44 |
| Treatment Timeline | 40 |
| Date of Progression / Last PET | 22 |
| Overall Survival Event | 16 |
| MRD Assessments | 15 |
| Weight at Diagnosis | 12 |
| Date of Relapse / Last PET | 11 |
| Biopsy Sites | 8 |
| Diagnosis Date | 7 |
| Extranodal Site Specification | 7 |

74개 필드 중 상위 10개 필드에서 전체 253건의 거부 중
182건(약 71.9%)이 발생하였다.

특히 사망 또는 마지막 추적 관찰 날짜와 치료 Timeline이
가장 어려운 추출 항목이었다.

## 8. Patient Context Scalability

| Data | Median | P99 | Maximum |
|---|---:|---:|---:|
| Deduplicated Documents | 52 | 937 | 2,542 |
| Structured Resources | 406 | 37,074 | 119,191 |
| Encounters | 18 | 323 | 1,207 |

환자별 데이터 규모의 차이가 매우 크다.

특히 상위 1%에 해당하는 환자는 수백 개 이상의 문서와
수만 개의 정형 데이터를 가지고 있다.

따라서 고정된 Context Window나 단순한 검색 전략만으로
모든 환자의 기록을 효과적으로 처리하기 어렵다.

## 9. Clinical Workflow Efficiency

연구에 참여한 의료진은 환자당 정보 수집 업무가
약 3배 빠르게 완료되었다고 보고하였다.

AI가 정보 수집을 수행하고 의료진은 결과를 검증하는
형태로 업무 방식이 변화하였다.

다만 약 3배라는 수치는 의료진의 보고에 기반하며,
통제된 시간 측정 실험으로 입증된 결과는 아니다.

---



## 1. Experimental Setup

| Item | Value |
|---|---:|
| Total FHIR Resources | 1.97 Billion |
| Unique Individuals | 1,747,135 |
| Clinical Documents | 84 Million |
| Data Quality Analysis | 10,000 Patients |
| Evaluation Cohort | 99 Patients |
| Extraction Fields | 74 |
| Total Judgments | 7,326 |

The evaluation was conducted alongside an independent
retrospective lymphoma registry study.

The study used a pre-existing electronic case report
form (eCRF), whose extraction targets were defined
independently before ACIE.

Two nuclear-medicine physicians participated in the
evaluation, with each extracted field reviewed by
one of the two physicians.

## 2. Metadata Quality Analysis

| Metadata / Data Quality | Result |
|---|---:|
| Document Relationships Present | 0.52% |
| Unique Identifiers Present | 27.8% |
| Authorship Present | 1.9% |
| Document Subtypes Present | 41.87% |
| Structured Conclusions Present | 0.45% |
| Median Deduplication Rate | 33.5% |
| Median OCR Rejection Rate | 10.3% |
| Timestamp Same-day Agreement | 58.8% |
| Timestamp Difference > 1 Day | 36.5% |
| Documents Outside Encounter Period | 56.5% |

Even standardized healthcare infrastructure based on
FHIR does not necessarily provide sufficient metadata
for reliable retrieval.

Only 58.8% of metadata-derived dates agreed with
content-derived dates on the same day.

This agreement rate represents an upper bound because
the system falls back to metadata-derived dates when
no date can be identified from document content.

## 3. Overall Extraction Performance

| Metric | Result |
|---|---:|
| Total Judgments | 7,326 |
| Accepted | 7,073 |
| Rejected | 253 |
| Overall Acceptance | 96.5% |
| Returned-value Precision | 96.4% |
| Correct Abstention | 96.8% |
| Extraction-attributable Acceptance | 96.7% |
| Empty Outputs | 39.4% |
| Flagged Hallucinations | 0 |

The overall clinician acceptance rate was 96.5%.

Precision for returned values was 96.4%, while
correct abstention was 96.8%.

Overall acceptance includes correctly abstained outputs.

Therefore, the reported acceptance rate should not
be interpreted as conventional extraction accuracy
or recall.

## 4. Performance by Field Type

| Field Type | Judgments | Acceptance | Empty |
|---|---:|---:|---:|
| Categorical | 4,455 | 98.6% | 35.1% |
| Numerical | 891 | 98.3% | 76.1% |
| Boolean | 792 | 98.6% | 21.8% |
| Free Text | 297 | 96.0% | 59.9% |
| Date | 594 | 84.3% | 34.0% |
| Tabular | 297 | 79.8% | 31.0% |
| Total | 7,326 | 96.5% | 39.4% |

Categorical, numerical, and Boolean fields achieved
acceptance rates above 98%.

Date and tabular fields demonstrated considerably
lower performance.

These tasks require more complex temporal reasoning
and cross-document information integration than
individual scalar extraction.

## 5. Returned Values vs. Abstention

| Field Type | Returned Value | Abstention |
|---|---:|---:|
| Categorical | 98.3% | 99.1% |
| Numerical | 98.1% | 98.4% |
| Boolean | 98.4% | 99.4% |
| Free Text | 93.3% | 97.8% |
| Date | 91.8% | 69.8% |
| Tabular | 71.2% | 98.9% |
| Total | 96.4% | 96.8% |

Date fields frequently failed by abstaining despite
the existence of relevant evidence.

Tabular fields failed primarily when generating
non-empty outputs, including missing rows,
incorrect dates, and extraneous rows.

Different data types therefore exhibit distinct
failure patterns.

## 6. Error Analysis

| Error Category | Count |
|---|---:|
| Incorrect Value | 221 |
| Fully Incorrect | 7 |
| Missed Extraction | 9 |
| Missing Reference | 3 |
| Extraneous Extraction | 1 |
| Hallucination | 0 |
| Missing Information | 2 |
| Excess Information | 1 |
| Configuration Error | 9 |
| Total | 253 |

Among the 253 rejected outputs, 241 were extraction
errors, three were editorial adjustments, and nine
were schema configuration issues.

The dominant failure mode was selecting or
interpreting incorrect values from existing evidence,
rather than generating unsupported information.

No outputs were flagged as hallucinated.

However, this observation applies only to the
evaluated outputs and does not establish that
the system is universally hallucination-free.

## 7. Most Difficult Extraction Fields

| Field | Rejected / 99 |
|---|---:|
| Date of Death / Last Follow-up | 44 |
| Treatment Timeline | 40 |
| Date of Progression / Last PET | 22 |
| Overall Survival Event | 16 |
| MRD Assessments | 15 |
| Weight at Diagnosis | 12 |
| Date of Relapse / Last PET | 11 |
| Biopsy Sites | 8 |
| Diagnosis Date | 7 |
| Extranodal Site Specification | 7 |

Ten of the 74 extraction fields accounted for
182 of the 253 rejections, approximately 71.9%.

The most challenging fields were the date of death
or last follow-up and the treatment timeline.

## 8. Patient Context Scalability

| Data | Median | P99 | Maximum |
|---|---:|---:|---:|
| Deduplicated Documents | 52 | 937 | 2,542 |
| Structured Resources | 406 | 37,074 | 119,191 |
| Encounters | 18 | 323 | 1,207 |

Patient context sizes vary substantially.

The top 1% of patients have hundreds of documents
and tens of thousands of structured resources.

Fixed context windows and simple retrieval strategies
are therefore insufficient design assumptions for
handling all patient contexts effectively.

## 9. Clinical Workflow Efficiency

Participating clinicians reported approximately
threefold faster completion per patient.

The workflow shifts from manual information
compilation toward AI-assisted extraction and
clinician verification.

This improvement was reported by clinicians rather
than established through a controlled timing study.

<br/>

# 예제 (Examples)



아래 예제는 논문의 방법론을 설명하기 위해 재구성한
가상의 사례이며, 실제 환자 데이터는 아니다.

## Example 1. Simple Information Extraction

Query:

    What is the Ki-67 proliferation index?

Patient Documents:

    Document A:
    The tumor cells showed a Ki-67 index of 80%.

    Document B:
    The patient underwent a follow-up PET examination.

Expected Output:

```json
{
  "field": "Ki-67 Index",
  "type": "numerical",
  "value": 80,
  "unit": "%",
  "source": "Document A"
}
```

단일 문서에 추출 대상이 명시되어 있으므로
비교적 간단하게 정보를 추출할 수 있다.

## Example 2. Temporal Reasoning

Query:

    What is the date of the most recent biopsy?

Patient Documents:

    Document A:
    Biopsy performed on 2023-03-12.

    Document B:
    Repeat biopsy performed on 2024-08-21.

    Document C:
    Pathology report finalized on 2024-08-25.

Expected Output:

```json
{
  "field": "Most Recent Biopsy Date",
  "type": "date",
  "value": "2024-08-21",
  "source": "Document B"
}
```

단순히 가장 최근 날짜를 선택할 경우
보고서 작성 날짜인 2024-08-25를 잘못 반환할 수 있다.

Agent는 실제 검사 시행 날짜와 보고서 작성 날짜를
구분해야 한다.

이러한 Event-level Temporal Reasoning이 날짜 추출의
주요 난점이다.

## Example 3. Treatment Timeline

Query:

    Extract the patient's complete treatment history.

Patient Documents:

    Document A:
    R-CHOP therapy started in January 2022.

    Document B:
    Six cycles of R-CHOP were completed in June 2022.

    Document C:
    Relapse was confirmed in March 2023.
    Salvage chemotherapy was subsequently initiated.

    Document D:
    Autologous stem cell transplantation was performed
    in September 2023.

Expected Output:

| Treatment | Start Date | End Date | Cycles |
|---|---|---|---|
| R-CHOP | 2022-01 | 2022-06 | 6 |
| Salvage Chemotherapy | Unknown | Unknown | Unknown |
| ASCT | 2023-09 | Unknown | N/A |

Agent는 여러 문서에서 동일한 치료에 대한 정보를
수집하고 통합해야 한다.

확인할 수 없는 날짜나 치료 횟수를 임의로 생성하지 않고
Unknown으로 남겨야 한다.

## Example 4. Abstention

Query:

    Does the patient have a documented TP53 mutation?

Patient Documents:

    Document A:
    Immunohistochemistry showed positive p53 expression.

    Document B:
    No molecular sequencing results are available.

Expected Output:

```json
{
  "field": "TP53 Mutation Status",
  "value": null
}
```

p53 단백질 발현과 TP53 유전자 돌연변이는 동일한
정보가 아니다.

따라서 충분한 근거가 없는 경우 값을 반환하지 않는 것이
적절하다.

---



The following examples are hypothetical illustrations
of the methodology, not actual patient records
reported in the paper.

## Example 1. Simple Information Extraction

Query:

    What is the Ki-67 proliferation index?

Patient Documents:

    Document A:
    The tumor cells showed a Ki-67 index of 80%.

    Document B:
    The patient underwent a follow-up PET examination.

Expected Output:

```json
{
  "field": "Ki-67 Index",
  "type": "numerical",
  "value": 80,
  "unit": "%",
  "source": "Document A"
}
```

The extraction target is explicitly stated in a
single document, making the task relatively simple.

## Example 2. Temporal Reasoning

Query:

    What is the date of the most recent biopsy?

Patient Documents:

    Document A:
    Biopsy performed on 2023-03-12.

    Document B:
    Repeat biopsy performed on 2024-08-21.

    Document C:
    Pathology report finalized on 2024-08-25.

Expected Output:

```json
{
  "field": "Most Recent Biopsy Date",
  "type": "date",
  "value": "2024-08-21",
  "source": "Document B"
}
```

Simply selecting the most recent timestamp may
incorrectly return the report finalization date,
2024-08-25.

The agent must distinguish the actual biopsy date
from the administrative report date.

This type of event-level temporal reasoning is a
major challenge in date extraction.

## Example 3. Treatment Timeline

Query:

    Extract the patient's complete treatment history.

Patient Documents:

    Document A:
    R-CHOP therapy started in January 2022.

    Document B:
    Six cycles of R-CHOP were completed in June 2022.

    Document C:
    Relapse was confirmed in March 2023.
    Salvage chemotherapy was subsequently initiated.

    Document D:
    Autologous stem cell transplantation was performed
    in September 2023.

Expected Output:

| Treatment | Start Date | End Date | Cycles |
|---|---|---|---|
| R-CHOP | 2022-01 | 2022-06 | 6 |
| Salvage Chemotherapy | Unknown | Unknown | Unknown |
| ASCT | 2023-09 | Unknown | N/A |

The agent must collect and integrate information
about the same treatment across multiple documents.

Unverified dates and treatment counts should remain
unknown rather than being fabricated.

## Example 4. Abstention

Query:

    Does the patient have a documented TP53 mutation?

Patient Documents:

    Document A:
    Immunohistochemistry showed positive p53 expression.

    Document B:
    No molecular sequencing results are available.

Expected Output:

```json
{
  "field": "TP53 Mutation Status",
  "value": null
}
```

p53 protein expression and TP53 gene mutations
represent different clinical findings.

Without sufficient supporting evidence, the system
should abstain rather than infer a mutation.

<br/>

# 요약 (Summary)



## Contributions

1. 실제 병원에 배포된 On-premise Agentic RAG 기반
   임상 정보 추출 시스템을 제안하였다.

2. 개발자의 개입 없이 의료진이 추출 스키마를 직접
   구성할 수 있는 시스템을 구현하였다.

3. 실제 임상 데이터의 Metadata Gap을 정량적으로
   분석하였다.

4. 검색과 출처 인용을 위한 Dual-granularity Chunking을
   적용하였다.

5. 총 7,326건의 의료진 평가에서 96.5%의 수용률을
   달성하였다.

6. 날짜 및 테이블 추출에서 Temporal Reasoning이
   주요 성능 병목임을 확인하였다.

## Strengths

- 실제 병원 환경에서 시스템을 배포하고 평가하였다.
- 기존 임상 연구에서 독립적으로 정의한 필드를 사용하였다.
- 의료진이 모든 추출 결과를 직접 검증하였다.
- 원문 근거를 통해 결과의 추적 가능성을 확보하였다.
- On-premise 환경을 통해 환자 개인정보를 보호하였다.
- 성능 수치뿐만 아니라 구체적인 실패 원인을 분석하였다.

## Limitations

- 단일 병원, 단일 질환, 단일 언어 환경에서 평가하였다.
- 평가 대상이 99명의 환자로 제한되어 있다.
- Non-agentic RAG와의 정량적인 Baseline 비교가 없다.
- Agentic Architecture 자체의 성능 기여도를 분리하기 어렵다.
- 평가자 간 일치도(Inter-rater Reliability)를 측정하지 않았다.
- 전체 출력 중 39.4%가 빈 값이라는 점이 수용률 해석에 영향을 준다.
- Date 및 Tabular Extraction의 성능 개선이 필요하다.
- 후향적 연구 결과를 실시간 임상 의사결정에 일반화할 수 없다.
- Hallucination 평가에 대한 독립적인 추가 검증이 없다.
- Agent Orchestration 및 Schema Engine의 상세 구현이 공개되지 않았다.

## Conclusion

실제 임상 데이터에서 발생하는 문제는 단순히 LLM의
성능 부족만으로 설명할 수 없다.

데이터 자체의 불완전성, 복잡성, 메타데이터 품질이
시스템 아키텍처에 직접적인 영향을 미친다.

ACIE는 Agentic Retrieval, Evidence Grounding,
Human Verification을 결합하여 이러한 문제에 접근한다.

그러나 복잡한 시간적 추론과 여러 문서에 분산된 정보를
통합하는 작업은 여전히 주요 연구 과제로 남아 있다.

핵심은 모델에 데이터를 맞추는 것이 아니라
실제 데이터의 특성에 맞추어 시스템을 설계하는 것이다.

---



## Contributions

1. Deployment of an on-premise Agentic RAG system
   for clinical information extraction in a real hospital.

2. Clinician-configurable extraction schemas without
   requiring developer involvement.

3. Quantitative analysis of metadata gaps in
   real-world clinical records.

4. Dual-granularity chunking for retrieval and
   precise source citation.

5. An overall clinician acceptance rate of 96.5%
   across 7,326 judgments.

6. Identification of temporal reasoning as a major
   bottleneck in date and tabular extraction.

## Strengths

- Deployment and evaluation in a real hospital environment.
- Independently defined clinical extraction targets.
- Expert verification of every extracted result.
- Traceable outputs supported by original source passages.
- On-premise infrastructure protecting patient privacy.
- Detailed analysis of failure modes beyond aggregate metrics.

## Limitations

- Evaluation limited to one hospital, disease area, and language.
- Relatively small evaluation cohort of 99 patients.
- No quantitative comparison with non-agentic RAG baselines.
- The independent contribution of the agentic architecture
  was not isolated.
- Inter-rater reliability was not measured.
- The 39.4% proportion of empty outputs affects the interpretation
  of overall acceptance.
- Date and tabular extraction require further improvement.
- Retrospective findings do not establish point-of-care reliability.
- No independent adjudication of every potential hallucination.
- Implementation details of agent orchestration and the
  schema engine remain outside the scope of the paper.

## Conclusion

Challenges in real-world clinical information extraction
cannot be attributed solely to limitations in LLM capability.

Data incompleteness, complexity, and metadata quality
directly influence system architecture.

ACIE addresses these challenges through the combination
of agentic retrieval, evidence grounding, and human
verification.

However, complex temporal reasoning and integration
of information across multiple documents remain
important research challenges.

The central takeaway is that AI systems should be
designed around the characteristics of real-world data.

<br/>

# 기타(다이어그램, Figures, Tables, Appendix, 인사이트)



## 1. System Architecture Diagram

```mermaid
flowchart TD
    A[Hospital Information Systems] --> B[FHIR R4 Server]
    B --> C[Patient Context]

    C --> D[Clinical Documents]
    C --> E[Structured Data]

    D --> F[Deduplication and OCR]
    F --> G[Semantic Chunking]

    G --> H[Retrieval Chunks]
    G --> I[Citation Chunks]

    J[Clinician-defined Schema] --> K[Extraction Agent]

    H --> K
    I --> K
    E --> K

    K --> L[Iterative Retrieval and Reasoning]
    L --> M{Sufficient Evidence?}

    M -->|No| K
    M -->|Yes| N[Grounded Answer]
    M -->|Cannot Find Evidence| O[Abstention]

    N --> P[Clinician Verification]
    O --> P

    P --> Q[Accept]
    P --> R[Reject]
```

Figure 1의 시스템 구조를 기반으로 재구성한 다이어그램이다.

병원의 FHIR 서버로부터 환자 정보를 수집하고,
검색 및 출처 인용 목적에 따라 문서를 분할한다.

Agent는 의료진이 정의한 추출 스키마를 기반으로 반복적으로
검색과 추론을 수행한다.

최종 결과는 의료진의 검증을 거친다.

## 2. Traditional RAG vs. Agentic RAG

| Component | Traditional Single-pass RAG | ACIE |
|---|---|---|
| Retrieval | 단일 검색 | 반복적 검색 |
| Search Scope | 메타데이터 기반 필터링 | 전체 환자 기록 |
| Reasoning | 주로 검색 이후 수행 | 검색 과정에 포함 |
| Chunking | 일반적으로 단일 수준 | 검색 및 인용 수준 분리 |
| Extraction Target | 애플리케이션에 따라 정의 | 의료진이 직접 정의 |
| Evidence | 검색된 문맥 | 세밀한 원문 근거 |
| Verification | 애플리케이션에 따라 다름 | 의료진 검증 필수 |
| Deployment | Cloud 또는 On-premise | On-premise |

위 표는 방법론에 대한 개념적 비교이며,
정량적인 Baseline 비교 실험 결과는 아니다.

## 3. Important Figures and Tables

| Figure / Table | Description |
|---|---|
| Figure 1 | ACIE 전체 시스템 아키텍처 |
| Table 1 | 병원 FHIR 데이터 규모 |
| Table 2 | 환자별 Context 통계 |
| Table 3 | 데이터 타입별 수용률 |
| Table 4 | 추출 실패 유형 분석 |
| Table 5 | 전체 74개 Extraction Fields |
| Table 6 | 값 반환 및 Abstention 성능 비교 |
| Table 7 | 데이터 타입별 실패 유형 |
| Table 8 | 가장 많은 오류가 발생한 10개 항목 |
| Table 9 | 환자별 Context 규모 분포 |
| Tables 10-11 | Encounter별 문서 집중도 |
| Tables 12-13 | 환자 기록 기간별 데이터 규모 |
| Tables 14-15 | 메타데이터 및 Timestamp 존재 비율 |
| Table 16 | Timestamp 교차 검증 |

## 4. Appendix

| Appendix | Description |
|---|---|
| Appendix A | 임상 연구의 추출 스키마 |
| Appendix B | 추출 결과 거부 유형 정의 |
| Appendix C | 세부 오류 분석 |
| Appendix D | 환자별 Context 분포 |
| Appendix E | 환자 복잡도에 따른 Encounter Coverage |
| Appendix F | 환자 기록 기간별 데이터 분석 |
| Appendix G | 메타데이터 및 Timestamp 존재 비율 |
| Appendix H | Timestamp 교차 검증 |

## 5. Personal Insights

### Insight 1. Data-centric AI Architecture

실제 AI 시스템을 구축할 때 모델의 성능만 개선하는 것보다
데이터의 품질과 구조를 먼저 분석하는 것이 중요하다.

데이터가 불완전하다면 기존에 좋은 성능을 보였던
아키텍처도 실제 환경에서 실패할 수 있다.

### Insight 2. Retrieval is Part of Reasoning

기존 RAG에서는 Retrieval과 Reasoning이 분리되어 있다.

Agentic RAG에서는 검색 자체가 추론 과정의 일부가 된다.

특히 검색 범위를 사전에 정의하기 어려운 환경에서
이러한 구조가 유용할 수 있다.

### Insight 3. Retrieval Chunk vs. Citation Chunk

검색에 적합한 Chunk 크기와 근거 인용에 적합한
Chunk 크기가 반드시 동일하지는 않다.

검색에서는 충분한 문맥을 유지하는 것이 중요하고,
인용에서는 구체적이고 검증 가능한 근거를 제시하는 것이
중요하다.

따라서 두 목적에 맞는 Chunking 전략을 분리하는 것이
실제 RAG 시스템 설계에서 유용한 접근법이 될 수 있다.

### Insight 4. Markdown vs. JSON

동일한 정보를 입력하더라도 데이터의 Serialization 방식에
따라 모델의 Tool-calling 동작이 달라질 수 있다.

본 연구에서 JSON을 Markdown으로 변경한 사례는
Prompt Engineering뿐 아니라 Context Engineering 및
Data Representation도 중요하다는 점을 보여준다.

### Insight 5. Grounding does not Guarantee Correctness

원문 근거를 제공한다고 해서 답변이 반드시 정확한 것은 아니다.

모델은 실제 근거를 인용하면서도 잘못된 사건을 선택하거나
필요한 정보를 누락할 수 있다.

따라서 Grounding, Hallucination, Correctness는
서로 구분하여 평가해야 한다.

### Insight 6. Temporal Reasoning as a Bottleneck

Categorical 또는 Numerical 타입의 단일 값 추출보다
여러 사건의 시간적 관계를 파악하고 Timeline을 구성하는
작업이 더 어렵다.

향후 연구에서는 Temporal Knowledge Graph,
Event Extraction, Timeline-based Retrieval 등을
결합하는 방향을 고려할 수 있다.

이는 본 논문에서 직접 실험한 방법이 아니라
개인적으로 도출한 후속 연구 아이디어이다.

### Insight 7. Human-AI Collaboration

AI가 모든 임상 정보 추출을 완전히 자동화하기보다
정보 수집을 수행하고 의료진이 이를 검증하는 방식이
실제 의료 환경에서 중요한 접근법이 될 수 있다.

특히 의료, 금융, 법률처럼 결과의 정확성과 추적 가능성이
중요한 분야에서도 고려할 수 있는 구조이다.

### Insight 8. Overall Metrics Can Hide Failure Modes

전체 수용률은 96.5%로 높지만, 실제 값을 생성한
Tabular 타입의 수용률은 71.2%에 불과하다.

전체 성능 지표만으로는 특정 데이터 타입이나
특정 작업에서 발생하는 실패를 확인하기 어렵다.

따라서 데이터 타입별 성능, Abstention Reliability,
실패 유형별 분석이 함께 수행되어야 한다.

---



## 1. System Architecture Diagram

```mermaid
flowchart TD
    A[Hospital Information Systems] --> B[FHIR R4 Server]
    B --> C[Patient Context]

    C --> D[Clinical Documents]
    C --> E[Structured Data]

    D --> F[Deduplication and OCR]
    F --> G[Semantic Chunking]

    G --> H[Retrieval Chunks]
    G --> I[Citation Chunks]

    J[Clinician-defined Schema] --> K[Extraction Agent]

    H --> K
    I --> K
    E --> K

    K --> L[Iterative Retrieval and Reasoning]
    L --> M{Sufficient Evidence?}

    M -->|No| K
    M -->|Yes| N[Grounded Answer]
    M -->|Cannot Find Evidence| O[Abstention]

    N --> P[Clinician Verification]
    O --> P

    P --> Q[Accept]
    P --> R[Reject]
```

This diagram is reconstructed from Figure 1
of the paper.

Patient information is collected through the
hospital's FHIR server and divided into separate
retrieval and citation chunks.

The agent iteratively retrieves and reasons over
patient records according to clinician-defined schemas.

The final outputs are verified by clinicians.

## 2. Traditional RAG vs. Agentic RAG

| Component | Traditional Single-pass RAG | ACIE |
|---|---|---|
| Retrieval | Single-pass retrieval | Iterative retrieval |
| Search Scope | Metadata-based filtering | Complete patient context |
| Reasoning | Mainly after retrieval | Integrated into retrieval |
| Chunking | Often single-granularity | Separate retrieval and citation chunks |
| Extraction Target | Application-dependent | Clinician-configurable |
| Evidence | Retrieved context | Fine-grained source passages |
| Verification | Application-dependent | Mandatory clinician review |
| Deployment | Cloud or on-premise | On-premise |

This table represents a conceptual comparison of
the methodologies rather than a quantitative
baseline experiment.

## 3. Important Figures and Tables

| Figure / Table | Description |
|---|---|
| Figure 1 | Overall ACIE system architecture |
| Table 1 | Clinical FHIR data corpus |
| Table 2 | Per-patient context statistics |
| Table 3 | Acceptance by field type |
| Table 4 | Rejection category analysis |
| Table 5 | Complete 74-field extraction schema |
| Table 6 | Returned-value and abstention performance |
| Table 7 | Rejection categories by field type |
| Table 8 | Ten most frequently rejected fields |
| Table 9 | Per-patient context distributions |
| Tables 10-11 | Encounter-level document concentration |
| Tables 12-13 | Context size by patient history length |
| Tables 14-15 | Metadata and timestamp availability |
| Table 16 | Timestamp cross-validation |

## 4. Appendix

| Appendix | Description |
|---|---|
| Appendix A | Clinical Study Extraction Schema |
| Appendix B | Rejection Categories |
| Appendix C | Error Analysis |
| Appendix D | Per-Patient Context Distributions |
| Appendix E | Encounter Coverage by Patient Complexity |
| Appendix F | Patient History Length |
| Appendix G | Metadata and Timestamp Population |
| Appendix H | Timestamp Cross-Validation |

## 5. Personal Insights

### Insight 1. Data-centric AI Architecture

When building real-world AI systems, analyzing the
quality and structure of the underlying data can
be as important as improving model capability.

Architectures that perform well on curated datasets
may fail when applied to incomplete and heterogeneous
real-world data.

### Insight 2. Retrieval is Part of Reasoning

Conventional RAG separates retrieval from reasoning.

Agentic RAG integrates retrieval into the reasoning
process itself.

This architecture can be particularly useful when
the relevant search scope cannot be reliably
determined in advance.

### Insight 3. Retrieval Chunk vs. Citation Chunk

Optimal chunk sizes for retrieval and evidence
citation are not necessarily identical.

Retrieval requires sufficient surrounding context,
whereas citation requires precise and verifiable
supporting passages.

Separating the two objectives can therefore be
a useful design strategy for real-world RAG systems.

### Insight 4. Markdown vs. JSON

Even when the underlying information remains
equivalent, its serialization format can influence
model behavior and tool-calling performance.

The observed improvement after switching from JSON
to Markdown highlights the importance of context
engineering and data representation alongside
prompt engineering.

### Insight 5. Grounding does not Guarantee Correctness

Providing source evidence does not necessarily
guarantee factual correctness.

A model can cite existing evidence while selecting
the wrong clinical event or omitting relevant details.

Grounding, hallucination, and correctness should
therefore be evaluated as distinct properties.

### Insight 6. Temporal Reasoning as a Bottleneck

Extracting individual categorical or numerical values
is generally easier than reconstructing longitudinal
timelines across multiple documents in this evaluation.

Potential future research directions include Temporal
Knowledge Graphs, Event Extraction, and Timeline-based
Retrieval.

These are personal research ideas derived from
the findings, rather than methods experimentally
evaluated in the paper.

### Insight 7. Human-AI Collaboration

Instead of fully automating clinical information
extraction, AI can perform information compilation
while clinicians verify the results.

This design may also be relevant to high-stakes
domains such as healthcare, finance, and law,
where correctness and traceability are important.

### Insight 8. Overall Metrics Can Hide Failure Modes

Although overall acceptance reached 96.5%,
acceptance for non-empty tabular outputs was
only 71.2%.

Aggregate performance metrics can conceal weaknesses
in specific data types and extraction tasks.

Evaluation should therefore include type-specific
performance, abstention reliability, and detailed
failure-mode analysis.




<br/>

# refer format:

### BibTeX


{% raw %}

```

@inproceedings{cinar-koras-etal-2026-configurable,
    title = "Configurable Clinical Information Extraction with Agentic {RAG}: What Works, What Breaks, and Why",
    author = "{c{C}}inar-Kora{c{s}}, Osman Alperen  and
      Bauer, Marie  and
      Khattab, Sameh  and
      Engelke, Merlin  and
      Kim, Moon  and
      Settelmeier, Stephan  and
      Sugawara, Shigeyasu  and
      Freisleben, Fabian  and
      Nensa, Felix  and
      Kleesiek, Jens",
    editor = "Atanasova, Pepa  and
      Haffari, Gholamreza  and
      Wang, Minghan",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing: Industry Track",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-industry.50/",
    doi = "10.18653/2026.emnlp-industry.50",
    pages = "827--839",
    ISBN = "979-8-89176-460-6",
    abstract = "Patient contexts span hundreds of heterogeneous documents and thousands of structured data points, yet the document-level metadata that AI systems need for retrieval and triage is absent or incomplete. Standard retrieval-augmented generation fails on this data, mishandling temporal reasoning, cross-document dependencies, and missing metadata. We report on the deployment of ACIE (Agentic Clinical Information Extraction) at University Medicine Essen: an on-premise agentic RAG pipeline that reasons over complete patient contexts and grounds every answer in source passages for clinician verification. We quantify the metadata gap, trace the architectural decisions it shaped, and evaluate extraction alongside an independent retrospective lymphoma registry study, in which nuclear-medicine physicians verify every extracted value against its cited sources. Across 7,326 clinician judgments on this lymphoma-registry workflow, 96.5 percent of extractions were accepted, with per-type acceptance ranging from 80 percent to 99 percent."
}

```

{% endraw %}

### Chicago style

Çinar-Koraş, Osman Alperen, Marie Bauer, Sameh Khattab,
Merlin Engelke, Moon Kim, Stephan Settelmeier, Shigeyasu
Sugawara, Fabian Freisleben, Felix Nensa, and Jens Kleesiek.
2026. "Configurable Clinical Information Extraction with
Agentic RAG: What Works, What Breaks, and Why."
In EMNLP 2026 Industry Track, 827–839.
Association for Computational Linguistics.


