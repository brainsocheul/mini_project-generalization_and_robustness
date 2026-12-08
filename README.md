# 음성 기반 파킨슨병 분류 모델의 기관 간 일반화 평가

의료 AI 신뢰성 스터디 미니 프로젝트 (노은찬, 인하대학교)

**질문.** 음성 기반 파킨슨병 분류 모델을 학습하지 않은 기관에 적용하면, 같은 사람의 반복 녹음에 대한 판정은 얼마나 불안정해지는가? 그리고 AUROC는 이 불안정을 드러내는가?

- 주 신뢰성 지표: 일반화 (외부 기관 평가)
- 주 지표: 같은 사람의 녹음 쌍 판정 불일치율, 사람 안 예측 로짓 변동
- 보조 지표: 녹음 단위 / 피험자 단위 AUROC, 민감도, 특이도
- 모델: L2 로지스틱 회귀, 랜덤 포레스트, RBF-SVM (9개 공통 특징: jitter 4, shimmer 5. 변경 이유는 [docs/decisions.md](docs/decisions.md))

## 데이터

| 역할 | 데이터 | 형태 | 라이선스 |
|---|---|---|---|
| 학습·내부 평가 | D. Replicated acoustic features (UCI #489) | 특징 행렬, 80명 × /a/ 3회 | CC BY 4.0 |
| 비교 학습 | A. Istanbul 2019 (UCI #470) | 특징 행렬, 252명 × /a/ 3회 | CC BY 4.0 |
| 외부 1 | B. Oxford (UCI #174) | 특징 행렬, 32명 × 약 6회 | CC BY 4.0 |
| 외부 2 | C. Italian Parkinson's Voice and Speech (IEEE DataPort) | 원음성, Praat로 특징 직접 추출 | CC BY 4.0 |

원본 데이터는 저장소에 올리지 않는다. 아래 스크립트로 받고 체크섬을 확인한다.
C의 원본 페이지는 IEEE 무료 로그인이 필요해서 Hugging Face 공개 미러를 쓴다 (`scripts/00_download_data.py` 설명 참고).

## 데이터 출처와 이용 조건

네 데이터 모두 CC BY 4.0이다 (출처 표시 필요). 확인은 각 데이터 페이지에 표시된 내용 기준이며, 별도 데이터 사용 동의서는 읽지 않았다.

| | 출처 | 인용 |
|---|---|---|
| A | [UCI #470 Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470), DOI 10.24432/C5MS4X | Sakar, C. O., Serbes, G., Gunduz, A., et al. (2019). A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform. *Applied Soft Computing*. DOI 10.1016/j.asoc.2018.10.022 |
| B | [UCI #174 Parkinsons](https://archive.ics.uci.edu/dataset/174), DOI 10.24432/C59C74 | UCI 페이지 요청: Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Trans. Biomed. Eng.* 56(4). DOI 10.1109/TBME.2008.2005954. 데이터 설명서 요청: Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A., Moroz, I. M. (2007). Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection. *BioMedical Engineering OnLine*. |
| C | [IEEE DataPort, Italian Parkinson's Voice and Speech](https://ieee-dataport.org/open-access/italian-parkinsons-voice-and-speech) (Dimauro, G., Girardi, F., 2019) | 데이터 페이지가 요청한 논문 3편: Dimauro et al. 2016 (VoxTester), Dimauro et al. 2017 (음성 명료도 평가), Simone et al. 2025. 서지 정보는 데이터 페이지 참고 |
| D | [UCI #489 Parkinson Dataset with replicated acoustic features](https://archive.ics.uci.edu/dataset/489), DOI 10.24432/C5701F | Pérez, C. J., Campos-Roca, Y., Naranjo, L., Martín, J. (2016). Diagnosis and tracking of Parkinson's disease by using automatically extracted acoustic features. *J. Alzheimers Dis. Parkinsonism* 6:260. DOI 10.4172/2161-0460.1000260. 데이터 페이지가 언급한 Naranjo et al. 논문도 참고 |

- C 원본 페이지는 IEEE 무료 로그인이 필요해서, 이 저장소의 스크립트는 Hugging Face 공개 미러(`birgermoell/Italian_Parkinsons_Voice_and_Speech`, CC BY 4.0 표기)에서 받는다. 미러 기록과 체크섬은 일치하지만 IEEE 원본과 직접 대조하지는 않았다.
- 원음성과 원본 표는 저장소에 올리지 않는다. 이 데이터에서 계산한 특징 표를 올릴 때는 위 출처를 함께 표시한다.

## 실행

```bash
pip install -r requirements.txt     # .rar 해제에 bsdtar(libarchive-tools)·unrar·7z 중 하나 필요
python scripts/00_download_data.py  # data/raw/ 에 A, B, C, D 다운로드 + 체크섬 확인
python scripts/01_build_tables.py   # data/interim/ 정리 표 + results/data_check.md
python scripts/02_extract_features_c.py  # C 특징 추출 + results/extraction_check.md
python scripts/03_internal_cv.py    # D 내부 교차검증 (2코어 약 9분)
python scripts/04_external_eval.py  # 외부 평가 (약 9분)
python scripts/06_posthoc_checks.py # 사후 진단
```

스크립트는 번호 순서대로 실행한다. 각 스크립트는 앞 단계 출력만 읽는다.

## 진행 상황

- [x] 데이터 다운로드·검증, 공통 특징 매핑 ([results/data_check.md](results/data_check.md), [docs/decisions.md](docs/decisions.md))
- [x] C: Praat 특징 추출 ([results/extraction_check.md](results/extraction_check.md))
- [x] ① D 내부 교차검증, ② D→B, ③ D→C, ④ 표준화 비교, 비교 분석 A→B·C ([docs/results_2026-12-08.md](docs/results_2026-12-08.md))
- [x] 지표 계산, 피험자 단위 부트스트랩 신뢰구간
- [ ] 그림·중간 발표

## 구조

```
scripts/            실행 단계 (번호 순서)
  00_download_data.py       다운로드 + 체크섬
  01_build_tables.py        A·B 정리 표, C 녹음 목록, 데이터 확인 보고서
  02_extract_features_c.py  C에서 Praat로 특징 추출
  03_internal_cv.py         ① D 내부 교차검증
  04_external_eval.py       ② D→B, ③ D→C, ④ 표준화 비교, A 비교 분석
  05_figures.py             (예정) 결과 표·그림
  06_posthoc_checks.py      결과를 본 뒤의 원인 진단 (탐색)
  07_b_within_site.py       B 안에서 NHR·HNR 유무 비교 (탐색)
  08_drop_jitter_abs.py     jitter_abs를 뺀 D 모델 → B (탐색)
src/pdvoice/        여러 스크립트가 같이 쓰는 코드 (데이터 로드, 모델, 지표, 부트스트랩)
tests/              지표 계산 검증 (불일치율, 녹음 쌍 생성 등)
notebooks/          탐색용. 최종 결과는 scripts/로 다시 만든다
results/            스크립트가 만드는 산출물 (커밋함)
  data_check.md
  tables/           지표·신뢰구간 csv
  figures/          발표용 그림
docs/               사람이 쓰는 기록 (결정 기록 등)
data/               로컬 전용, 커밋 안 함 (raw/ interim/ processed/)
```
