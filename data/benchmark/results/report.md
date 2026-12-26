# Routing benchmark results

> **Small sample: only some test queries are labeled, so small gaps may be noise.**

Test queries: 35 labeled of 140. No tier passed on 3.

## Policies

| Policy | Pass rate (95% CI) | Avg quality | Total cost | Cost / query | Savings vs top | Cheap / mid / top | Oracle macro-F1 | Oracle accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-cheap | 77.1% (63%-91%) | 0.861 | $0.0068 | $0.000195 | 92.0% | 100% / 0% / 0% | 0.462 | 85.7% |
| always-mid | 82.9% (69%-94%) | 0.900 | $0.0211 | $0.000603 | 75.4% | 0% / 100% / 0% | 0.125 | 14.3% |
| always-top | 77.1% (63%-91%) | 0.869 | $0.0860 | $0.002457 | 0.0% | 0% / 0% / 100% | 0.000 | 0.0% |
| router-v1-rules | 77.1% (63%-89%) | 0.871 | $0.0255 | $0.000730 | 70.3% | 34% / 54% / 11% | 0.258 | 40.0% |
| router-v2-query-ml | 80.0% (66%-91%) | 0.886 | $0.0166 | $0.000474 | 80.7% | 40% / 60% / 0% | 0.449 | 48.6% |
| router-v3-rag-aware | 80.0% (66%-91%) | 0.886 | $0.0161 | $0.000459 | 81.3% | 46% / 54% / 0% | 0.493 | 54.3% |
| oracle | 91.4% (80%-100%) | 0.947 | $0.0096 | $0.000274 | 88.8% | 86% / 14% / 0% | 1.000 | 100.0% |

v3 vs v2: pass rate +0.0% (95% CI +0.0% to +0.0%), cost -3.1% (95% CI -8.6% to +0.0%). Neither difference is statistically clear on this test split.

### hotpotqa only (4 queries)

| Policy | Pass rate (95% CI) | Avg quality | Total cost | Cost / query | Savings vs top | Cheap / mid / top | Oracle macro-F1 | Oracle accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-cheap | 100.0% (100%-100%) | 1.000 | $0.0006 | $0.000141 | 92.1% | 100% / 0% / 0% | 1.000 | 100.0% |
| always-mid | 75.0% (25%-100%) | 0.875 | $0.0016 | $0.000392 | 78.1% | 0% / 100% / 0% | 0.000 | 0.0% |
| always-top | 100.0% (100%-100%) | 1.000 | $0.0072 | $0.001793 | 0.0% | 0% / 0% / 100% | 0.000 | 0.0% |
| router-v1-rules | 75.0% (25%-100%) | 0.875 | $0.0016 | $0.000392 | 78.1% | 0% / 100% / 0% | 0.000 | 0.0% |
| router-v2-query-ml | 75.0% (25%-100%) | 0.875 | $0.0013 | $0.000319 | 82.2% | 25% / 75% / 0% | 0.200 | 25.0% |
| router-v3-rag-aware | 75.0% (25%-100%) | 0.875 | $0.0011 | $0.000265 | 85.2% | 50% / 50% / 0% | 0.333 | 50.0% |
| oracle | 100.0% (100%-100%) | 1.000 | $0.0006 | $0.000141 | 92.1% | 100% / 0% / 0% | 1.000 | 100.0% |

### nexus only (29 queries)

| Policy | Pass rate (95% CI) | Avg quality | Total cost | Cost / query | Savings vs top | Cheap / mid / top | Oracle macro-F1 | Oracle accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-cheap | 72.4% (55%-86%) | 0.833 | $0.0058 | $0.000200 | 92.0% | 100% / 0% / 0% | 0.453 | 82.8% |
| always-mid | 82.8% (69%-97%) | 0.897 | $0.0179 | $0.000617 | 75.2% | 0% / 100% / 0% | 0.147 | 17.2% |
| always-top | 72.4% (55%-90%) | 0.841 | $0.0722 | $0.002489 | 0.0% | 0% / 0% / 100% | 0.000 | 0.0% |
| router-v1-rules | 75.9% (62%-90%) | 0.862 | $0.0223 | $0.000769 | 69.1% | 41% / 45% / 14% | 0.315 | 48.3% |
| router-v2-query-ml | 79.3% (62%-93%) | 0.879 | $0.0137 | $0.000472 | 81.0% | 45% / 55% / 0% | 0.515 | 55.2% |
| router-v3-rag-aware | 79.3% (62%-93%) | 0.879 | $0.0134 | $0.000461 | 81.5% | 48% / 52% / 0% | 0.542 | 58.6% |
| oracle | 89.7% (76%-100%) | 0.936 | $0.0086 | $0.000296 | 88.1% | 83% / 17% / 0% | 1.000 | 100.0% |

### nexus-hard only (2 queries)

| Policy | Pass rate (95% CI) | Avg quality | Total cost | Cost / query | Savings vs top | Cheap / mid / top | Oracle macro-F1 | Oracle accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-cheap | 100.0% (100%-100%) | 1.000 | $0.0005 | $0.000230 | 93.1% | 100% / 0% / 0% | 1.000 | 100.0% |
| always-mid | 100.0% (100%-100%) | 1.000 | $0.0016 | $0.000825 | 75.2% | 0% / 100% / 0% | 0.000 | 0.0% |
| always-top | 100.0% (100%-100%) | 1.000 | $0.0067 | $0.003328 | 0.0% | 0% / 0% / 100% | 0.000 | 0.0% |
| router-v1-rules | 100.0% (100%-100%) | 1.000 | $0.0016 | $0.000825 | 75.2% | 0% / 100% / 0% | 0.000 | 0.0% |
| router-v2-query-ml | 100.0% (100%-100%) | 1.000 | $0.0016 | $0.000825 | 75.2% | 0% / 100% / 0% | 0.000 | 0.0% |
| router-v3-rag-aware | 100.0% (100%-100%) | 1.000 | $0.0016 | $0.000825 | 75.2% | 0% / 100% / 0% | 0.000 | 0.0% |
| oracle | 100.0% (100%-100%) | 1.000 | $0.0005 | $0.000230 | 93.1% | 100% / 0% / 0% | 1.000 | 100.0% |

## Do retrieval features help?

Cross-validated on the training split with v3's model family (random_forest). Lower log loss is better.

| Feature set | Log loss | Macro-F1 | Accuracy | Utility |
| --- | --- | --- | --- | --- |
| query only | 0.860 | 0.363 | 0.579 | 0.853 |
| query + scores | 0.865 | 0.348 | 0.553 | 0.852 |
| query + dispersion | 0.860 | 0.377 | 0.605 | 0.855 |
| retrieval only | 0.928 | 0.232 | 0.355 | 0.822 |
| all features | 0.866 | 0.350 | 0.566 | 0.841 |

Permutation importance (rise in held-out log loss when the feature is shuffled):

| Feature | Importance |
| --- | --- |
| v2_p_mid | +0.0134 |
| lex_comma_count | +0.0106 |
| v2_p_cheap | +0.0103 |
| query_word_count | +0.0051 |
| lex_word_count | +0.0029 |
| query_char_len | +0.0026 |
| lex_comparisons | +0.0010 |
| mean_topk_score | +0.0008 |
| top1_score | +0.0007 |
| lex_question_words | +0.0005 |
| doc_entropy | +0.0004 |
| unique_doc_count | +0.0001 |
| min_topk_score | +0.0001 |
| lex_is_chitchat | +0.0000 |
| lex_conjunctions | -0.0000 |
| lex_sentence_count | -0.0003 |
| doc_dispersion | -0.0004 |
| score_gap_1_k | -0.0005 |
| v2_p_top | -0.0007 |
| lex_conditionals | -0.0008 |
| lex_avg_word_len | -0.0010 |
| std_topk_score | -0.0017 |
| score_entropy | -0.0020 |
| context_token_estimate | -0.0022 |
| lex_digit_tokens | -0.0022 |
| score_gap_1_2 | -0.0032 |
