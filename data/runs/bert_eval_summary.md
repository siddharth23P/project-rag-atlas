# BERT eval summary (`arxiv:1810.04805`)

Locked strategy: `agentic_v1_c1000_o0_std` · embed: `text-embedding-3-small` · n=13 approved  
From-lock index · **minimal rematch** (dropped redundant coverage gold on `bert_q01` / `bert_q11`)

Coverage-heavy formal gold: several questions still cite coverage carve ids when natural windows omit the span — cross-paper @k is **not** 1:1 comparable to Attention’s ablation table.

| k | Recall@k | Precision@k | MRR@k |
|--:|---------:|------------:|------:|
| 3 | 0.538 | 0.179 | 0.308 |
| 5 | 0.846 | 0.169 | 0.381 |
| 10 | 0.962 | 0.100 | 0.405 |

RAGAS (secondary, judge=`gpt-4.1-mini`): context_recall=1.000 · context_precision=0.812 · faithfulness=0.981 · answer_relevancy=0.898 (n_scored=13, n_errors=6)

Full run artifact (local/gitignored): `data/runs/arxiv_1810.04805/20261128T133840Z_arxiv_1810.04805_agentic_v1_c1000_o0_std.json`
