# BERT eval summary (`arxiv:1810.04805`)

Locked strategy: `agentic_v1_c1000_o0_std` · embed: `text-embedding-3-small` · n=13 approved

| k | Recall@k | Precision@k | MRR@k |
|--:|---------:|------------:|------:|
| 3 | 0.538 | 0.205 | 0.308 |
| 5 | 0.846 | 0.185 | 0.381 |
| 10 | 0.923 | 0.108 | 0.405 |

RAGAS (secondary, judge=`gpt-4.1-mini`): context_recall=1.000 · context_precision=0.806 · faithfulness=0.981 · answer_relevancy=0.946 (n_scored=13, n_errors=6)

Full run artifact (local/gitignored): `data/runs/arxiv_1810.04805/20261128T132340Z_arxiv_1810.04805_agentic_v1_c1000_o0_std.json`
