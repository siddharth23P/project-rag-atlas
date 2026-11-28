# Chunk ablation comparison

Generated: 2026-11-28T10:04:18.750468+00:00

```
doc_id=arxiv:1706.03762  embed=text-embedding-3-small  allow_draft=True  primary_k=5

strategy_id                                 n    R@5    P@5    MRR    R@3   R@10
----------------------------------------------------------------------------------
recursive_v1_c2800_o350_std                23  0.929  0.257  0.625  0.607  0.929
section_aware_v1_c2800_o350_std            31  0.893  0.214  0.875  0.786  1.000
recursive_v1_c1600_o200_std                36  0.893  0.271  0.770  0.667  0.929

LOCKED default: recursive_v1_c2800_o350_std
Lock `recursive_v1_c2800_o350_std` as default (Recall@5=0.929, Precision@5=0.257, MRR=0.625; compared against section_aware_v1_c2800_o350_std, recursive_v1_c1600_o200_std). Decision uses draft gold + quote remapping; re-confirm after human approval.
```
