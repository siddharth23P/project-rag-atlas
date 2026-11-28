# Chunk ablation comparison

Generated: 2026-11-28T10:21:37.222449+00:00

```
doc_id=arxiv:1706.03762  embed=text-embedding-3-small  allow_draft=True  primary_k=5

strategy_id                                 n    R@5    P@5    MRR    R@3   R@10
----------------------------------------------------------------------------------
recursive_v1_c2800_o350_std                23  0.929  0.257  0.625  0.607  0.929
section_aware_v1_c2800_o350_std            31  0.893  0.214  0.875  0.786  1.000
recursive_v1_c1600_o200_std                36  0.893  0.271  0.770  0.667  0.929
fixed_v1_c2800_o350_std                    17  0.774  0.229  0.713  0.702  0.929
recursive_v1_c1000_o150_std                49  0.929  0.257  0.746  0.655  0.929
recursive_v1_c2800_o0_std                  23  0.929  0.243  0.649  0.750  0.929
paragraph_v1_c2800_o0_std                  23  0.929  0.243  0.649  0.750  0.929
section_aware_v1_c1600_o0_std              43  0.857  0.214  0.852  0.821  0.964

LOCKED default: recursive_v1_c1000_o150_std
Lock `recursive_v1_c1000_o150_std` as default (Recall@5=0.929, Precision@5=0.257, MRR=0.746; compared against recursive_v1_c2800_o350_std, section_aware_v1_c2800_o350_std, recursive_v1_c1600_o200_std, fixed_v1_c2800_o350_std, recursive_v1_c2800_o0_std, paragraph_v1_c2800_o0_std, section_aware_v1_c1600_o0_std). Decision uses draft gold + quote remapping; re-confirm after human approval.
```
