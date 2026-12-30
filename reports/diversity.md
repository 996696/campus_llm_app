# 选做A：推荐结果的多样性 / 新颖性 / 社交同质化

- 口径：R(drop_noise=True) (320, 60)，按用户 8:2 留出（seed=42），Rtr 非零 4110 / Rte 非零 916；每用户取未读 Top-10。
- 指标定义：P@10 命中留出集；类目覆盖数 = Top-10 不同类目个数（满分 5）；ILD = 1 − 物品两两余弦相似度均值（物品向量为 Rtr 列向量）；Novelty = 平均 −log2(p_j)，p_j 为物品 j 在 Rtr 交互数占比（均匀基准 log2(60)=5.907 bits）；social_overlap = Top-10 落在社交好友 Rtr 已交互物品中的比例。
- 与 reports/recommend.json 对账：all_match=True

| 模型 | P@10 | 类目覆盖数 | ILD | 新颖度(bits) | 社交圈重合度 | 耗时(s) |
|---|---|---|---|---|---|---|
| Popularity(热门基线) | 0.1112 | 3.00±0.34 | 0.6009±0.0261 | 5.608±0.054 | 0.7178±0.2404 | 0.0 |
| ItemKNN(topk=30) | 0.1875 | 2.67±0.97 | 0.5244±0.0535 | 5.844±0.139 | 0.8491±0.1962 | 0.0 |
| MF(k=16, epochs=40) | 0.1506 | 3.57±0.87 | 0.5979±0.0548 | 5.927±0.134 | 0.7491±0.2295 | 0.88 |
| SocialMF(alpha=0.6, beta=5, 冷保护) | 0.1531 | 3.55±0.90 | 0.5966±0.0563 | 5.924±0.134 | 0.7656±0.2214 | 1.11 |

## Top-10 内各类目占比

| 模型 | 二手交易 | 失物招领 | 社团活动 | 讲座信息 | 课程资料 |
|---|---|---|---|---|---|
| Popularity(热门基线) | 0.254 | 0.270 | 0.003 | 0.468 | 0.004 |
| ItemKNN(topk=30) | 0.221 | 0.240 | 0.138 | 0.295 | 0.107 |
| MF(k=16, epochs=40) | 0.209 | 0.224 | 0.175 | 0.175 | 0.217 |
| SocialMF(alpha=0.6, beta=5, 冷保护) | 0.209 | 0.227 | 0.172 | 0.176 | 0.215 |

## 排名

- P@10：ItemKNN(topk=30) > SocialMF(alpha=0.6, beta=5, 冷保护) > MF(k=16, epochs=40) > Popularity(热门基线)
- 新颖度：MF(k=16, epochs=40) > SocialMF(alpha=0.6, beta=5, 冷保护) > ItemKNN(topk=30) > Popularity(热门基线)
- ILD：Popularity(热门基线) > MF(k=16, epochs=40) > SocialMF(alpha=0.6, beta=5, 冷保护) > ItemKNN(topk=30)
- 类目覆盖：MF(k=16, epochs=40) > SocialMF(alpha=0.6, beta=5, 冷保护) > Popularity(热门基线) > ItemKNN(topk=30)

## 结论

1. 精度：ItemKNN(topk=30) 最高（P@10=0.1875）；SocialMF 0.1531、MF 0.1506、ItemKNN 0.1875、Popularity 0.1112。
2. 新颖度（越高越不偏向热门，均匀基准 log2(60)=5.907 bits）：MF(k=16, epochs=40) 最高（5.927 bits），SocialMF 5.924、ItemKNN 5.844、Popularity 5.608 最低（最偏热门）。
3. 列表内多样性 ILD：Popularity(热门基线) 最高（0.6009），ItemKNN(topk=30) 最低（0.5244）；MF 0.5979、SocialMF 0.5966。
4. 类目覆盖数（Top-10 不同类目个数，满分 5）：MF(k=16, epochs=40) 最高（3.57）；SocialMF 3.55、MF 3.57、ItemKNN 2.67（最低，推荐最集中）、Popularity 3.00。
5. 社交圈重合度 social_overlap（Top-10 落在好友已交互物品中的比例）：ItemKNN 0.8491 最高，SocialMF 0.7656，MF 0.7491，Popularity 0.7178 最低。
6. 对 ItemKNN：精度最高（0.1875）但代价明显——ILD 最低（0.5244）、类目覆盖最低（2.67）、社交圈重合度最高（0.8491），即线上默认的 ItemKNN 推荐「准而窄」，高度集中在同类目与好友圈已读内容。
7. 对 SocialMF：相对无社交正则的 MF，P@10 0.1506→0.1531（+0.0025），social_overlap 0.7491→0.7656（+0.0165），ILD 0.5979→0.5966（-0.0013），新颖度 5.927→5.924 bits，类目覆盖 3.57→3.55：社交正则只是小幅提高了好友圈重合度，并未显著牺牲多样性，也谈不上把推荐强烈收紧到社交圈内；真正「社交圈内同质」最明显的是 ItemKNN（0.8491）。

![fig_diversity](../figures/fig_diversity.png)
