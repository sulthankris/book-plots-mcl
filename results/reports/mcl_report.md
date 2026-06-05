# MCL Book Clustering Report

Generated: `2026-05-24 09:31:37`

## Executive Summary

The first run over-fragmented the graph: high inflation and a sparse top-k graph produced many singleton clusters. The tuned run uses lower inflation, a wider top-k neighborhood, a slightly lower cosine cutoff, and gentler pruning. This produces more interpretable non-singleton clusters while avoiding the giant-cluster collapse seen with overly low inflation.

| Metric | Value |
| --- | --- |
| MCL backend | numpy |
| Torch device | n/a |
| Books | 1000 |
| TF-IDF features | 12422 |
| Clusters | 100 |
| Largest cluster | 42 |
| Median cluster size | 8.000 |
| Singleton rate | 0.0% |
| Grouped-book rate | 100.0% |
| MCL iterations | 24 |
| Total MCL iteration time | 0.519s |
| First-genre purity | 39.9% |
| All-genre purity | 56.7% |
| Broad-genre purity | 68.5% |
| Broad-genre purity without singletons | 68.5% |

## Tuned Parameters

| Parameter | Value |
| --- | --- |
| sample_size | 1000 |
| k | 40 |
| min_similarity | 0.04842187093065904 |
| expansion_power | 2 |
| inflation_power | 1.556512098992253 |
| prune_threshold | 4.339926674306287e-06 |
| max_iter | 35 |
| convergence_tol | 1e-05 |
| cluster_threshold | 0.0001 |
| self_loop_weight | 0.75 |
| graph_mode | dense |
| merge_small_clusters | True |
| min_merged_cluster_size | 4 |
| min_merge_score | 0.0 |
| merge_centroid_weight | 0.5 |
| merge_graph_weight | 0.15 |
| merge_genre_weight | 0.35 |
| merge_graph_affinity_mode | max |

## Raw MCL vs Merged Clusters

| Output | Clusters | Largest | Median | Singletons | Grouped | Broad Purity No Singletons | Objective |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw MCL | 204 | 39 | 3.000 | 4.3% | 95.7% | 70.1% | 0.8083 |
| Merged thematic | 100 | 42 | 8.000 | 0.0% | 100.0% | 68.5% | 0.8562 |

## Merge Settings

| Setting | Value |
| --- | --- |
| merge_enabled | True |
| min_cluster_size | 4 |
| min_merge_score | 0.0 |
| merge_weights | {'centroid': 0.5, 'graph': 0.15, 'genre': 0.35} |
| graph_affinity_mode | max |
| original_cluster_count | 204 |
| merged_cluster_count | 100 |
| candidate_small_cluster_count | 104 |
| merged_small_cluster_count | 104 |
| unmerged_small_cluster_count | 0 |
| mean_merge_score | 0.26016411488033975 |

## Parameter Comparison

| Run | Books | k | Inflation | Min Sim | Clusters | Singletons | Grouped | Largest | Broad Purity No Singletons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000_default_no_merge | 1000 | 20 | 2.0 | 0.05 | 768 | 65.9% | 34.1% | 10 | 81.4% |
| 1000_tuned_no_merge | 1000 | 40 | 1.6 | 0.04 | 353 | 17.0% | 83.0% | 37 | 74.0% |
| torch_cuda | 1000 | 40 | 1.556512098992253 | 0.04842187093065904 | 100 | 0.0% | 100.0% | 42 | 68.5% |
| results | 1000 | 40 | 1.556512098992253 | 0.04842187093065904 | 100 | 0.0% | 100.0% | 42 | 68.5% |

![Tuning comparison](figures/tuning_comparison.png)

## Graphics

![Cluster size distribution](../figures/cluster_sizes.png)

![Top cluster sizes](figures/top_cluster_sizes.png)

![Broad genre distribution](figures/broad_genre_distribution.png)

![Runtime per iteration](../figures/runtime_per_iteration.png)

![Nonzeros per iteration](../figures/nonzeros_per_iteration.png)

![TF-IDF 2D projection](../figures/tfidf_2d.png)

## Largest Clusters

| Cluster | Size | Top Broad Genres | Sample Titles |
| --- | --- | --- | --- |
| 3 | 42 | Speculative (15), Literary/Drama (8), Children/YA (5) | Camilla; The Scorpion God; The Day of the Owl; Fat City; The Prince |
| 31 | 40 | Speculative (35), Literary/Drama (16), Religion/Myth (1) | Cradle; Fossil; Woken Furies; Pushing Ice; Telempath |
| 5 | 28 | Speculative (18), Literary/Drama (15) | Directive 51; The Shepherdess and the Chimney Sweep; Tree: A Life Story; The Simulacra; Exultant |
| 81 | 27 | Literary/Drama (14), Speculative (7), Horror (3) | The Glass Bead Game; L'Abbe C; The Aleph; A Gentle Creature; Hell House |
| 69 | 24 | Literary/Drama (15), Children/YA (12), Mystery/Thriller (4) | Wayside School Gets A Little Stranger; Original Stories from Real Life; Cecilia; The Man of Feeling; Sense and Sensibility |
| 0 | 20 | Mystery/Thriller (13), Literary/Drama (9), Speculative (5) | The Appeal; Canal de la Reina; Split Images; The Valley of Fear; Innocent Graves |
| 66 | 19 | Speculative (11), Literary/Drama (7) | The Illearth War; Heroes of the Valley; Hinds' Feet on High Places; Philoctetes; The Third Part of the Pilgrim's Progress |
| 22 | 18 | Literary/Drama (8), Children/YA (5), Speculative (3) | Mystery; The Soul of a New Machine; The Sparagus Garden; Disclosure; The Brooklyn Follies |
| 48 | 18 | Speculative (13), Literary/Drama (8), Children/YA (7) | Ender's Game; Dragon Sword and Wind Child; The Mines of Bloodstone; Junk; Storm Dragon |
| 16 | 18 | Speculative (14), Children/YA (8) | Crookedstar's Promise; Return to Del; The Sight; Babylon 5: Dark Genesis - The Birth of the Psi Corps; The Tide Knot |

## Interpretation

Genre purity is reported three ways because CMU metadata is multi-label and unevenly ordered. The broad-genre, no-singletons score is the fairest quick diagnostic for this prototype: it ignores trivial singleton purity and gives credit when a cluster is coherent at a family level such as Speculative, Mystery/Thriller, or Children/YA.

This remains a TF-IDF baseline. It is useful for CPU timing, graph construction behavior, and interpretable nearest-neighbor clusters, but it will miss semantic similarity when summaries use different vocabulary.
