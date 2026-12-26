# Benchmark report

nsa-od 2.0.0. Regenerate with `nsa-benchmark`.

- Datasets: 15 synthetic, trained on normal samples only
- Seeds: 0, 1, 2 (data and detector)
- Settings: `n_detectors=128`, `optimization_iter=15`, other defaults
- Runs: 2025, failed: 0

Scores come from the detectors alone. The baselines show what simple methods reach on the same data.

## Mean results per model

| Rank | Model | Family | ROC AUC | Avg. precision | F1 | Fit (s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | CNSA | clustering | 0.9945 | 0.9846 | 0.7648 | 0.753 |
| 2 | MatrixNSA | real-valued | 0.9943 | 0.9845 | 0.7611 | 0.009 |
| 3 | MultiShapeNSA | shape | 0.9943 | 0.9856 | 0.7594 | 0.555 |
| 4 | NSADE | optimization | 0.9941 | 0.9836 | 0.7568 | 0.227 |
| 5 | ClonalNSA | optimization | 0.9941 | 0.9837 | 0.7624 | 0.806 |
| 6 | FtNSA | robust | 0.9937 | 0.9840 | 0.7641 | 0.027 |
| 7 | HNSAIDSA | hybrid | 0.9937 | 0.9840 | 0.7641 | 0.027 |
| 8 | NSAPSO | optimization | 0.9936 | 0.9820 | 0.7635 | 0.163 |
| 9 | BoundaryVDetector | variable-radius | 0.9935 | 0.9823 | 0.7550 | 0.031 |
| 10 | GANSA | optimization | 0.9934 | 0.9833 | 0.7576 | 0.200 |
| 11 | RENNSA | variable-radius | 0.9934 | 0.9812 | 0.7661 | 0.031 |
| 12 | GBRNSA | grid | 0.9932 | 0.9817 | 0.7593 | 0.084 |
| 13 | VDetector | variable-radius | 0.9931 | 0.9814 | 0.7606 | 0.019 |
| 14 | IVRNSA | variable-radius | 0.9931 | 0.9814 | 0.7614 | 0.063 |
| 15 | ANSA | adaptive | 0.9931 | 0.9814 | 0.7596 | 0.025 |
| 16 | ORNSA | robust | 0.9928 | 0.9765 | 0.7562 | 0.034 |
| 17 | PRR2NSA | clustering | 0.9927 | 0.9801 | 0.7712 | 0.055 |
| 18 | ODNSA | optimization | 0.9924 | 0.9800 | 0.7492 | 0.018 |
| 19 | FBNSA | boundary | 0.9923 | 0.9806 | 0.7517 | 0.014 |
| 20 | 1-NN (baseline) | baseline | 0.9919 | 0.9822 | 0.7196 | 0.001 |
| 21 | IORNSA | optimization | 0.9913 | 0.9799 | 0.7587 | 0.032 |
| 22 | BIORVNSA | variable-radius | 0.9908 | 0.9788 | 0.7515 | 0.059 |
| 23 | ChaoticNSA | optimization | 0.9908 | 0.9792 | 0.7614 | 0.086 |
| 24 | OALFBNSA | online | 0.9902 | 0.9789 | 0.7793 | 0.104 |
| 25 | NSNAD | hybrid | 0.9897 | 0.9760 | 0.7599 | 0.019 |
| 26 | NSSAC | grid | 0.9872 | 0.9776 | 0.7412 | 0.016 |
| 27 | OptimizedNSA | optimization | 0.9854 | 0.9753 | 0.7423 | 0.485 |
| 28 | DENSA | density | 0.9840 | 0.9725 | 0.7193 | 0.163 |
| 29 | OALIDetector | online | 0.9801 | 0.9721 | 0.7474 | 0.005 |
| 30 | NSAII | hybrid | 0.9797 | 0.9664 | 0.7411 | 0.014 |
| 31 | CBNSA | clustering | 0.9770 | 0.9629 | 0.7484 | 0.022 |
| 32 | HCRNSA | clustering | 0.9761 | 0.9496 | 0.7488 | 0.028 |
| 33 | IsolationForest (baseline) | baseline | 0.9736 | 0.9129 | 0.6801 | 0.044 |
| 34 | VORNSA | boundary | 0.9731 | 0.9575 | 0.7463 | 0.449 |
| 35 | EvoSeedRNSA | optimization | 0.9728 | 0.9478 | 0.7360 | 2.080 |
| 36 | RChunkNSA | binary | 0.9728 | 0.9431 | 0.8867 | 0.010 |
| 37 | AINSA | adaptive | 0.9681 | 0.9548 | 0.7424 | 0.097 |
| 38 | RRNSA | real-valued | 0.9604 | 0.9398 | 0.7281 | 0.162 |
| 39 | GFRNSA | grid | 0.9573 | 0.9472 | 0.7390 | 0.032 |
| 40 | RNSA | real-valued | 0.9423 | 0.9130 | 0.6960 | 0.134 |
| 41 | BinaryNSA | binary | 0.8985 | 0.7696 | 0.7535 | 0.045 |
| 42 | FuzzyNSA | shape | 0.8809 | 0.8188 | 0.7261 | 0.013 |
| 43 | GridNSA | grid | 0.8717 | 0.8052 | 0.6295 | 0.005 |
| 44 | AntigenNSA | density | 0.8617 | 0.8422 | 0.6505 | 0.022 |
| 45 | MNSA | ensemble | 0.8497 | 0.7238 | 0.7051 | 0.205 |

## Dataset difficulty

| Dataset | Features | Mean AUC | Best model | Best AUC |
| --- | ---: | ---: | --- | ---: |
| varied_density | 2 | 0.9294 | ORNSA | 0.9769 |
| near_blobs | 2 | 0.9440 | IsolationForest (baseline) | 0.9855 |
| nested_circles | 2 | 0.9533 | MultiShapeNSA | 0.9987 |
| high_dimensional_blobs | 10 | 0.9634 | RChunkNSA | 1.0000 |
| sine_stripe | 2 | 0.9655 | MatrixNSA | 1.0000 |
| line_manifold | 2 | 0.9703 | MatrixNSA | 1.0000 |
| anisotropic_blobs | 2 | 0.9728 | RRNSA | 0.9900 |
| two_moons | 2 | 0.9742 | NSSAC | 1.0000 |
| local_density_bridge | 2 | 0.9773 | MatrixNSA | 1.0000 |
| s_curve_3d | 3 | 0.9834 | RChunkNSA | 1.0000 |
| correlated_gaussian | 2 | 0.9862 | OptimizedNSA | 1.0000 |
| mixed_scale | 4 | 0.9862 | MatrixNSA | 0.9998 |
| ring_outliers | 2 | 0.9911 | RChunkNSA | 1.0000 |
| remote_blobs | 2 | 0.9952 | DENSA | 1.0000 |
| sparse_high_dimensional | 20 | 0.9986 | BinaryNSA | 1.0000 |

## Reading these numbers

The datasets are small, synthetic and mostly two-dimensional, so many models score close to 1.0 and small differences in rank mean little. Use your own data to choose a model.

F1 uses `predict`. Its threshold is set so that about a `contamination` share of new normal data is flagged, and `contamination` is the share of anomalies in each test set. Fit time includes the folds that set this threshold.
