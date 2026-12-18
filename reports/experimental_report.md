# Benchmark report

nsa-od 1.1.0. Regenerate with `nsa-benchmark`.

- Datasets: 15 synthetic, trained on normal samples only
- Seeds: 0, 1, 2 (data and detector)
- Settings: `n_detectors=128`, `optimization_iter=15`, other defaults
- Runs: 2025, failed: 0

Scores come from the detectors alone. The baselines show what simple methods reach on the same data.

## Mean results per model

| Rank | Model | Family | ROC AUC | Avg. precision | F1 | Fit (s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | MNSA | ensemble | 0.9952 | 0.9868 | 0.7706 | 0.113 |
| 2 | CNSA | clustering | 0.9945 | 0.9846 | 0.7648 | 0.747 |
| 3 | MultiShapeNSA | shape | 0.9943 | 0.9856 | 0.7594 | 0.556 |
| 4 | NSADE | optimization | 0.9941 | 0.9836 | 0.7568 | 0.222 |
| 5 | ClonalNSA | optimization | 0.9941 | 0.9837 | 0.7624 | 0.797 |
| 6 | FtNSA | robust | 0.9937 | 0.9840 | 0.7641 | 0.027 |
| 7 | HNSAIDSA | hybrid | 0.9937 | 0.9840 | 0.7641 | 0.027 |
| 8 | NSAPSO | optimization | 0.9936 | 0.9820 | 0.7635 | 0.166 |
| 9 | BoundaryVDetector | variable-radius | 0.9935 | 0.9823 | 0.7550 | 0.031 |
| 10 | GANSA | optimization | 0.9934 | 0.9833 | 0.7576 | 0.196 |
| 11 | ODNSA | optimization | 0.9934 | 0.9809 | 0.7615 | 0.157 |
| 12 | RENNSA | variable-radius | 0.9934 | 0.9812 | 0.7661 | 0.031 |
| 13 | GBRNSA | grid | 0.9932 | 0.9817 | 0.7593 | 0.084 |
| 14 | VDetector | variable-radius | 0.9931 | 0.9814 | 0.7606 | 0.019 |
| 15 | IVRNSA | variable-radius | 0.9931 | 0.9814 | 0.7614 | 0.064 |
| 16 | NSSAC | online | 0.9931 | 0.9814 | 0.7606 | 0.019 |
| 17 | ORNSA | robust | 0.9928 | 0.9765 | 0.7562 | 0.033 |
| 18 | PRR2NSA | clustering | 0.9927 | 0.9801 | 0.7712 | 0.053 |
| 19 | FBNSA | boundary | 0.9923 | 0.9806 | 0.7517 | 0.014 |
| 20 | 1-NN (baseline) | baseline | 0.9919 | 0.9822 | 0.7196 | 0.001 |
| 21 | IORNSA | optimization | 0.9913 | 0.9799 | 0.7587 | 0.032 |
| 22 | OALIDetector | online | 0.9911 | 0.9820 | 0.7588 | 0.010 |
| 23 | BIORVNSA | variable-radius | 0.9908 | 0.9788 | 0.7515 | 0.059 |
| 24 | ChaoticNSA | optimization | 0.9908 | 0.9792 | 0.7614 | 0.085 |
| 25 | ANSA | adaptive | 0.9902 | 0.9780 | 0.7654 | 0.055 |
| 26 | OALFBNSA | online | 0.9902 | 0.9789 | 0.7793 | 0.104 |
| 27 | NSNAD | hybrid | 0.9897 | 0.9760 | 0.7599 | 0.019 |
| 28 | AntigenNSA | density | 0.9884 | 0.9766 | 0.7546 | 0.077 |
| 29 | OptimizedNSA | optimization | 0.9854 | 0.9753 | 0.7423 | 0.478 |
| 30 | DENSA | density | 0.9840 | 0.9725 | 0.7193 | 0.162 |
| 31 | NSAII | hybrid | 0.9797 | 0.9664 | 0.7411 | 0.014 |
| 32 | CBNSA | clustering | 0.9770 | 0.9629 | 0.7484 | 0.022 |
| 33 | AINSA | adaptive | 0.9763 | 0.9621 | 0.7581 | 0.254 |
| 34 | HCRNSA | clustering | 0.9761 | 0.9496 | 0.7488 | 0.028 |
| 35 | IsolationForest (baseline) | baseline | 0.9736 | 0.9129 | 0.6801 | 0.044 |
| 36 | VORNSA | boundary | 0.9731 | 0.9575 | 0.7463 | 0.447 |
| 37 | EvoSeedRNSA | optimization | 0.9728 | 0.9478 | 0.7360 | 2.043 |
| 38 | RChunkNSA | binary | 0.9728 | 0.9431 | 0.8867 | 0.010 |
| 39 | RRNSA | real-valued | 0.9604 | 0.9398 | 0.7281 | 0.161 |
| 40 | GFRNSA | grid | 0.9573 | 0.9472 | 0.7390 | 0.032 |
| 41 | RNSA | real-valued | 0.9423 | 0.9130 | 0.6960 | 0.137 |
| 42 | BinaryNSA | binary | 0.8985 | 0.7696 | 0.7535 | 0.048 |
| 43 | FuzzyNSA | shape | 0.8809 | 0.8188 | 0.7261 | 0.013 |
| 44 | GridNSA | grid | 0.8717 | 0.8052 | 0.6295 | 0.005 |
| 45 | MatrixNSA | grid | 0.8665 | 0.7818 | 0.7751 | 0.009 |

## Dataset difficulty

| Dataset | Features | Mean AUC | Best model | Best AUC |
| --- | ---: | ---: | --- | ---: |
| varied_density | 2 | 0.9324 | ORNSA | 0.9769 |
| near_blobs | 2 | 0.9476 | IsolationForest (baseline) | 0.9855 |
| nested_circles | 2 | 0.9628 | MultiShapeNSA | 0.9987 |
| high_dimensional_blobs | 10 | 0.9637 | RChunkNSA | 1.0000 |
| sine_stripe | 2 | 0.9723 | FBNSA | 1.0000 |
| anisotropic_blobs | 2 | 0.9755 | RRNSA | 0.9900 |
| line_manifold | 2 | 0.9779 | BoundaryVDetector | 1.0000 |
| local_density_bridge | 2 | 0.9788 | FBNSA | 1.0000 |
| s_curve_3d | 3 | 0.9824 | RChunkNSA | 1.0000 |
| two_moons | 2 | 0.9845 | FBNSA | 1.0000 |
| mixed_scale | 4 | 0.9870 | PRR2NSA | 0.9994 |
| correlated_gaussian | 2 | 0.9878 | AntigenNSA | 1.0000 |
| ring_outliers | 2 | 0.9969 | RChunkNSA | 1.0000 |
| remote_blobs | 2 | 0.9983 | DENSA | 1.0000 |
| sparse_high_dimensional | 20 | 0.9987 | BinaryNSA | 1.0000 |

## Reading these numbers

The datasets are small, synthetic and mostly two-dimensional, so many models score close to 1.0 and small differences in rank mean little. Use your own data to choose a model.

F1 uses `predict`. Its threshold is set so that about a `contamination` share of new normal data is flagged, and `contamination` is the share of anomalies in each test set. Fit time includes the folds that set this threshold.
