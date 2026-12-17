# Benchmark report

nsa-test-lab 1.0.0. Regenerate with `nsa-benchmark`.

- Datasets: 15 synthetic, trained on normal samples only
- Seeds: 0, 1, 2 (data and detector)
- Settings: `n_detectors=128`, `optimization_iter=15`, other defaults
- Runs: 2025, failed: 0

Scores come from the detectors alone. The baselines show what simple methods reach on the same data.

## Mean results per model

| Rank | Model | Family | ROC AUC | Avg. precision | F1 | Fit (s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | MNSA | ensemble | 0.9952 | 0.9868 | 0.6522 | 0.022 |
| 2 | CNSA | clustering | 0.9945 | 0.9846 | 0.6586 | 0.132 |
| 3 | MultiShapeNSA | shape | 0.9943 | 0.9856 | 0.6897 | 0.096 |
| 4 | NSADE | optimization | 0.9941 | 0.9836 | 0.6765 | 0.042 |
| 5 | ClonalNSA | optimization | 0.9941 | 0.9837 | 0.6703 | 0.143 |
| 6 | FtNSA | robust | 0.9937 | 0.9840 | 0.6115 | 0.006 |
| 7 | HNSAIDSA | hybrid | 0.9937 | 0.9840 | 0.6115 | 0.006 |
| 8 | NSAPSO | optimization | 0.9936 | 0.9820 | 0.6746 | 0.030 |
| 9 | BoundaryVDetector | variable-radius | 0.9935 | 0.9823 | 0.6492 | 0.006 |
| 10 | GANSA | optimization | 0.9934 | 0.9833 | 0.6765 | 0.036 |
| 11 | ODNSA | optimization | 0.9934 | 0.9809 | 0.6817 | 0.027 |
| 12 | RENNSA | variable-radius | 0.9934 | 0.9812 | 0.6750 | 0.007 |
| 13 | GBRNSA | grid | 0.9932 | 0.9817 | 0.6801 | 0.016 |
| 14 | VDetector | variable-radius | 0.9931 | 0.9814 | 0.6817 | 0.004 |
| 15 | IVRNSA | variable-radius | 0.9931 | 0.9814 | 0.6817 | 0.013 |
| 16 | NSSAC | online | 0.9931 | 0.9814 | 0.6817 | 0.005 |
| 17 | ORNSA | robust | 0.9928 | 0.9765 | 0.6735 | 0.007 |
| 18 | PRR2NSA | clustering | 0.9927 | 0.9801 | 0.6463 | 0.012 |
| 19 | FBNSA | boundary | 0.9923 | 0.9806 | 0.6556 | 0.004 |
| 20 | 1-NN (baseline) | baseline | 0.9919 | 0.9822 | 0.7196 | 0.001 |
| 21 | IORNSA | optimization | 0.9913 | 0.9799 | 0.6520 | 0.007 |
| 22 | OALIDetector | online | 0.9911 | 0.9820 | 0.4058 | 0.003 |
| 23 | BIORVNSA | variable-radius | 0.9908 | 0.9788 | 0.6746 | 0.011 |
| 24 | ChaoticNSA | optimization | 0.9908 | 0.9792 | 0.6820 | 0.015 |
| 25 | ANSA | adaptive | 0.9902 | 0.9780 | 0.6753 | 0.010 |
| 26 | OALFBNSA | online | 0.9902 | 0.9789 | 0.6990 | 0.022 |
| 27 | NSNAD | hybrid | 0.9897 | 0.9760 | 0.6841 | 0.004 |
| 28 | AntigenNSA | density | 0.9884 | 0.9766 | 0.6696 | 0.016 |
| 29 | OptimizedNSA | optimization | 0.9854 | 0.9753 | 0.7039 | 0.084 |
| 30 | DENSA | density | 0.9840 | 0.9725 | 0.6955 | 0.030 |
| 31 | NSAII | hybrid | 0.9797 | 0.9664 | 0.6866 | 0.004 |
| 32 | CBNSA | clustering | 0.9770 | 0.9629 | 0.6928 | 0.005 |
| 33 | AINSA | adaptive | 0.9763 | 0.9621 | 0.6886 | 0.046 |
| 34 | HCRNSA | clustering | 0.9761 | 0.9496 | 0.6819 | 0.006 |
| 35 | IsolationForest (baseline) | baseline | 0.9736 | 0.9129 | 0.6801 | 0.045 |
| 36 | VORNSA | boundary | 0.9731 | 0.9575 | 0.5631 | 0.077 |
| 37 | EvoSeedRNSA | optimization | 0.9728 | 0.9478 | 0.7024 | 0.415 |
| 38 | RChunkNSA | binary | 0.9728 | 0.9431 | 0.8579 | 0.004 |
| 39 | RRNSA | real-valued | 0.9604 | 0.9398 | 0.6950 | 0.029 |
| 40 | GFRNSA | grid | 0.9573 | 0.9472 | 0.6384 | 0.006 |
| 41 | RNSA | real-valued | 0.9423 | 0.9130 | 0.6744 | 0.026 |
| 42 | BinaryNSA | binary | 0.8985 | 0.7696 | 0.7491 | 0.010 |
| 43 | FuzzyNSA | shape | 0.8809 | 0.8188 | 0.7169 | 0.003 |
| 44 | GridNSA | grid | 0.8717 | 0.8052 | 0.6267 | 0.002 |
| 45 | MatrixNSA | grid | 0.8665 | 0.7818 | 0.7689 | 0.003 |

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

F1 uses `predict`, whose threshold flags a `contamination` share of the clean training data. That causes false alarms here, so F1 is low even where the ranking is perfect.
