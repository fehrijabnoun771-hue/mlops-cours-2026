# Benchmark de latence — lapd-crime-clearance, modèle v13

1000 appels par backend, après 10 appels de chauffe · x86_64 · Python 3.12.15

| Backend | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---|---|
| sklearn_pipeline | 13.385 | 21.747 | 27.302 |
| onnx_python | 0.106 | 0.321 | 0.420 |
| onnx_batch_100 | 0.558 | 0.959 | 2.384 |

Accélération ONNX vs scikit-learn (P50, 1 ligne) : x126.1
