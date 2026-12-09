| Model Key | Architecture Name | HuggingFace ID | Embedding Dim | Parameter Count (M) | Pooling Strategy | Query Prefix | Passage Prefix | Raw Index Size (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | Multilingual MiniLM (Proposed) | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 384 | 117.7 | Mean | None | None | 12.74 |
| DistilUSE | DistilUSE v2 | sentence-transformers/distiluse-base-multilingual-cased-v2 | 512 | 135.2 | Mean | None | None | 16.98 |
| mBERT | Multilingual BERT | google-bert/bert-base-multilingual-cased | 768 | 177.9 | Attention-Mask Aware Mean | None | None | 25.47 |
| LaBSE | LaBSE | sentence-transformers/LaBSE | 768 | 470.9 | Mean | None | None | 25.47 |
| E5-Small | Multilingual E5 Small | intfloat/multilingual-e5-small | 384 | 117.6 | Mean | 'query: ' | 'passage: ' | 12.74 |
