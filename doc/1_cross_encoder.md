# Bi-Encoder vs Cross-Encoder : Mécanique interne et Reranking dans un pipeline RAG

Ce document détaille le fonctionnement technique des deux architectures utilisées pour la recherche et le classement de documents (Retrieval & Reranking) dans notre pipeline RAG juridique.

---

## 1. Le Bi-Encoder (Recherche initiale rapide)

Le **Bi-Encoder** (ex: `all-MiniLM-L6-v2`) encode la question et les documents **séparément** dans un même espace vectoriel.

### Architecture et fonctionnement
```text
Question ──► [ Encodeur ] ──► Vecteur Q (384 dims) ──┐
                                                     ├──► Similarité Cosinus (Q · C) = Score
Chunk    ──► [ Encodeur ] ──► Vecteur C (384 dims) ──┘