# Mécanique Technique du Reranking : Précision vs Recall Brut

Ce document explique techniquement pourquoi l'ajout d'une étape de **Reranking (Cross-Encoder)** après une recherche vectorielle (**Bi-Encoder**) améliore la qualité du contexte envoyé au LLM (`Precision@5` / `Recall@5`), tout en laissant le **Recall brut** (`Recall@20`) mathématiquement inchangé.

---

## 1. Architecture du Pipeline en Deux Étapes (Retrieve & Rerank)

```text
[ Base ChromaDB : 35 357 chunks ]
               │
               ▼  Étape 1 : Bi-Encoder (Similarité Cosinus rapide)
[ Top-20 candidats sélectionnés ]  ◄── Définit le Recall@20 (plafond indépassable)
               │
               ▼  Étape 2 : Cross-Encoder (Attention croisée mot-à-mot)
[ Réorganisation (Tri) des 20 candidats ]
               │
               ▼  Troncature (Cut-off k=5)
[ Top-5 chunks envoyés au LLM ]    ◄── Définit la Precision@5 et le Recall@5