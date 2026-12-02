# Questions d'entretien – RAG Professionnel

> Antisèche complète. Toutes les questions issues des phases 0 à 4, avec réponses corrigées.
> Format : **Question** → Réponse attendue en entretien.

---

## Phase 0 – Cadrage & Setup

**Q1. Pourquoi pinner les versions dans `requirements.txt` plutôt que `langchain>=0.3` ?**

> Si tu écris `langchain>=0.3`, pip peut installer `langchain 0.4.0` le lendemain quand une nouvelle version sort. Cette version peut avoir changé une API, cassé une fonction, ou introduit un nouveau conflit de dépendances. Ton collègue clone le repo 3 mois plus tard, fait `pip install -r requirements.txt`, et le projet ne marche plus sans que personne ait touché au code. Pinner avec `==` garantit que tout le monde, sur toutes les machines, travaille avec exactement le même environnement.

---

**Q2. Tu as eu des conflits entre `sentence-transformers`, `transformers` et `huggingface-hub`. Comment tu expliques ce type de conflit ?**

> `sentence-transformers`, `transformers` et `huggingface-hub` sont trois packages développés par des équipes différentes. Chacun déclare les versions des autres qu'il accepte. Le problème : `transformers 4.x` exigeait `huggingface-hub < 1.0`, mais `ragas` via `datasets` exigeait `huggingface-hub >= 1.31`. Ces deux contraintes sont mathématiquement incompatibles — aucune version de `huggingface-hub` ne peut satisfaire les deux en même temps. C'est ce qu'on appelle un *diamond dependency conflict* : deux packages tirent la même dépendance dans des directions opposées. La solution a été de passer à `transformers 5.x` qui lève cette contrainte.

---

**Q3. Pourquoi le fichier `.env` ne doit jamais être commité dans Git, même dans un repo privé ?**

> Un repo privé aujourd'hui peut devenir public par erreur (`git push` sur le mauvais remote, fork accidentel). De plus, l'historique Git est permanent — même si tu supprimes le fichier dans un commit suivant, la clé reste visible dans les commits précédents. Des outils automatiques comme `truffleHog` ou `gitleaks` scannent GitHub en continu à la recherche de clés exposées. Une clé API volée peut générer des coûts en quelques minutes. La règle absolue : les secrets vont dans `.env` (hors Git), jamais dans le code.

---

## Phase 1 – Données

**Q1. Pourquoi 53% de vos paires Q/R sont sans réponse ?**

> Dans CUAD, chaque contrat est interrogé sur 41 types de clauses. Toutes les clauses ne sont pas présentes dans chaque contrat. Les paires unanswerable représentent les clauses absentes — elles sont précieuses pour évaluer la capacité du RAG à refuser de répondre plutôt qu'halluciner. En production juridique, un refus explicite est toujours préférable à une hallucination.

---

**Q2. Vous avez 510 documents mais 26 632 exemples dans votre dataset — comment expliquez-vous cette différence ?**

> Le format SQuAD répète le texte complet du contrat (le `context`) pour chaque question. Les 26 632 lignes du fichier JSON ne représentent que 510 contrats uniques. Avant d'indexer dans ChromaDB, on déduplique pour n'ingérer chaque contrat qu'une seule fois. Indexer les 26 632 paires dupliquées biaiserait le retrieval : un document avec 50 Q/R aurait 50× plus de chunks qu'un document avec 5 Q/R.

---

**Q3. Qu'est-ce que l'alpha ratio et pourquoi l'utilisez-vous ?**

> L'alpha ratio mesure la proportion de caractères alphabétiques dans un texte. Un ratio faible (< 0.60) indique souvent un texte avec beaucoup de tableaux, de numéros de page, ou d'artefacts d'extraction PDF. Sur CUAD, 96.3% des documents passent ce seuil — le corpus est de très bonne qualité. C'est un indicateur rapide de qualité textuelle sans avoir à lire chaque document manuellement.

---

**Q4. Pourquoi le chunking est-il obligatoire sur ce corpus ?**

> La longueur moyenne d'un document est 13 141 tokens estimés, et 50.6% des contrats dépassent 8 192 tokens (limite typique d'un LLM). Sans chunking, on ne peut pas passer le document entier au modèle. Et même si on pouvait, on ne veut pas : le RAG consiste à retrouver les passages *pertinents*, pas à donner tout le document. Le chunking est à la fois une contrainte technique et une décision architecturale.

---

**Q5. Sur CUAD, la longueur médiane est 8 286 tokens et la moyenne est 13 141 tokens — ces deux chiffres sont très écartés. Qu'est-ce que ça indique, et quelle conséquence concrète ça a sur la stratégie de chunking ?**

> L'écart important entre médiane et moyenne indique une distribution asymétrique à droite (right-skewed) : la majorité des contrats sont modérément longs, mais une minorité de contrats très longs tire la moyenne vers le haut. Le document le plus long fait 338 211 chars (~84k tokens), soit 10× la médiane. Cette asymétrie a deux conséquences concrètes sur le chunking :
>
> 1. **On ne peut pas utiliser un chunk_size unique calibré sur la moyenne.** Un chunk_size de 1024 tokens donne ~13 chunks pour un document médian (raisonnable), mais ~82 chunks pour le document le plus long — ce qui dilue le signal dans l'index et dégrade la precision@k.
> 2. **Le flag `is_long_doc` est utile.** On peut appliquer une stratégie différente aux documents > 8 192 tokens (chevauchement plus grand, séparateurs sémantiques plutôt que caractères) et laisser les documents courts avec une stratégie simple.
>
> En pratique, la médiane est le bon indicateur pour calibrer chunk_size, pas la moyenne, précisément parce qu'elle est robuste aux valeurs extrêmes.

---

## Phase 2 – Ingestion

**Q1. Pourquoi SHA-256 sur le `context` entier et pas sur le `title` ?**

> Le même titre peut désigner deux versions différentes d'un contrat (amendements). Le `context` est la source de vérité : même contenu = même document. Dans CUAD, on a détecté exactement ce cas : ADUROBIOTECH existe sous deux noms de fichiers mais c'est le même contrat — SHA-256 l'a correctement identifié comme doublon.

---

**Q2. Pourquoi ne pas indexer directement les 26 632 paires Q/R ?**

> Duplication massive → biais retrieval. Le vector store retournerait des passages du même contrat 50 fois au lieu de 50 contrats différents. Le recall serait artificiellement élevé sur les docs populaires (beaucoup de Q/R), nul sur les rares. On indexe les **contextes uniques**, pas les paires.

---

**Q3. Pourquoi l'ordre des étapes de nettoyage est-il important ?**

> L'étape de remplacement des caractères typographiques doit venir AVANT la normalisation des espaces, car certains caractères Unicode sont des espaces non-standards (U+00A0, U+202F). Si on normalise les espaces en premier, on raterait ceux cachés derrière des guillemets ou des tirets typographiques.

---

**Q4. Pourquoi ne pas utiliser `unidecode` pour le nettoyage ?**

> `unidecode` translittère TOUT en ASCII, ce qui est trop agressif pour le juridique : il détruirait les accents dans les noms propres, les symboles §, €, les caractères spéciaux des clauses internationales. Notre approche ciblée préserve tout ce qui n'est pas explicitement problématique.

---

**Q5. Pourquoi `token_count_est = chars // 4` et pas un vrai tokenizer ?**

> Un tokenizer (tiktoken, HuggingFace) nécessite de charger un modèle pour chaque document. Sur 510 documents, l'estimation `chars // 4` est précise à ±10% pour l'anglais. On ne prend pas de décisions critiques sur cette valeur — c'est un signal d'alerte rapide, pas une mesure exacte.

---

**Q6. Pourquoi `is_long_doc` utilise le seuil 8192 tokens ?**

> 8192 tokens est la fenêtre de contexte de nombreux modèles d'embeddings (dont BGE-base). Un document dépassant ce seuil ne peut pas être encodé en un seul vecteur — il DOIT être chunké. Ce flag permet au chunker de traiter ces docs différemment si nécessaire.

---

**Q7. Pourquoi sérialiser en JSON et pas en pickle ?**

> Pickle est Python-only, non lisible, et présente des risques de sécurité (exécution arbitraire à la désérialisation). JSON est interopérable, inspecable, et versionnable (git diff lisible). Pour les grands corpus, Parquet serait plus efficace encore.

---

**Q8. Pourquoi le val set vient du split `test` CUAD et pas du `train` ?**

> Dans CUAD, la répartition train/test n'est pas faite par document mais par paire Q/R. Le même document peut avoir des questions dans les deux splits. Pour éviter que les questions du val set portent sur des passages utilisés à l'entraînement des embeddings, on prend exclusivement le split test.

---

**Q9. Tu n'indexes que 509 documents au lieu de 26 632 entrées — ne perds-tu pas de l'information utile pour le retrieval ?**

> Non, aucune information n'est perdue. Les 26 632 paires Q/R partagent seulement 509 contextes uniques — le même texte de contrat répété une fois par question. Indexer les paires brutes ne crée pas plus de contenu, ça crée de la duplication massive. Un contrat avec 50 questions aurait 50× plus de chunks qu'un contrat avec 5 questions, ce qui biaise le retrieval en sa faveur indépendamment de sa pertinence réelle. On indexe les **contextes** (l'information), pas les paires Q/R (les annotations).

---

**Q10. Ton `doc_id` est `SHA-256(context[:500])`. Deux contrats peuvent commencer par le même header boilerplate — ton identifiant n'est donc pas fiable, non ?**

> L'objection est valide en théorie. Des headers boilerplate identiques existent ("THIS AGREEMENT is made and entered into as of..."). Il faut distinguer deux usages du hash dans ce pipeline : la **déduplication** utilise `SHA-256(context complet)` dans `extractor.py` — c'est fiable à 100%. Le `doc_id` dans les métadonnées sert uniquement à la **traçabilité** (jointure entre documents, chunks, et logs d'évaluation). Là, la stabilité prime sur l'unicité absolue : si on modifie légèrement la fin d'un contrat (nettoyage supplémentaire), `SHA-256(texte complet)` change et casse toutes les jointures. Les 500 premiers chars contiennent le nom des parties et la date — suffisamment discriminants dans la pratique. En production rigoureuse, on utiliserait `(SHA-256(500 chars), title)` comme clé composite.

---

**Q11. Ta regex `^\s*\d{1,4}\s*$` supprime les numéros de page isolés. Mais elle supprime aussi des années comme `1999` ou `2024` qui apparaissent seules sur une ligne. Comment tu justifies ça ?**

> L'objection est légitime — `\s*` accepte zéro espaces, donc `1999` seul sur une ligne est bien supprimé. Le choix est défendable sur ce corpus : dans les contrats CUAD, les années apparaissent presque toujours dans un contexte de phrase ("as of January 1, 1999", "effective 2003"). Une ligne contenant uniquement une année est quasi-systématiquement un artefact de numérotation OCR, pas du contenu juridique. C'est un choix conservateur acceptable sur CUAD. En production, on renforcerait la regex pour exclure explicitement les années : `^\s*(?!19\d\d|20\d\d)\d{1,4}\s*$`.

---

**Q12. Ton gold standard vient du split `test` de CUAD, créé pour évaluer les modèles des auteurs du dataset. En l'utilisant comme val set pour tuner ton pipeline RAG, n'introduis-tu pas un biais ?**

> Le risque serait réel si le split test de CUAD avait été conçu pour évaluer un retriever — ce n'est pas le cas. Il a été créé pour évaluer des modèles d'extraction de spans (lecture compréhension). Les questions sont génériques ("Highlight the parts related to X") et les réponses sont des extraits bruts du texte — il n'y a pas d'optimisation cachée en faveur d'un retriever particulier. Le vrai biais à éviter est d'utiliser le **test set** (50 paires) pendant le tuning. Lui est verrouillé jusqu'à l'évaluation finale. Le val set (150 paires) peut être utilisé librement : c'est son rôle. La contamination val→test est l'erreur fatale, pas l'origine du dataset.

---

## Phase 3 – Chunking

**Q1. Pourquoi RecursiveCharacterTextSplitter plutôt que CharacterTextSplitter ?**

> `CharacterTextSplitter` coupe sur UN seul séparateur. Si un paragraphe dépasse `chunk_size`, il coupe au caractère sans chercher de frontière naturelle — résultat : mots coupés en deux, phrases tronquées. `RecursiveCharacterTextSplitter` descend en cascade : il essaie `\n\n`, puis `\n`, puis espace, puis caractère. Les coupures respectent toujours la frontière naturelle la plus proche. Sur des documents juridiques avec de longs paragraphes, c'est critique pour préserver l'intégrité des clauses.

---

**Q2. Comment avez-vous choisi chunk_size=1024 ?**

> Par mesure empirique, pas par intuition. J'ai testé 3 configurations (256, 512, 1024) et mesuré recall@5 sur un val set de 150 paires Q/R. Config C (1024) donne recall@5=0.633 vs 0.533 pour 512 et 0.353 pour 256. La raison : les clauses juridiques CUAD s'étendent typiquement sur 400-800 chars. Un chunk de 256 ne capture qu'un fragment — l'embedding n'a pas assez de contexte. Un chunk de 1024 contient généralement une clause complète.

---

**Q3. Votre recall@5 est 0.633 — c'est suffisant pour la production ?**

> Non, pas directement. 0.633 signifie que dans 36.7% des cas, le retriever rate la réponse. Mais c'est la **baseline** avec `all-MiniLM-L6-v2`, un modèle léger non spécialisé. L'error analysis montre que 76% des échecs viennent du signal sémantique faible entre les questions CUAD et les passages — problème d'embedding, pas de chunking. L'objectif production est recall@5 ≥ 0.80, atteint en Phase 6 avec reranking.

---

**Q4. Pourquoi avez-vous écarté les séparateurs juridiques (Config D) ?**

> Mesure : recall@5 = 0.633, identique à Config C (delta = 0.000). Seulement 23% des chunks contiennent `Section`, 3.1% `ARTICLE`. Les contrats CUAD sont trop hétérogènes. Principe Occam : à recall@5 égal, on choisit la config la plus simple. Config D introduit une complexité sans gain mesuré.

---

**Q5. Qu'est-ce que l'overlap et pourquoi 128 chars ?**

> L'overlap répète les N derniers caractères du chunk précédent au début du suivant. Il préserve le contexte de frontière — une clause qui référence "the preceding paragraph" garde ce contexte dans son chunk. 128 chars = ~32 tokens ≈ 2-3 phrases courtes. Assez pour capturer la référence, pas assez pour doubler la taille de l'index.

---

**Q6. Pourquoi mesurer recall@5 et pas precision@5 comme métrique principale ?**

> En RAG, rater la réponse (faux négatif) est fatal : le LLM hallucine ou refuse. Un faux positif dans le top-5 est gérable : le LLM peut l'ignorer s'il est bien prompté. Recall mesure la couverture — est-ce que la bonne réponse est dans les chunks récupérés ? C'est la question critique pour le retrieval.

---

## Phase 4 – Embeddings & Indexation

**Q1. Qu'est-ce qu'un hard negative et pourquoi BGE l'utilise-t-il ?**

> Un hard negative est un passage thématiquement proche de la réponse correcte mais qui ne répond pas à la question. BGE est entraîné avec des hard negatives minés sur MS-MARCO et NQ, ce qui force le modèle à discriminer des nuances sémantiques fines. MiniLM est entraîné sur des paraphrases (positifs seulement), ce qui l'adapte moins bien au retrieval asymétrique (question courte → long passage).

---

**Q2. BGE a un meilleur score MTEB que MiniLM, mais vous avez choisi MiniLM — pourquoi ?**

> Parce que MTEB ne remplace pas une mesure sur le corpus cible. Sur le val set CUAD (150 paires), MiniLM donne recall@5 = 0.633 vs 0.600 pour BGE. BGE est entraîné sur MS-MARCO et Wikipedia — hors distribution par rapport aux contrats commerciaux. Le boilerplate CUAD ("Highlight the parts related to X") crée des interférences dans l'espace BGE-768 dims. MiniLM est aussi 6× plus rapide (233s vs 1357s sur CPU). **Leçon : toujours mesurer sur son propre corpus.**

---

**Q3. Pourquoi ChromaDB PersistentClient plutôt que Client() ?**

> `chromadb.Client()` est l'API dépréciée depuis ChromaDB 0.4.x. `chromadb.PersistentClient(path=...)` est l'API recommandée depuis 0.4+. Elle crée directement une base persistante sans passer par EphemeralClient. En ChromaDB 0.5.x, `Client()` lève un avertissement de dépréciation.

---

**Q4. Pourquoi indexer par batches de 500 chunks ?**

> L'encodage de 35 357 chunks × 384 dims = ~54 MB de vecteurs float32 en mémoire. Sur CPU, l'encodeur charge ~700 MB pour le modèle + les activations intermédiaires. Les batches de 500 permettent de libérer la mémoire des activations entre chaque batch, évitant les OOM (Out Of Memory) sur des machines avec peu de RAM.

---

**Q5. Comment ChromaDB gère-t-il la métrique cosine ?**

> ChromaDB stocke des vecteurs bruts et calcule les distances à la requête lors du `similarity_search`. Pour la métrique cosine, ChromaDB retourne une distance (0 = identique, 2 = opposés). La similarité est `1 - distance`. Pour que ce calcul soit correct, les vecteurs doivent être normalisés L2 avant l'indexation — c'est pourquoi `normalize_embeddings=True` est obligatoire dans l'encodeur.

---

**Q6. Comment passer de ChromaDB à Qdrant en production, et quelles sont les limites concrètes de ChromaDB à l'échelle ?**

> **Migration** : LangChain expose une interface `VectorStore` commune. Le swap se fait en remplaçant `Chroma(...)` par `Qdrant(...)` dans `indexer.py` et `retriever.py`. Les fonctions `retrieve()` et `get_retriever()` restent identiques. Le paramètre `backend` dans `configs/retrieval.yaml` documente la cible de migration.
>
> **Limites ChromaDB à l'échelle** :
> 1. Pas de clustering : un seul processus, pas de réplication. Si le serveur tombe, l'index est indisponible.
> 2. L'index HNSW doit tenir entièrement en RAM. À 768 dims × 1M vecteurs × 4 bytes = 3 GB RAM rien que pour les vecteurs.
> 3. Pas de filtres composites avec index secondaires — les `where` complexes font un full scan.
> 4. Pas de mise à jour partielle : pour modifier un document, il faut supprimer et ré-insérer.
>
> Qdrant résout ces quatre problèmes : clustering distribué, filtres avec index dédiés, mises à jour partielles, payloads riches.

---

**Q7. Pourquoi activer le filtre intra-document dans votre retriever ?**

> Sans filtre, recall@5 = 0.127. Avec filtre `where={"title": source_title}`, recall@5 = 0.633. Toutes les questions CUAD utilisent le boilerplate "Highlight the parts related to X" — sans filtre, tous les chunks de tous les contrats apparaissent comme thématiquement similaires. En production, ce filtre est fourni par l'interface utilisateur (l'utilisateur sélectionne le contrat à interroger).

---

**Q8. Un interviewer dit : "0.127 sans filtre, c'est votre vraie performance en production". Vous répondez quoi ?**

> Ni l'un ni l'autre n'est "la vraie performance" — tout dépend du cas d'usage. 0.127 simule une recherche cross-documents où l'utilisateur interroge 509 contrats simultanément sans préciser lequel. 0.633 simule le cas d'usage réel : l'utilisateur a sélectionné un contrat et interroge ce contrat spécifiquement — c'est le workflow standard d'un outil d'analyse contractuelle. Ce qui est impardonnable, c'est de choisir la métrique flatteuse sans justification. La bonne réponse : "0.127 est correcte si le produit est une recherche cross-documents. 0.633 est correcte si l'interface contraint l'utilisateur à sélectionner un contrat. Notre product spec dit X, donc on mesure Y."

---

**Q9. Votre `get_embedding_model()` utilise un singleton global. Quels problèmes peut-il causer en production multi-thread ou multi-process ?**

> **Multi-thread** : deux threads qui appellent `get_embedding_model()` simultanément sur un modèle non encore chargé peuvent tous les deux passer le check `if model_name not in _model_registry` et charger le modèle en parallèle — double chargement, corruption potentielle du dict. Solution : un `threading.Lock()` autour du bloc de chargement.
>
> **Multi-process** (gunicorn, Celery) : chaque process a sa propre mémoire. Le singleton ne se partage pas. Si on a 4 workers FastAPI, chaque worker charge son propre modèle → 4 × 300 MB RAM pour MiniLM = 1.2 GB rien que pour les embeddings. Solution : charger le modèle dans le process parent avant le fork, ou utiliser un model server partagé (TorchServe, Triton), ou un embedding model hébergé (OpenAI, Cohere) pour éviter complètement la gestion mémoire locale.
>
> Dans le contexte de ce projet (dev local, single process), le singleton est approprié.

---

**Q10. Quelle est la différence entre `similarity_search_with_score` et `similarity_search_with_relevance_scores` dans LangChain/ChromaDB ?**

> `similarity_search_with_score` retourne la **distance brute** du backend vectoriel. Pour ChromaDB avec métrique cosine, c'est une valeur entre 0 (identique) et 2 (opposés).
>
> `similarity_search_with_relevance_scores` retourne un **score normalisé [0, 1]** via une `relevance_score_fn` configurable. Pour cosine, la transformation par défaut est `1 - distance/2`.
>
> Le code utilise un fallback car dans certaines versions de LangChain Community, la `relevance_score_fn` n'est pas correctement inférée pour ChromaDB quand on passe un client externe (au lieu de laisser LangChain créer le client lui-même) — ce qui lève une exception. Le fallback reproduit manuellement la même transformation : `score = 1.0 - distance`.

---

**Q11. L'erreur `Embedding dimension 768 does not match collection dimensionality 384` — pourquoi s'est-elle produite et comment la prévenir architecturalement ?**

> ChromaDB verrouille la dimension des vecteurs dès le premier document indexé. La collection `cuad_chunks` a été construite avec MiniLM (384 dims). Quand `test_retriever.py` a chargé BGE (768 dims) comme valeur par défaut, ChromaDB a rejeté la requête à la validation de dimension.
>
> Cause racine : le model_name n'est pas stocké dans les métadonnées de la collection, donc rien n'empêche de charger un mauvais modèle.
>
> **Prévention** : stocker le model_name dans les métadonnées à l'indexation :
> ```python
> collection_metadata = {"hnsw:space": "cosine", "embedding_model": model_name}
> ```
> Puis vérifier à la lecture :
> ```python
> stored = collection.metadata.get("embedding_model")
> if stored and stored != model_name:
>     raise ValueError(f"Model mismatch: index={stored}, requested={model_name}")
> ```
> Alternative : nommer la collection avec le modèle (`cuad_chunks_minilm` vs `cuad_chunks_bge`) — impossible de se tromper.

---

**Q12. Les messages `Failed to send telemetry event` dans les logs ChromaDB — qu'est-ce que c'est, est-ce grave, comment les supprimer ?**

> ChromaDB collecte des données de télémétrie anonymes. La version 0.5.23 a un bug : la signature de `capture()` a changé mais l'appel interne ne correspond plus → exception silencieuse loggée comme avertissement. Ce n'est pas grave, ça ne bloque aucune opération.
>
> Supprimer : passer `Settings(anonymized_telemetry=False)` dans le `PersistentClient` — ce qui est déjà fait dans `indexer.py` et `retriever.py`. Si les messages persistent malgré ce setting (bug 0.5.23), utiliser la variable d'environnement `ANONYMIZED_TELEMETRY=False` dans `.env`.

---

**Q13. Calculez la consommation mémoire pic lors de l'indexation de 35 357 chunks avec MiniLM, et expliquez pourquoi batch=500 et pas batch=5000.**

> Mémoire pic estimée :
> - Modèle MiniLM en RAM : ~300 MB (22M paramètres × 4 bytes × overhead)
> - Activations intermédiaires pour 500 chunks × ~200 tokens/chunk × hidden_size=384 : ~393 MB
> - Vecteurs de sortie batch : 500 × 384 × 4 bytes ≈ 0.75 MB
> - **Total pic ≈ 694 MB**
>
> Avec batch=5000 : activations ≈ 3 930 MB → total ~4.3 GB. Sur une machine avec 8 GB RAM partagés avec l'OS, c'est risqué.
>
> Note : `batch_size=500` dans `add_documents()` est la taille de batch ChromaDB (transactions SQLite), pas l'encodage. L'encodage utilise `batch_size=64` (paramètre sentence-transformers). Les deux paramètres contrôlent des étapes différentes du pipeline.

---

**Q14. Si vous deviez mettre ce système en production pour 100 utilisateurs simultanés, quels sont les 3 principaux bottlenecks ?**

> **1. Encodage des requêtes (latence)** : chaque requête encode la question en vecteur (~10–50ms sur CPU pour MiniLM). Avec 100 requêtes simultanées, l'encodeur devient un goulot. Solution : GPU (MiniLM sur GPU → ~1ms), embedding model hébergé (OpenAI, Cohere), ou cache d'embeddings pour les questions fréquentes.
>
> **2. ChromaDB single-process** : ChromaDB local ne supporte pas les accès concurrents depuis plusieurs processus. Solution : migrer vers Qdrant en mode serveur (Docker), qui gère la concurrence nativement.
>
> **3. Groq API rate limits** : plan gratuit ≈ 6 000 tokens/min. 100 utilisateurs × 1 000 tokens/réponse = 100 000 tokens/min nécessaires. Solution : plan payant, batching, cache des réponses (LangChain LLM cache par hash de prompt), ou modèle local Ollama pour le trafic de base.

---

**Q15. Oracle = 100% en Phase 3. Un interviewer demande : "Pourquoi vous préoccuper du recall@5 = 0.633 alors que toutes les réponses sont techniquement récupérables ?"**

> L'oracle = 100% signifie qu'il existe AU MOINS UN chunk contenant la réponse gold dans les 35 357 chunks. C'est une borne supérieure théorique qui mesure le top-∞. recall@5 mesure le top-5 — ce que le LLM reçoit réellement.
>
> L'écart oracle (100%) vs recall@5 (63.3%) est un problème de **ranking**, pas d'existence. Le retriever ne classe pas le bon chunk dans les 5 premiers, même s'il existe quelque part.
>
> Analogie : vous cherchez un livre dans une bibliothèque de 35 357 ouvrages. L'oracle dit "le livre existe dans la bibliothèque". recall@5 dit "le bibliothécaire vous apporte 5 livres — le bon est dedans ?". L'oracle ne vous aide pas si le bibliothécaire est mauvais. L'oracle est utile pour diagnostiquer : si oracle < 100%, le problème est dans le chunking. Si oracle = 100% mais recall@5 = 0.633, le problème est dans le retrieval (embedding, ranking).

---

**Q16. Votre filtre `where={"title": {"$eq": "..."}}` impose que l'utilisateur connaisse le titre exact. Comment gérer les fautes de frappe ou les titres partiels ?**

> Le filtre `$eq` est un match exact — "ACME Corp Agreement" ≠ "acme corp agreement". Solutions par ordre de complexité :
>
> 1. **Normalisation** : stocker un champ `title_normalized` en minuscules normalisé à l'indexation. Filtrer sur ce champ après normalisation de l'input. Résout casse et ponctuation.
> 2. **Recherche floue** : avant le retrieval, chercher le titre le plus proche avec `difflib.get_close_matches(input_title, known_titles, cutoff=0.8)`.
> 3. **Liste déroulante** (recommandé prod) : l'interface présente tous les titres connus à sélectionner — l'utilisateur ne tape pas le titre, il le choisit. Élimine le problème à la racine.
> 4. **Retrieval en deux passes** : retrieval global sans filtre → déduit le document source du chunk top-1 → retrieval intra-document sur ce titre. Pattern "document identification → clause extraction".

---

**Q17. Votre code charge deux modèles d'embedding dans le même processus lors de `compare_embeddings.py`. Que se passe-t-il en mémoire, et comment libérer proprement ?**

> Le `_model_registry` est un dict global au niveau du module. Les deux modèles (MiniLM + BGE) resteraient en RAM simultanément : ~300 MB + ~700 MB ≈ 1 GB. Sur 8 GB RAM, ce n'est pas critique, mais inutile si on n'utilise plus MiniLM après la comparaison.
>
> Libérer proprement : appeler `clear_model_cache()` après la phase MiniLM, avant de charger BGE. Cette fonction vide `_model_registry` et laisse le garbage collector Python récupérer la mémoire (si aucune autre référence ne pointe vers l'objet modèle).
>
> Si les scripts sont lancés comme des processus séparés (invocations `python scripts/xxx.py` distinctes), le problème ne se pose pas — chaque processus a sa propre mémoire et repart d'un registre vide.

---

**Q18. Vous mesurez recall@k avec un substring match. Quelles sont ses limites et comment le rendre plus robuste ?**

> **Limites** :
> 1. Faux négatifs sur les paraphrases : "30 days' written notice" ≠ "30 days notice period" même si le chunk est correct.
> 2. Faux positifs sur le boilerplate : "the parties" apparaît dans presque tous les chunks — une gold_answer courte sera trouvée partout.
> 3. Réponses multi-span CUAD : plusieurs `answer_start` possibles, le code ne prend que le premier span.
>
> **Versions plus robustes** :
> - **Token F1** (style SQuAD) : chevauchement de tokens entre gold et chunk. Tolère les paraphrases partielles.
> - **BM25 score** : seuil > 0.5 = hit. Plus robuste aux variations de formulation.
> - **Ancre début + fin** : vérifier que les 20 premiers ET les 20 derniers chars de la réponse sont dans le chunk — réduit les faux positifs boilerplate.
> - **Similarité cosinus** : encoder gold et chunk, similarité > 0.8 = hit. Tolère les paraphrases complètes mais risque de faux positifs thématiques.

---

## Questions transversales (attendues en entretien senior)

**Q. Quelle est la différence entre un échec de retrieval et un échec de génération ?**

> Un **échec de retrieval** : le bon passage n'est pas dans les top-k chunks retournés. Le LLM ne peut pas répondre correctement peu importe sa qualité. Solution : améliorer le chunking, les embeddings, le reranking.
>
> Un **échec de génération** : le bon passage EST dans le contexte, mais le LLM ne l'utilise pas correctement (hallucination, mauvaise interprétation, ignore le passage). Solution : améliorer le prompt, la température, le LLM.
>
> Toujours diagnostiquer en deux étapes : d'abord vérifier si le retriever trouve le bon passage, ensuite examiner ce que le LLM fait avec ce passage.

---

**Q. Qu'est-ce que le "lost in the middle" problem ?**

> Les LLMs ont tendance à mieux utiliser les informations placées au début et à la fin de leur contexte, et à ignorer celles au milieu. Sur un contexte de 10 chunks, le chunk en position 5 sera moins bien exploité que les chunks 1 et 10. Solution : limiter le nombre de chunks (top-3 ou top-5), ou réordonner les chunks par score décroissant pour mettre les plus pertinents aux extrémités.

---

**Q. Pourquoi RAG plutôt que fine-tuning pour ce cas d'usage ?**

> Le fine-tuning encode la connaissance dans les poids du modèle — il ne peut pas citer ses sources, ne peut pas être mis à jour sans ré-entraînement, et hallucine si on lui pose des questions sur des contrats absents de son dataset d'entraînement. RAG accède aux documents au moment de la requête, peut citer exactement quel contrat et quelle clause, et se met à jour simplement en ajoutant des documents à l'index. Pour un corpus juridique qui évolue (nouveaux contrats, amendements), RAG est la seule approche viable.

---

**Q. Pourquoi RAG modulaire plutôt qu'un modèle RAG end-to-end comme REALM ou RAG de Facebook ?**

> **Arguments pour le end-to-end** : retrieval et génération entraînés conjointement → le retriever apprend ce dont le générateur a réellement besoin. Pas de prompt engineering manuel.
>
> **Arguments pour l'approche modulaire** (notre choix) :
> 1. **Mise à jour de la base** : avec REALM/RAG end-to-end, si les documents changent, il faut re-fine-tuner tout le modèle. Avec notre approche, on ré-indexe ChromaDB en 5 min.
> 2. **Explicabilité** : notre pipeline retourne les chunks sources avec scores — on peut auditer exactement pourquoi une réponse a été générée. REALM est une boîte noire.
> 3. **Coût** : fine-tuner un modèle RAG end-to-end sur CUAD nécessite des GPU et des jours de calcul. Notre pipeline tourne entièrement sur CPU.
> 4. **Domaine spécialisé** : REALM et Atlas sont entraînés sur Wikipedia — hors distribution pour des contrats commerciaux.
> 5. **Contrôle du refus** : l'instruction de refus explicite dans le prompt est plus facile à tester qu'un comportement émergent d'un modèle end-to-end.
>
> Dans le juridique, l'explicabilité et la fréquence des mises à jour documentaires font pencher la balance vers l'approche modulaire.

---

*Dernière mise à jour : Phase 4 complétée — 11 nouvelles questions ajoutées (Q8–Q18)*
*À compléter : Phases 5 à 12*
