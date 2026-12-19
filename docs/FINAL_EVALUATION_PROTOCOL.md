# Proposition de protocole final indépendant

Cette proposition définit le cadre d’un futur corpus. Aucun cas final n’a été sélectionné, ouvert ni évalué.

## Constitution et séparation des usages

- Confier la collecte et les références à une personne ou équipe indépendante du développement. Utiliser des sources autorisées, dont les licences permettent l’évaluation et la conservation des preuves. Pour les modèles à préentraînement opaque, privilégier des graphiques nouveaux ou privés et consigner les limites de la preuve d’absence d’exposition.
- Pour chaque graphique, consigner la provenance, la date, le document source, la famille visuelle et la licence. Auditer son usage pour entraînement, sélection de modèle, choix de prompts, développement, débogage et évaluations antérieures CV, DePlot et QA. Écarter le corpus P2.3 et les données déjà utilisées.
- Détecter les fichiers identiques par SHA-256 des octets et des pixels décodés. Utiliser des empreintes perceptuelles ou une recherche de voisins pour proposer des quasi-doublons et valider ces candidats à la main. Grouper rendus d’une même table, gabarits et sources apparentées avant affectation aux partitions.
- Figer les strates et les effectifs avant la mesure. Couvrir barres verticales/horizontales, séries uniques/multiples, groupées/empilées, petites valeurs et zéros, axes tronqués ou non linéaires, densité OCR, contrastes, unités et mises en page. Inclure courbes et types hors périmètre si l’objectif est de mesurer plusieurs moteurs et leurs abstentions. Consigner les supports absents selon la version évaluée.

## Validation et scellement des références

- Faire annoter indépendamment les types, axes, graduations et unités, catégories, séries, valeurs, zéros, boîtes/points et cas illisibles. Réconcilier une double annotation humaine et arbitrer les désaccords avec une troisième lecture. Tracer les sources et l’incertitude de référence.
- Définir un schéma identique pour CV et DePlot, avec clés logiques, séries non ambiguës, valeurs, unités et cas d’abstention. Définir à l’avance une politique vérifiable d’extraction et de conversion d’unités. Réserver les unités inconnues aux métriques d’identité. Figer par type de graphique et unité les tolérances absolues et relatives, le traitement des zéros et l’arrondi, établis d’après la résolution et l’usage du tableau.
- Constituer des questions QA de lecture, comparaison, agrégation et raisonnement, ainsi que des cas non répondables. Valider la réponse, les cellules justificatives, la règle d’arrondi et les variantes de formulation. Séparer QA sur table de vérité (diagnostic) et QA de bout en bout (réponse depuis l’image).
- Sceller et hacher les références, les questions et la partition avant la mesure. Ne livrer aux moteurs que les entrées autorisées, sans identifiants révélant les réponses. Documenter tout accès au jeu scellé.

## Exécution et publication

1. Figer les révisions CV, poids, adaptateurs DePlot, prompts, moteur QA, dépendances, matériel et politique de routage. Fixer les métriques principales et les analyses secondaires. Les variantes choisies après consultation sont évaluées sur un second lot scellé.
2. Exécuter CV et DePlot sur les mêmes images, puis QA sur leurs sorties selon le protocole. Écrire et hacher tous les exports, latences, erreurs et abstentions avant ouverture des références.
3. Mesurer classification, détection et transcription OCR sur leurs annotations validées. Pour les tableaux, publier couverture, précision et F1 d’identité, part comparable, exactitude sous tolérance et erreurs par unité. Pour QA, publier exactitude par famille de questions, précision des abstentions et validité des cellules justificatives. Ajouter latence, ressources et couverture par strate.
4. Rapporter les effectifs et dénominateurs, avec incertitude par bootstrap groupé par source ou graphique. Sceller les résultats et publier les limites. Réserver un lot distinct pour mesurer les changements issus des erreurs du corpus final.
