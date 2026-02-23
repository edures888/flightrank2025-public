Attempt for [Kaggle FlightRank 2025](https://www.kaggle.com/competitions/aeroclub-recsys-2025)

---

`initial.ipynb` notebook with limited time and compute ran with conservative set of 70+ features on Kaggle 30GB memory resulted in private leaderboard score of ~0.493 (273/579)
Postmortem efforts (all other files) raised private score to 0.531 (competition winner achieved 0.544):
- Feature engineering include ideas from the winners' writeups
  - 170+ features, ~100GB peak memory -> 0.51 - 0.52 score
  - 280+ features, ~140GB peak memory -> ~0.53 score
- Trying PCA
- Debugging index misalignments, feature calculation bugs
(Also negative hard mining from initial notebook showed no performance boost)

Learnings:
- Importance and scale of handcrafted features in classical decision trees compared to deep learning
- Time-based train-validation split provided far more accurate public data cross validation, given the context of recommender ranking task coupled with the fact that the entire train-test split spans May-November and November-January respectively
- For groupwise ranking task, aggregating features within group is apparent, but that led to the forgetting of crafting features around the high cardinality categories like companyID, profileId, carriers, routes etc. Though deep learning was not employed to learn embeddings, adding features that represent user and item information as in traditional recommender tasks provide significant informational value.
- Raw feature diversity more important than intuition-based feature pruning in the beginning
- If including as many features as possible, adding high feature dropout / L1 regularization for sparsity 
- Handling feature distributions for decision trees, determine linear scaling vs logarithmic scaling from mean, std, quartiles statistics then applying any log transformations appropriately if shrinking range does not significantly reduce variance

Features that seemed to give a significant boost to performance:
- Adding features on entity based distances from their respective selected distribution seemed like a good idea, compared to the statistics on the distribution of all selected and unselected candidates but this causes the decision tree to overfit very easily when relying too much on these features, leading to fast train ndcg convergence but poor valid ndcg scores
- Narrowing features to distribution of selected options and calculating distances from each group's selected distribution seem to degrade valid ndcg, as a result of overfitting and over-reliance on these features