import lightgbm as lgb
import xgboost as xgb
import pickle
import gc
import time
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import GroupKFold
from config import Config
from features import add_entity_feature_aggregations, pca_transform
from utils import add_ranks, compute_flight_hash, get_dataset, compare_avg_distributions_over_groups, evaluate_preds, get_time_split, is_contiguous, prepare_fold, refit_categories, rerank, sanity_check
import matplotlib.pyplot as plt

def _train_predict(d_tr, d_va, X_va=None, test=False):
    print('\n##### TRAINING #####')
    if Config.use_xgboost:
        evals = [(d_tr, 'train')]
        if not test: evals += [(d_va, "valid")]
        evals_result = {}
        xgb.set_config(verbosity=2)

        ranker = xgb.train(
            params=Config.XGB_PARAMS,
            dtrain=d_tr,
            num_boost_round=Config.NUM_BOOST_ROUNDS,
            evals=evals,
            evals_result=evals_result,
            early_stopping_rounds=500 if not test else None,
            verbose_eval=100 if not test else None,
            maximize=True if not test else None,
            # callbacks=callbacks,
        )

        impt = ranker.get_score(importance_type="gain")
        impt_df = pd.DataFrame(
            [{"feature": k, "importance": v} for k, v in impt.items()]
        ).sort_values('importance', ascending=False)
        print('##### INFERENCE #####')
        pred = ranker.predict(d_va)
    else:
        evals_result = {}
        callbacks = [
            lgb.early_stopping(stopping_rounds=500),
            lgb.log_evaluation(100),
            lgb.record_evaluation(evals_result)
        ]
        params = Config.LGB_PARAMS
        if 'monotone_constraints' in params:
            constraints = Config.LGB_PARAMS.get('monotone_constraints', {})
            params['monotone_constraints'] = [
                constraints.get(k, 0) for k in X_va.columns.tolist()
            ]
        ranker = lgb.train(
            params,
            d_tr,
            num_boost_round=Config.NUM_BOOST_ROUNDS,
            valid_sets=[d_va] if not test else None,
            valid_names=["valid"] if not test else None,
            callbacks=callbacks if not test else None,
        )
        impt = ranker.feature_importance(importance_type="gain")
        feature_names = ranker.feature_name()
        impt_df = pd.DataFrame({"feature": feature_names, "importance": impt}) \
                    .sort_values("importance", ascending=False)
        
        if not test:
            for metric in list(evals_result['valid'].keys()):
                lgb.plot_metric(evals_result, metric=metric)
                plt.savefig(f"lgb_{metric}.png")

        print('\n##### INFERENCE #####')
        pred = ranker.predict(X_va)
    
    print(impt_df.to_string())

    dt = datetime.now().strftime('%d-%H:%M')
    model_path = f'{dt}_ranker.pkl'
    with open(model_path, "wb") as fout:
        pickle.dump(ranker, fout)
        
    return pred

def cross_validate(train_df):  
    remaining_cols = [c for c in train_df.columns if c not in ('selected', 'ranker_id', 'Id')]
    X, y = train_df.loc[:, remaining_cols], train_df.loc[:, 'selected']
    groups = train_df.loc[:, 'ranker_id']
    
    fold_scores = []
    # single split with before and after split-date for train-val
    splits = [get_time_split(X['requestDate'], groups)]
    X = X.drop('requestDate', axis=1); gc.collect()

    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr, grp_tr, size_tr = prepare_fold(X, y, groups, tr_idx)
        X_va, y_va, grp_va, size_va = prepare_fold(X, y, groups, va_idx)
        print('Train groups: ', len(size_tr), 'Val groups: ', len(size_va), 'Features: ', len(X_tr.columns))

        categorical_feature = list(X_tr.select_dtypes(include=['category']).columns)
        if not Config.use_count_encoding: X_tr, X_va = refit_categories(X_tr, X_va, categorical_feature)
        gc.collect()
        
        sanity_check(X_tr, 'train_input')
        sanity_check(X_va, 'val_input')
        # assert X_va.index.equals(grp_va.index)
        
        d_tr, _ = get_dataset(X_tr, size_tr, categorical_feature, y=y_tr)
        del X_tr; del y_tr; del size_tr; gc.collect()
        d_va, X_va = get_dataset(X_va, size_va, categorical_feature, y=y_va)
        gc.collect()

        start = time.time()
        pred = _train_predict(d_tr, d_va, X_va=X_va, test=False)
        print(f'Fit took {time.time() - start} seconds')
        score = evaluate_preds(grp_va, y_va, pred)
        print(f'Stage 1: Hitrate@3 = {score:.5f}')
        if Config.rule_based_rerank:
            initial_score = score
            flight_hash = compute_flight_hash(grp_va.index, split='train')
            pred = rerank(grp_va, flight_hash, pred)
            score = evaluate_preds(grp_va, y_va, pred)
            print(f'Rerank: Hitrate@3 = {initial_score} + {score-initial_score} = {score}')
            
        fold_scores.append(score)
        print(f'Fold {fold+1} - took {time.time() - start} seconds')

        # get distribution of scores for each group, misclassified or not
        compare_avg_distributions_over_groups(y_va, pred, grp_va, size_va)
        compare_avg_distributions_over_groups(y_va, pred, grp_va, size_va, show_intra_group_z=False)

    print(f"CV HitRate@3 = {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")


def refit_full_train(full_df):
    train_n = Config.TRAIN_N
    if Config.DEBUG: train_n = int(Config.DEBUG_RATIO*train_n)
    train_df, test_df = full_df.iloc[:train_n].copy(), full_df.iloc[train_n:].copy()
    del full_df; gc.collect()
    test_df.drop('selected', axis=1, inplace=True)

    submission_df = test_df[['Id', 'ranker_id']].copy()
    remaining_cols = [c for c in train_df.columns if c not in ('selected', 'ranker_id', 'Id')]
    X_tr, y_tr = train_df.loc[:, remaining_cols], train_df.loc[:, 'selected']
    grp_tr = train_df.loc[:, 'ranker_id']
    X_te, grp_te = test_df.loc[:, remaining_cols], test_df.loc[:, 'ranker_id']
    del train_df; del test_df; gc.collect()
    # no need time split
    if 'requestDate' in X_tr.columns:
        X_tr.drop('requestDate', axis=1, inplace=True)
        X_te.drop('requestDate', axis=1, inplace=True)
    
    size_tr = grp_tr.to_frame().groupby('ranker_id', sort=False).size().to_numpy(np.int32)
    size_te = grp_te.to_frame().groupby('ranker_id', sort=False).size().to_numpy(np.int32)
    assert is_contiguous(pd.DataFrame({'ranker_id': grp_tr})); gc.collect()
    
    categorical_feature = list(X_tr.select_dtypes(include=['category']).columns)
    if not Config.use_count_encoding: X_tr, X_te = refit_categories(X_tr, X_te, categorical_feature)
    gc.collect()
    # assert monitor_index_changes(X_te, gt_ids, verbose=True)
    sanity_check(X_te, 'test_input')
    assert X_te.index.equals(grp_te.index)
    d_tr, _ = get_dataset(X_tr, size_tr, categorical_feature, y=y_tr)
    del X_tr; del size_tr; del y_tr; gc.collect()
    d_te, X_te = get_dataset(X_te, size_te, categorical_feature)
    del size_te; gc.collect()

    start = time.time()
    pred = _train_predict(d_tr, d_te, X_va=X_te, test=True)
    if Config.rule_based_rerank:
        flight_hash = compute_flight_hash(grp_te.index, split='full')
        pred = rerank(grp_te, flight_hash, pred)
    
    print(f'Fit took {time.time() - start} seconds')
    
    submission_df = add_ranks(submission_df, pred)
    assert all([c in submission_df.columns for c in ('Id', 'ranker_id', 'selected')])
    submission_df.to_csv(f'{datetime.now().strftime("%d-%H:%M")}_submission.csv', index=False)
        