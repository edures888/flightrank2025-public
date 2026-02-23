class Config:
    ##### Toggles #####
    # DEBUG = False
    DEBUG = True
    mpath = None
    CV = True
    # CV = False
    REFIT = True
    # REFIT = False
    LOCAL = True
    IS_NB = False
    # mpath = '/kaggle/input/10_09_35/other/default/1/10-09_35_ranker.pkl'
    TRAIN_N = 18145372
    TEST_N = 6897776
    DEBUG_RATIO = 0.01
    TIME_SPLIT_TRAIN_RATIO = 0.5 if DEBUG else 0.8
    # TIME_SPLIT_TRAIN_N = 14935989
    
    ##### Ablations #####
    use_time_split = True
    use_flight_hash = True
    use_id_aggregation = True
    use_extended_base_features = True # more aggregation on base features
    use_extended_entity_aggregation = True
    use_xgboost = True
    train_test_aggregation = True
    rule_based_rerank = True
    use_count_encoding = True
    use_group_selected_aggregation = False
    enable_categorical = False
    use_pca = True

    ##### Constants #####
    RANDOM_STATE = 37
    train_path = './train.parquet' if LOCAL else '/kaggle/input/aeroclub-recsys-2025/train.parquet'
    test_path = './test.parquet' if LOCAL else '/kaggle/input/aeroclub-recsys-2025/test.parquet'
    full_path = './full.parquet' if LOCAL else '/kaggle/input/flightrank-full/full.parquet'
    airport_iata_path = './airports.csv' if LOCAL else '/kaggle/input/global-airports-iata-icao-timezone-geo/airports.csv'
    labels_path = './labels.parquet' if LOCAL else '/kaggle/input/flightrank-labels/labels.parquet'
    train_cache_path = './train_cache.parquet'
    full_cache_path = './full_cache.parquet'

    ##### MODEL PARAMS #####
    NUM_BOOST_ROUNDS = 200 if DEBUG else 1500
    XGB_PARAMS = {
        "tree_method": "auto" if not enable_categorical else "hist",
        "learning_rate": 0.03,
        "max_depth": 15,
        "min_child_weight": 10,
        "subsample": 0.95,
        "colsample_bytree": 0.4,
        "gamma": 0.01,
        "lambda": 50.0,
        "alpha": 0.1,
        "objective": "rank:ndcg", #"rank:pairwise"
        "eval_metric": "ndcg@3",
        "seed": RANDOM_STATE,
        "n_jobs": 10,
        "device": "cpu", # "cpu",
        # 'monotone_constraints': {
        #     'hash_rank_legs0_segmentCounts': -1,
        #     'hash_rank_totalPrice': -1,
        # }
    }
    
    LGB_PARAMS = {
        'learning_rate': 0.03,
        "max_depth": 3 if DEBUG else 12,
        "num_leaves": 2**8-1,
        "boosting_type": "gbdt",
        'objective': "lambdarank",
        'metric': 'ndcg',
        "ndcg_eval_at": [3],
        "feature_fraction": 0.8,
        "bagging_fraction": 0.9,
        "bagging_freq": 3,
        "lambda_l1": 50.0,
        "lambda_l2": 0.1,
        "min_child_samples": 10,
        "min_gain_to_split": 0.001,
        "device_type": "cpu",
        "num_threads": 10,
        "random_state": RANDOM_STATE,
        "verbosity": -1 if DEBUG else 1,
        'monotone_constraints_method': 'intermediate',
        'monotone_penalty': 0.1,
        'monotone_constraints': {
            # 'hash_rank_legs0_segmentCounts': -1,
            'hash_rank_totalPrice': -1,
        },
        # "lambdarank_truncation_level": 10,
        # "deterministic": True,
        # "max_bin": 512,
        #"device_type": "gpu",
    }
    
