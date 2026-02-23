from sklearn import set_config
from datetime import datetime
import matplotlib
from memory_profiler import profile
from preprocess import get_base_dataframe, run_preprocessing
from features import build_features
from train_eval import cross_validate, refit_full_train
from utils import print_config, read_debug_df, reduce_memory_usage, is_contiguous, monitor_index_changes, sanity_check, add_ranks
from config import Config
import gc
import os
import pandas as pd

if not Config.IS_NB: matplotlib.use('Agg')
set_config(transform_output="pandas")
print_config()
# get_ipython().run_line_magic('load_ext', 'memory_profiler')

drop_cols = [
    'legs1_segments0_baggageAllowance_weightMeasurementType',
    'l0s-1_arrival_match_search_to_dst',
    'legs1_segments0_seatsAvailable',
]

if __name__ == '__main__':
    if Config.CV: 
        if os.path.exists(Config.train_cache_path):
            train_df = pd.read_parquet(Config.train_cache_path)
            if Config.DEBUG: train_df = read_debug_df(train_df, full=False)
        else:
            train_df = get_base_dataframe(test=False)
            train_df = run_preprocessing(train_df)
            train_df = build_features(train_df, cv=True)
            if not Config.DEBUG: train_df.to_parquet(Config.train_cache_path, index=None)
        
        # drop_cols += [c for c in train_df.columns if c.endswith('percentile_from_selected')]
        # drop_cols += [c for c in train_df.columns if c.endswith('_mean_all')]
        drop_cols = [c for c in drop_cols if c in train_df.columns]
        if drop_cols: train_df = train_df.drop(drop_cols, axis=1)
        cross_validate(train_df)
        del train_df; gc.collect()
        
    if Config.REFIT:
        full_df = None
        if os.path.exists(Config.full_cache_path):
            full_df = pd.read_parquet(Config.full_cache_path)
            if Config.DEBUG: full_df = read_debug_df(full_df, full=True)
            full_df = full_df.drop(drop_cols, axis=1)
        else:
            full_df = get_base_dataframe(full=True)
            full_df = run_preprocessing(full_df)
            full_df = build_features(full_df, cv=False)
            if not Config.DEBUG: full_df.to_parquet(Config.full_cache_path, index=None)
        
        drop_cols = [c for c in drop_cols if c in full_df.columns]
        if drop_cols: full_df = full_df.drop(drop_cols, axis=1)
        refit_full_train(full_df)
