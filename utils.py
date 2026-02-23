import pandas as pd
import numpy as np
import gc
import lightgbm as lgb
import xgboost as xgb
from config import Config

def reduce_memory_usage(df, cat_unique_val_ratio=1e-2):
    usage_before = df.memory_usage(deep=True).sum() / (2**30)
    # --- categoricals --- #
    cat_cols = [c for c in df.select_dtypes(exclude=["datetime64", "boolean", "number"]).columns if c not in ('selected', 'ranker_id', 'Id')]
    # can convert to category if not onehot/ordinal encoding the categories,
    # ensure ranker_id removal too
    for c in cat_cols:
        if len(df[c].unique()) * 1.0 / len(df) < cat_unique_val_ratio:
            df[c] = df[c].astype('category')
    # --- numerics --- #
    np_int_types = [np.int8, np.int16, np.int32, np.int64]
    np_float_types = [np.float32, np.float64]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    for c in numeric_cols:
        c_min, c_max = df[c].min(), df[c].max()
        c_type = str(df[c].dtypes)
        # try convert to Int
        try:
            is_int = c_type[:3] == 'int' \
                or (not df[c].isna().any() \
                    and (df[c] - df[c].astype(np.int64)).abs().sum() == 0.0)
        except pd.errors.IntCastingNaNError as e:
            print(f'Column {c}: {e}')

        if is_int:
            type_list = np_int_types
            type_info = np.iinfo
        else:
            type_list = np_float_types
            type_info = np.finfo

        for _type in type_list:
            if np.isnan(c_max) or np.isnan(c_min) \
                or (c_min > type_info(_type).min and c_max < type_info(_type).max):
                df[c] = df[c].astype(_type)
                break
    usage_after = df.memory_usage(deep=True).sum() / (2**30)
    delta = (usage_before - usage_after) / usage_before * 100
    print(f'Reduced memory by {delta:.3f}% from {usage_before:.2f} GiB to {usage_after:.2f} GiB')
    gc.collect()
    return df

    
##########
# CHECKS #
##########

def print_config():
    print('##### CONFIG #####')
    for key, value in Config.__dict__.items():
        if not key.startswith('__'):
            print(f"{key}: {value}")
    print('##################\n')
        
def monitor_index_changes(df, original_ids):
    current_ids = df['Id'].astype('int64')
    original_ids = pd.Series(original_ids).astype('int64')
    
    if len(current_ids) != len(original_ids):
        print(f"Length mismatch: Current rows ({len(current_ids)}) vs Original ({len(original_ids)}). Possible row drops/additions.")
        return False
    
    order_match = current_ids.reset_index(drop=True).equals(original_ids.reset_index(drop=True))
    if not order_match:
        # Find misalignment positions
        mismatch_idx = np.where(current_ids != original_ids)[0]
        print(f"Order mismatch detected at {len(mismatch_idx)} positions. First few: {mismatch_idx[:5]}")
        print(f"Sample current IDs: {current_ids.iloc[:5].values}")
        print(f"Sample original IDs: {original_ids.iloc[:5].values}")
                
    return order_match


def is_contiguous(df, group_col="ranker_id"):
    g = df[group_col].to_numpy()
    changes = np.flatnonzero(g[1:] != g[:-1]) + 1
    n_runs = 1 + changes.size
    n_unique = pd.unique(g).size
    already_contig = (n_runs == n_unique)
    return already_contig
    
def sanity_check(df, label):
    import matplotlib.pyplot as plt
    pd.set_option('display.width', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = [c for c in df.columns if c not in cat_cols]
    
    inf_columns = df[num_cols].columns[np.isinf(df[num_cols]).any()].tolist()
    if inf_columns:
        print(f"Columns with infinite values: {inf_columns}")
        for col in inf_columns:
            inf_count = np.isinf(df[col]).sum()
            print(f" - {col}: {inf_count} infinite values")
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        
    prof = pd.DataFrame(index=list(df))
    prof['na'] = df.isnull().sum()
    prof['unique'] = df.nunique()
    prof = pd.concat([prof, df.describe().T], axis=1)
    print(f'\n##### NUMERICALS -- {label} #####\n', prof.loc[num_cols, :])
    
    if 'ranker_id' in cat_cols: cat_cols.remove('ranker_id')
    if cat_cols:
        print(f'\n##### CATEGORICALS -- {label} #####\n')
        for col in cat_cols: print(col, len(df[col].value_counts()))

    # ax = df.hist(bins=25, figsize=(20,50), layout=(-1, 4), edgecolor="black")
    # plt.tight_layout()
    # ax[0,0].get_figure().savefig(f'{label}_numericals.png')
    # plt.close()
    # del prof; gc.collect()


####################
# FOLD PREPARATION #
####################

def refit_categories(X_tr, X_va, categorical_feature):
    UNK = '__UNK__'
    X_tr = X_tr.copy()
    X_va = X_va.copy()
    for c in categorical_feature:
        # X_tr[c] = X_tr[c].astype("string")
        # X_va[c] = X_va[c].astype("string")
        vals = pd.concat([X_tr[c], X_va[c]], ignore_index=False) \
            if Config.train_test_aggregation else X_tr[c]
        vals = vals.astype('string')
        cats = sorted(v for v in pd.unique(vals) if pd.notna(v)) + [UNK]
        unk_code = len(cats) - 1
        dtype = pd.CategoricalDtype(categories=cats, ordered=True)
        X_tr[c] = X_tr[c].astype(dtype).fillna(UNK)
        X_va[c] = X_va[c].astype(dtype).fillna(UNK)
        
        if not Config.use_count_encoding and not Config.enable_categorical: # ordinal encode
            X_tr[c] = X_tr[c].cat.codes
            X_va[c] = X_va[c].cat.codes
            X_tr[c] = X_tr[c].mask(X_tr[c] == unk_code, -1).astype('int16')
            X_va[c] = X_va[c].mask(X_va[c] == unk_code, -1).astype('int16')
    return X_tr, X_va

def get_dataset(x, grp, cats, y=None):
    if Config.use_xgboost:
        return xgb.DMatrix(x, group=grp, label=y, feature_names=list(x.columns), enable_categorical=Config.enable_categorical, nthread=Config.XGB_PARAMS['n_jobs']), None

    return lgb.Dataset(
            x,
            label=y,
            group=grp,
            feature_name=list(x.columns),
            categorical_feature=cats if Config.enable_categorical else 'auto',
            free_raw_data=False,
        ), x # LGB predict on dataframe
        
def get_time_split(dates, groups):
    '''Returns positional indexes for train/val'''
    date_col = 'requestDate'
    group_col: str = "ranker_id"
    dates = dates.copy(deep=True).dt.floor('D')
    groups = groups.copy(deep=True)
    df = pd.concat([dates.rename(date_col), groups.rename(group_col)], axis=1, ignore_index=False)
    # (errors='coerce' to surface bad rows; we validate after)
    # df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if df[date_col].isna().any(): raise ValueError(f"NaN in '{date_col}' datetime.")

    # Per-group timestamp
    group_dates = df.groupby(group_col, sort=False)[date_col].max()
    # Threshold at requested percentile of group dates
    threshold = group_dates.quantile(Config.TIME_SPLIT_TRAIN_RATIO)
    # assign and get group labels per split
    train_groups = group_dates[group_dates <= threshold].index
    val_groups   = group_dates[group_dates >  threshold].index
    # Row-index selection (preserve original order)
    mask_tr = df[group_col].isin(train_groups).to_numpy()
    mask_va = df[group_col].isin(val_groups).to_numpy()
    train_idx = mask_tr
    val_idx = mask_va
    # train_idx = pd.Index(np.flatnonzero(mask_tr)) # positions
    # val_idx   = pd.Index(np.flatnonzero(mask_va))
    # Safety: no group leakage
    assert set(train_groups).isdisjoint(set(val_groups)), 'train/val overlap'
    print('Train rows: ', train_idx.sum(), 'Val rows: ', val_idx.sum())
    train_n = Config.TRAIN_N if not Config.DEBUG else int(Config.TRAIN_N * Config.DEBUG_RATIO)
    # assert len(train_idx) + len(val_idx) == train_n
    return (train_idx, val_idx)

def prepare_fold(X, y, rid, split_idx):
    Xf, yf, rf = X.loc[split_idx], y.loc[split_idx], rid.loc[split_idx]
    # actual row-contiguous indices within each split
    # split_idx = np.argsort(rf, kind='mergesort')
    # reorder for row-contiguity
    # Xf, yf, rf = Xf.iloc[split_idx], yf.iloc[split_idx], rf.iloc[split_idx]
    sf = rf.to_frame().groupby('ranker_id', sort=False).size().to_numpy(np.int32)
    return Xf, yf, rf, sf


def prepare_hard_subset(y, group_sizes, pred, topk=10):
    y = np.asarray(y)
    group_sizes = np.asarray(group_sizes)
    pred = np.asarray(pred)
    num_rows = y.size
    num_groups = group_sizes.size

    # group ids, rather than taking object ranker_id's
    gid = np.repeat(np.arange(num_groups, dtype=np.int32), group_sizes)
    # pos_counts = np.bincount(gid, weights=(y > 0).astype(np.int32), minlength=group_sizes.size)
    # extra_pos_groups = np.where(pos_counts > 1)[0]
    # print("Groups with >1 positive:", extra_pos_groups, " (delta =", int(pos_counts.sum() - len(pos_counts)), ")")
    # no_pos_groups = np.where(pos_counts == 0)[0]
    # print("Groups with no positive:", no_pos_groups, " (delta =", int(pos_counts.sum() - len(pos_counts)), ")")

    # desc sort within groups
    order = np.lexsort((-pred, gid))
    gid = gid[order]
    y = y[order]

    pos = (y > 0)
    neg = ~pos

    # no. of negatives to take per group
    k = np.minimum(group_sizes - 1, topk) # (num_groups,)
    has_neg = (k >= min(topk, 9))
    k_per_row = np.repeat(k, group_sizes) # (num_rows,)
    has_neg_per_row = np.repeat(has_neg, group_sizes) # (num_rows,)

    # global cumulative count of negatives, 1-based
    global_neg_csum = np.cumsum(neg.astype(np.int32))
    # start of groups sorted within, i.e. rank 1
    starts = np.concatenate(([0], np.flatnonzero(gid[1:] != gid[:-1]) + 1))
    # Base/cumsum values before each group, broadcast to rows in group
    base_vals = np.empty_like(starts, dtype=np.int32)
    base_vals[0] = 0
    base_vals[1:] = global_neg_csum[starts[1:] - 1]
    base_per_row = np.repeat(base_vals, group_sizes) # (num_rows)

    neg_rank_in_group = global_neg_csum - base_per_row # 1,2,2,3,... repeat if positve

    # take positives, and negatives with rank ≤ topk
    take_sorted = has_neg_per_row & (pos | (neg & (neg_rank_in_group <= k_per_row)))
    take_idx = order[take_sorted]

    new_sizes = (k[has_neg] +1).astype(np.int32) # up to topk negatives, + 1 positive
    return take_idx, new_sizes

##############
# EVALUATION #
##############
    
def rerank(rid, flight_hash, pred, penalty=0.1):
    assert len(rid) == len(flight_hash) and len(flight_hash) == len(pred)
    pred = pd.Series(pred, index=rid.index)
    df = pd.concat([rid.rename('ranker_id'), flight_hash.rename('flight_hash'), pred.rename('pred')], axis=1)

    high = df.groupby(['ranker_id', 'flight_hash'], sort=False)['pred'].transform('max')
    pred -= (high - pred) * penalty
    return pred

def hitrate_at_3(df, y_true: pd.Series):
    sizes = df['ranker_id'].map(df['ranker_id'].value_counts())
    keep = sizes > 10
    y_true = y_true.astype(bool)
    num_groups = int(df.loc[keep, 'ranker_id'].nunique())

    hit = (df[keep].loc[y_true[keep], 'selected'] <= 3).sum()
    return 1.0 * hit / num_groups

def add_ranks(df, y_pred):
    df['pred'] = y_pred
    df['selected'] = df.groupby('ranker_id', sort=False)['pred'] \
                        .rank(method='first', ascending=False).astype('int32')
    df = df.drop('pred', axis=1)
    return df

def evaluate_preds(rid, y_true, y_pred):
    df = pd.DataFrame({'ranker_id': rid}, index=rid.index)
    df = add_ranks(df, y_pred)
    hitrate = hitrate_at_3(df, y_true)
    return hitrate


def compare_avg_distributions_over_groups(
    y_true, y_pred, r_ids, group_sizes,
    show_intra_group_z=True,
    bins=np.linspace(-3, 3, 101)  # 40 bins for z-scores
):
    def _iter_groups(arr, group_sizes):
        start = 0
        for n in group_sizes:
            end = start + n
            yield arr[start:end]
            start = end

    def _intra_group_z(x):
        x = np.asarray(x, dtype=float)
        sd = x.std(ddof=1)
        return (x - x.mean()) / (sd if sd and not np.isnan(sd) else 1.0)

    df = pd.DataFrame({'ranker_id': r_ids, 'pred': y_pred})
    y_rank = df.groupby('ranker_id', sort=False)['pred'] \
                .rank(method='first', ascending=False).to_numpy().astype(int)

    if not show_intra_group_z:
        low, high = np.percentile(y_pred, [1, 99])
        bins = np.linspace(low, high, 101)
    pooled_correct = []
    pooled_missed = []
    avg_hist_correct = np.zeros(len(bins) - 1, dtype=float)
    avg_hist_missed  = np.zeros(len(bins) - 1, dtype=float)
    n_groups_correct = 0
    n_groups_missed  = 0

    y_true = y_true.astype(bool)
    y_pred = np.asarray(y_pred)
    y_rank = np.asarray(y_rank)
    y_true_iter = _iter_groups(y_true, group_sizes)
    y_pred_iter = _iter_groups(y_pred, group_sizes)
    y_rank_iter = _iter_groups(y_rank, group_sizes)

    for y_true_g, y_pred_g, y_rank_g in zip(y_true_iter, y_pred_iter, y_rank_iter):
        correct = y_rank_g[y_true_g] <= 3
        x = _intra_group_z(y_pred_g) if show_intra_group_z else np.asarray(y_pred_g, dtype=float)

        # average "distribution over distributions": per-group normalized hist then average
        h, _ = np.histogram(x, bins=bins, density=False)
        h = h.astype(float)
        h /= h.sum()

        if correct:
            pooled_correct.append(x)
            avg_hist_correct += h
            n_groups_correct += 1
        else:
            pooled_missed.append(x)
            avg_hist_missed  += h
            n_groups_missed  += 1

    # finalize averages (avoid divide-by-zero)
    assert n_groups_correct > 0 and n_groups_missed > 0 \
            and pooled_correct and pooled_missed
    pooled_correct = np.concatenate(pooled_correct)
    pooled_missed  = np.concatenate(pooled_missed)
    avg_hist_correct /= n_groups_correct
    avg_hist_missed  /= n_groups_missed
    
    import matplotlib.pyplot as plt
    # 1) Average per-group distributions (distribution over distributions)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    plt.figure()
    plt.step(bin_centers, avg_hist_correct, where="mid", label="Correct (avg over groups)")
    plt.step(bin_centers, avg_hist_missed,  where="mid", label="Missed (avg over groups)")
    plt.title("Average within-group score distributions\n(target in top-3 vs not)")
    plt.xlabel("Group z-score" if show_intra_group_z else "Raw score")
    plt.ylabel("Average probability per bin")
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.savefig('zscores_hist.png')

    # 2) Pooled view (all items merged)
    plt.figure()
    plt.hist(pooled_correct, bins=bins, alpha=0.5, label="Correct (pooled)", density=True)
    plt.hist(pooled_missed,  bins=bins, alpha=0.5, label="Missed (pooled)",  density=True)
    plt.title("Pooled item distributions")
    plt.xlabel("Group z-score" if show_intra_group_z else "Raw score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.savefig('zscores_density.png')
    
##########
# OTHERS #
##########

def read_debug_df(df, full=False):
    n = int(Config.TRAIN_N * Config.DEBUG_RATIO)
    if full:
        k = int(Config.TEST_N * Config.DEBUG_RATIO)
        train_df = df.iloc[:n]
        test_df = df.iloc[Config.TRAIN_N:Config.TRAIN_N+k] # read after full train
        df = pd.concat([train_df, test_df], axis=0, ignore_index=False)
        df.attrs['file_path'] = Config.full_path
    else:
        df = df.head(n)
    return df

def compute_flight_hash(index, split='', path=''):
    path_map = {
        'train': Config.train_path,
        'test': Config.test_path,
        'full': Config.full_path
    }
    if not path: path = path_map[split]
    
    hash_cols = [
        'legs0_departureAt', 'legs1_departureAt', 
        'legs0_arrivalAt', 'legs1_arrivalAt', 
        'legs0_segments0_flightNumber','legs1_segments0_flightNumber'
    ]
    fn_df = pd.read_parquet(path, columns=hash_cols).astype('string')
    flight_hash = fn_df.loc[index, hash_cols].astype(str).fillna('NA').agg('_'.join, axis=1)
    del fn_df; gc.collect()
    return flight_hash

    
def extract_raw_labels():
    import json
    import os
    from tqdm import tqdm
        
    raw_json_dir = './raw'
    output_path = './labels.parquet'
    total_files = 0
    rows = []

    for filename in tqdm(os.listdir(raw_json_dir), desc='reading jsons...'):
        if not filename.endswith(".json"): continue
        total_files += 1
        path = os.path.join(raw_json_dir, filename)
        ranker_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, 'r', encoding='utf-8') as f:
            try:
                doc = json.load(f)
            except Exception as e:
                print(f"[WARN] Skipping {filename}: {e}\n")
                continue
            
            flights = doc.get('data', dict())
            if not isinstance(flights, list): flights = flights.get('$values', [])
            for _flight in flights:
                for pricing in _flight.get('pricings', []):
                    rows.append({
                        'ranker_id': ranker_id,
                        'row_id': pricing.get('ordinal', 0) + 1, # 1-indexed
                        'labels': pricing.get('labels', []),
                        'category': pricing.get('category', None),
                    })
                    
    df = pd.DataFrame(rows)
    dtypes = {
        "ranker_id": 'string',
        "labels": 'object',
        "row_id": 'int32',
        "category": 'Int32',
    }
    try:
        df = df.astype(dtypes)
    except Exception as e:
        print(f'Failed to save dtypes: {e}')
    df.to_parquet(output_path)
    print(f"Files processed: {total_files}\trows written: {len(rows)}")

def calculate_haversine_separation(lat1, lon1, lat2, lon2):
    R = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    # Haversine formula
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return R * c