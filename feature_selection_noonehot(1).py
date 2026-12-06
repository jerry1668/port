# -*- coding: utf-8 -*-
"""
特征选择组合比较：四种排名 × 五个预测模型，分别报告20个组合。
各组合独立按自身CV平均F1选择N*，完全并列取较小N；不跨模型平均、不自动选冠军。
外层5折/内层3折；完整开发集再用5折确定各组合最终N*；独立测试单独报告。
原始类别+时间组联合分层、seed=42、20%留出、基础参数、无SMOTE、阈值0.5保留。
删除外部独热展开：一项原始预测变量始终占输入的一列。
XGBoost原生类别；FT/TabNet类别嵌入；TabPFN显式类别索引；RF与LASSO整数编码。
不进行缺失值填补；编码词表和缩放只在当前训练部分拟合，验证/测试新类别映射到保留代码0。
保留全特征对照、预测记录、95%CI、缓存续跑和稳定性分析。
补充检验保留Boruta-SHAP–TabPFN为固定参考，不代表程序选定的最佳搭配。
新增外层五折实际选择稳健性：Nogueira主指标、Jaccard、入选频率和N*分布。
新增外层表只做结果汇总，不重新训练，不影响每个组合N*的选择。
默认结果目录：原输出目录/per_combination_no_onehot_outer_stability。
旧去独热版数据/权重/训练配置/环境完全一致时，可验证后复用模型缓存。
--outer-stability-only可直接从完整旧外层结果表汇总，不需要原数据或权重。
Windows：检查DATA_PATH、TABPFN_MODEL_PATH后运行本文件。
可选 --validate-only、--development-only、--outer-stability-only、--outer-results、--data、--output；详见RESULTS_GUIDE.txt。
"""

import os
import gc
import json
import random
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy.stats import (
    chi2_contingency,
    spearmanr
)

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RepeatedStratifiedKFold
)

from sklearn.preprocessing import (
    StandardScaler
)


from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None  # --validate-only无需安装所有模型依赖；正式运行会提前检查

import matplotlib.pyplot as plt


# ======================================================================
# 0. GLOBAL SETTINGS
# ======================================================================

RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


# ----------------------------------------------------------------------
# ★ 修改成你的数据路径
# ----------------------------------------------------------------------

DATA_PATH = r"E:\w\port\fin6yZ.csv"

TARGET_COL = "severity_level"




# ----------------------------------------------------------------------
# 输出文件夹
# ----------------------------------------------------------------------

PREVIOUS_OUTPUT_DIR = Path(
    "binary_feature_selection_nooh_1127"
)

# 保留旧结果；数据、权重、训练配置及环境一致时可自动复用原目录缓存。
OUTPUT_DIR = PREVIOUS_OUTPUT_DIR / "per_combination_no_onehot_outer_stability"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# 1. EXPERIMENT SETTINGS
# ======================================================================

# ----------------------------------------------------------------------
# Holdout
# ----------------------------------------------------------------------

TEST_SIZE = 0.20


# ----------------------------------------------------------------------
# Mixed Association
# ----------------------------------------------------------------------

ASSOCIATION_THRESHOLD = 0.90


# ----------------------------------------------------------------------
# N* search
#
# 2:
#   先搜索 5,7,9,11...
#   然后自动补充最优区域附近的N
#
# 1:
#   逐个搜索 5,6,7,8...
#
# 第一次运行强烈建议 = 2
# ----------------------------------------------------------------------

MIN_FEATURES = 5

N_SEARCH_STEP = 2


# ----------------------------------------------------------------------
# N* validation
#
# 五个模型严格共享同一个分层5折划分。
# 这里只使用单次5-fold，不使用5-fold×3，
# 否则CPU环境下FT-Transformer、TabNet和TabPFN运行时间会很长。
# ----------------------------------------------------------------------

FS_CV_SPLITS = 5

# 所有模型共享外层折和评价指标；每个方法×模型组合单独确定N*及特征集合。
# 预处理器只在每个训练折内拟合，绝不接触该折验证数据。
EVALUATORS = [
    "XGBoost",
    "RF",
    "FT-Transformer",
    "TabNet",
    "TabPFN"
]


# ----------------------------------------------------------------------
# N* definition
#
# 每个方法×模型组合，在实际已评估候选N中取自身CV平均F1最高的N。
# 只有未四舍五入的最高F1完全相同时，选择特征数量较少的N。
# Recall及其余指标用于报告，不作为N*筛选约束；不使用容差或1SE。
# ----------------------------------------------------------------------

NSTAR_SELECTION_RULE = "maximum_within_combination_CV_mean_F1"

NSTAR_TIE_BREAK = "smallest_N_on_exact_unrounded_F1_tie"


# ----------------------------------------------------------------------
# Boruta-SHAP
#
# 第一次跑：8
# 正式稳定性验证可提高到15~20
# ----------------------------------------------------------------------

BORUTA_ROUNDS = 8


# ----------------------------------------------------------------------
# FT-Transformer
#
# 这里只作为代表性评估器。
# 不进行超参数优化。
# ----------------------------------------------------------------------

FT_EPOCHS = 20

FT_D_TOKEN = 24

FT_N_HEADS = 4

FT_N_LAYERS = 2

FT_BATCH_SIZE = 128


# ----------------------------------------------------------------------
# TabNet baseline (CPU-friendly; no hyperparameter optimization)
# ----------------------------------------------------------------------

TABNET_EPOCHS = 40
TABNET_BATCH_SIZE = 128
TABNET_VIRTUAL_BATCH_SIZE = 32
TABNET_MIN_TAIL_BATCH = 16


# ----------------------------------------------------------------------
# TabPFN baseline
#
# n_estimators越大通常越慢。这里使用8个集成成员作为CPU基线。
# 首次运行TabPFN可能需要按其官方机制取得预训练权重。
# ----------------------------------------------------------------------

TABPFN_N_ESTIMATORS = 8

# 已手动下载的TabPFN-3.5权重。
# 使用绝对路径，程序不会再依赖在线下载。
TABPFN_MODEL_PATH = Path(
    r"E:\w\port\models\tabpfn-v3.5-fast-20260909.safetensors"
)


# ======================================================================
# 2. STABILITY SETTINGS
# ======================================================================

"""
稳定性实验：

5-fold × 3 repeats
= 15次不同训练子集

每次重新进行：
    MI
    LASSO
    mRMR
    Boruta-SHAP

然后与“完整训练集排名”比较。

为了控制时间：
稳定性阶段Boruta-SHAP只运行4轮。

正式最终论文如果时间允许：
    STABILITY_REPEATS = 5
    BORUTA_STABILITY_ROUNDS = 6~10
"""

STABILITY_SPLITS = 5

STABILITY_REPEATS = 3

BORUTA_STABILITY_ROUNDS = 4


# ======================================================================
# 3. FEATURE TYPE SETTINGS
# ======================================================================

"""
根据你的当前数据结构，
下面这些变量强制视为数值/等级变量。

如果你的文件列名完全一致，不需要修改。
"""

# ======================================================================
# 3. FEATURE TYPE SETTINGS
# ======================================================================

# 仅作为标识，直接删除
ID_COLS = [
    "File_Name",
]

# 只用于分层、子组评估和分国家SHAP，不进入预测模型
GROUP_ONLY_COLS = [
    "Country",
    "Year",
]

# 连续数值变量
CONTINUOUS_COLS = [
    "Wind_Speed",
    "Wave_Height",
    "Tonnage",
    "Ship_Age",
]

# 有序类别变量：经过映射后作为有序数值
ORDINAL_COLS = [
    "Visibility",
]

# 无序类别变量：单列类别标识；各模型分别采用原生类别、嵌入或整数编码
NOMINAL_COLS = [
    "Wind_Direction",
    "Ship_Type",
    "Operator_Type",
    "Operation_Status",
]

# 原始值为Yes/No，需要转换成0/1
BINARY_TEXT_COLS = [
    "Known_Device_Defects",
    "Certificate_Valid",
    "Crew_Cert_Match",
    "Berth_Space_Sufficient",
    "Known_Port_Facility_Malfunctions",
]

# 原始数据中已经是0/1
BINARY_NUMERIC_COLS = [
    "History_Of_Prior_Violations",
    "Language_Compatibility",
    "Required_Training_Completed",
    "Risk_Assessment_Completed",
    "Staffing_Adequacy",
    "Pre_Operation_Briefing",
    "Supervision_Arranged",
    "port_traffic_density",
    "occurred_at_night",
]

# 所有进入模型的数值列
MODEL_NUMERIC_COLS = (
    CONTINUOUS_COLS
    + ORDINAL_COLS
    + BINARY_TEXT_COLS
    + BINARY_NUMERIC_COLS
)

# MI需要把这些变量识别为离散变量
DISCRETE_NUMERIC_COLS = (
    ORDINAL_COLS
    + BINARY_TEXT_COLS
    + BINARY_NUMERIC_COLS
)

# 为兼容原代码中的其他调用
FORCE_NUMERIC = MODEL_NUMERIC_COLS

# 仍然只在基础清洗时直接删除文件名
DROP_COLS = ID_COLS


# ======================================================================
# 4. RANDOM SEEDS
# ======================================================================

def set_all_seeds(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    try:

        import torch

        torch.manual_seed(seed)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True

        torch.backends.cudnn.benchmark = False

    except Exception:

        pass


set_all_seeds(
    RANDOM_STATE
)


def check_model_dependencies():
    """Fail early, before feature selection, if an added model is unavailable."""

    import importlib.util

    required = {
        "FT-Transformer": ("torch", "pip install torch"),
        "TabNet": ("pytorch_tabnet", "pip install pytorch-tabnet"),
        "TabPFN": ("tabpfn", "pip install tabpfn")
    }

    missing = []

    for model_name in EVALUATORS:
        if model_name not in required:
            continue
        module_name, install_command = required[model_name]
        if importlib.util.find_spec(module_name) is None:
            missing.append(
                f"{model_name}: missing '{module_name}' "
                f"({install_command})"
            )

    if missing:
        raise ImportError(
            "Missing dependencies for the five-model comparison:\n- "
            + "\n- ".join(missing)
        )

    if "TabPFN" in EVALUATORS and not TABPFN_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "The local TabPFN model file was not found:\n"
            f"{TABPFN_MODEL_PATH}\n"
            "Check TABPFN_MODEL_PATH before running the experiment."
        )


# ======================================================================
# 5. SAVE CSV
# ======================================================================

def save_csv(
    df,
    filename
):

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"[Saved] {path}"
    )


# ======================================================================
# 6. LOAD DATA
# ======================================================================

def load_dataset():

    path = str(
        DATA_PATH
    )

    if path.lower().endswith(
        ".csv"
    ):

        try:

            df = pd.read_csv(
                path
            )

        except UnicodeDecodeError:

            df = pd.read_csv(
                path,
                encoding="gbk"
            )

    elif path.lower().endswith(
        (
            ".xlsx",
            ".xls"
        )
    ):

        df = pd.read_excel(
            path
        )

    else:

        raise ValueError(
            "Only CSV/XLS/XLSX files are supported."
        )

    print(
        "\n" +
        "=" * 80
    )

    print(
        "RAW DATASET"
    )

    print(
        "=" * 80
    )

    print(
        "Shape:",
        df.shape
    )

    return df


# ======================================================================
# 7. BINARY TARGET CONVERSION
# ======================================================================

def convert_target_to_binary(
    df
):

    df = df.copy()

    if TARGET_COL not in df.columns:

        raise ValueError(
            f"Target column '{TARGET_COL}' "
            "was not found."
        )

    # --------------------------------------------------------------
    # Convert to numeric first
    # --------------------------------------------------------------

    original_target = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce"
    )

    # --------------------------------------------------------------
    # Keep only original classes 1/2/3
    # --------------------------------------------------------------

    valid_mask = original_target.isin(
        [1, 2, 3]
    )

    removed = (
        ~valid_mask
    ).sum()

    if removed > 0:

        print(
            f"Rows removed because severity_level "
            f"is not 1/2/3: {removed}"
        )

    df = df.loc[
        valid_mask
    ].copy()

    original_target = original_target.loc[
        valid_mask
    ]

    # --------------------------------------------------------------
    # Binary mapping
    #
    # 1 -> 1
    # 2 -> 0
    # 3 -> 0
    # --------------------------------------------------------------

    df[TARGET_COL] = (
        original_target.map({
            1: 1,
            2: 0,
            3: 0
        })
        .astype(int)
    )

    print(
        "\nBinary target mapping:"
    )

    print(
        "Original 1   -> Class 1"
    )

    print(
        "Original 2/3 -> Class 0"
    )

    print(
        "\nBinary class counts:"
    )

    print(
        df[
            TARGET_COL
        ].value_counts(
            sort=False
        )
    )

    print(
        "\nBinary class proportions:"
    )

    print(
        df[
            TARGET_COL
        ].value_counts(
            normalize=True,
            sort=False
        )
    )

    return df

# ======================================================================
# SHIP TYPE STANDARDIZATION
# ======================================================================

def standardize_ship_type(value):
    """
    将原始41种船型统一为：
    Bulk carrier / Container / Tanker / Ro-ro / Tugboat / Others
    """

    if pd.isna(value):
        raise ValueError("Ship_Type contains missing values; imputation is disabled.")

    text = str(value).strip().lower()

    if "bulk" in text:
        return "Bulk carrier"

    if "container" in text:
        return "Container"

    if (
        "tanker" in text
        or "gas carrier" in text
    ):
        return "Tanker"

    if (
        "ro-ro" in text
        or "roro" in text
        or "ro/ro" in text
    ):
        return "Ro-ro"

    if (
        "tug" in text
        or "tugboat" in text
    ):
        return "Tugboat"

    return "Others"

# ======================================================================
# 8. BASIC CLEANING
# ======================================================================

def _require_complete_input(frame, context):
    """Reject missing/Unknown input without filling values or dropping samples."""
    missing = _missing_cells(frame)
    counts = missing.sum()
    counts = counts[counts > 0]
    if not counts.empty:
        raise ValueError(
            f"{context}: missing/Unknown values found {counts.to_dict()}; "
            "imputation is disabled. Please correct the source data."
        )
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.size and not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{context}: non-finite numeric values; imputation is disabled.")


def clean_data(
    df
):

    df = df.copy()
    _require_complete_input(df.drop(columns=ID_COLS, errors="ignore"), "Raw data")

    # --------------------------------------------------------------
    # Exact duplicated rows
    # --------------------------------------------------------------

    before = len(df)

    df = (
        df
        .drop_duplicates()
        .reset_index(
            drop=True
        )
    )

    print(
        "\nExact duplicate rows removed:",
        before - len(df)
    )

    # --------------------------------------------------------------
    # Identifier columns
    # --------------------------------------------------------------

    existing_drop_cols = [
        col
        for col in DROP_COLS
        if col in df.columns
    ]

    if existing_drop_cols:

        df = df.drop(
            columns=
                existing_drop_cols
        )

        print(
            "Identifier columns removed:",
            existing_drop_cols
        )

    # --------------------------------------------------------------
    # Force numeric
    # --------------------------------------------------------------

    # --------------------------------------------------------------
    # 统一文本格式
    # --------------------------------------------------------------

    for col in [c for c in df if pd.api.types.is_object_dtype(df[c].dtype) or pd.api.types.is_string_dtype(df[c].dtype)]:
        df[col] = df[col].apply(
            lambda value:
            value.strip()
            if isinstance(value, str)
            else value
        )

    # --------------------------------------------------------------
    # 连续变量
    # --------------------------------------------------------------

    for col in [
        "Wind_Speed",
        "Wave_Height",
        "Tonnage",
        "Ship_Age",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    # 不填补缺失值；无法识别的数值或类别将在下面的完整性检查中报错。

    # --------------------------------------------------------------
    # Visibility：有序类别
    # Bad < Moderate < Good
    # --------------------------------------------------------------

    if "Visibility" in df.columns:
        visibility_clean = (
            df["Visibility"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        df["Visibility"] = visibility_clean.map({
            "bad": 0,
            "moderate": 1,
            "good": 2,
        })

    # --------------------------------------------------------------
    # Yes/No变量转换为0/1
    # --------------------------------------------------------------

    for col in BINARY_TEXT_COLS:

        if col in df.columns:
            binary_clean = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            df[col] = binary_clean.map({
                "no": 0,
                "yes": 1,
                "0": 0,
                "1": 1,
            })

    # --------------------------------------------------------------
    # 原本已经是0/1的变量
    # --------------------------------------------------------------

    for col in BINARY_NUMERIC_COLS:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            invalid_mask = (
                    df[col].notna()
                    & ~df[col].isin([0, 1])
            )

            if invalid_mask.any():
                invalid_values = sorted(
                    df.loc[
                        invalid_mask,
                        col
                    ].unique().tolist()
                )

                raise ValueError(
                    f"{col} contains non-binary values: "
                    f"{invalid_values}"
                )

    # --------------------------------------------------------------
    # Ship_Type统一为6类
    # --------------------------------------------------------------

    if "Ship_Type" in df.columns:
        df["Ship_Type"] = (
            df["Ship_Type"]
            .apply(
                standardize_ship_type
            )
        )

    # --------------------------------------------------------------
    # 无序类别格式统一
    # --------------------------------------------------------------

    for col in NOMINAL_COLS:

        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
            )

    # Wind_Direction统一为小写，避免大小写形成重复类别
    if "Wind_Direction" in df.columns:
        df["Wind_Direction"] = (
            df["Wind_Direction"]
            .str.lower()
        )

    # --------------------------------------------------------------
    # Empty columns
    # --------------------------------------------------------------

    _require_complete_input(df, "Numeric and category conversion")

    empty_cols = [
        col
        for col in df.columns

        if (
            col != TARGET_COL
            and df[col].isna().all()
        )
    ]

    if empty_cols:

        df = df.drop(
            columns=empty_cols
        )

        print(
            "Empty columns removed:",
            empty_cols
        )

    # --------------------------------------------------------------
    # Constant columns
    # --------------------------------------------------------------

    constant_cols = []

    for col in df.columns:

        if col == TARGET_COL:

            continue

        if (
            df[col]
            .nunique(
                dropna=True
            )
            <= 1
        ):

            constant_cols.append(
                col
            )

    if constant_cols:

        df = df.drop(
            columns=
                constant_cols
        )

        print(
            "Constant columns removed:",
            constant_cols
        )

    _require_complete_input(df, "Cleaned data / numeric and category conversion")
    return df


# ======================================================================
# 9. FEATURE TYPES
# ======================================================================

def get_feature_types(X):

    numeric_cols = [
        col
        for col in MODEL_NUMERIC_COLS
        if col in X.columns
    ]

    categorical_cols = [
        col
        for col in NOMINAL_COLS
        if col in X.columns
    ]

    # 检查是否存在没有分类的预测变量
    classified = set(
        numeric_cols
        + categorical_cols
    )

    unclassified = [
        col
        for col in X.columns
        if col not in classified
    ]

    if unclassified:

        raise ValueError(
            "The following predictor columns have not been assigned "
            f"a feature type: {unclassified}"
        )

    return (
        numeric_cols,
        categorical_cols
    )


# ======================================================================
# 10. CRAMER'S V
# ======================================================================

def cramers_v(
    x,
    y
):

    x = (
        x
        .astype(str)
    )

    y = (
        y
        .astype(str)
    )

    table = pd.crosstab(
        x,
        y
    )

    if (
        table.shape[0] < 2
        or
        table.shape[1] < 2
    ):

        return 0.0

    try:

        chi2 = chi2_contingency(
            table,
            correction=False
        )[0]

    except Exception:

        return 0.0

    n = (
        table
        .to_numpy()
        .sum()
    )

    if n <= 1:

        return 0.0

    phi2 = chi2 / n

    r, k = table.shape

    phi2_corr = max(
        0,
        phi2 -
        (
            (k - 1) *
            (r - 1)
        )
        /
        (n - 1)
    )

    r_corr = (
        r -
        (
            (r - 1) ** 2
        )
        /
        (n - 1)
    )

    k_corr = (
        k -
        (
            (k - 1) ** 2
        )
        /
        (n - 1)
    )

    denominator = min(
        r_corr - 1,
        k_corr - 1
    )

    if denominator <= 0:

        return 0.0

    return float(
        np.sqrt(
            phi2_corr /
            denominator
        )
    )


# ======================================================================
# 11. CORRELATION RATIO
# ======================================================================

def correlation_ratio(
    categories,
    measurements
):

    temp = pd.DataFrame({
        "category":
            categories,

        "value":
            pd.to_numeric(
                measurements,
                errors="coerce"
            )
    }).dropna()

    if len(temp) < 3:

        return 0.0

    categories = (
        temp[
            "category"
        ]
        .astype(str)
    )

    values = temp[
        "value"
    ]

    grand_mean = (
        values.mean()
    )

    denominator = np.sum(
        (
            values -
            grand_mean
        ) ** 2
    )

    if denominator <= 0:

        return 0.0

    numerator = 0.0

    for level in (
        categories.unique()
    ):

        subset = values[
            categories == level
        ]

        numerator += (
            len(subset)
            *
            (
                subset.mean()
                - grand_mean
            ) ** 2
        )

    return float(
        np.sqrt(
            numerator /
            denominator
        )
    )


# ======================================================================
# 12. MIXED ASSOCIATION
# ======================================================================

def mixed_association_pair(
    s1,
    s2,
    s1_numeric,
    s2_numeric
):

    # --------------------------------------------------------------
    # Numeric - Numeric
    # --------------------------------------------------------------

    if (
        s1_numeric
        and
        s2_numeric
    ):

        temp = pd.DataFrame({
            "x":
                pd.to_numeric(
                    s1,
                    errors="coerce"
                ),

            "y":
                pd.to_numeric(
                    s2,
                    errors="coerce"
                )
        }).dropna()

        if len(temp) < 3:

            return 0.0

        value = temp[
            "x"
        ].corr(
            temp["y"],
            method="spearman"
        )

        if pd.isna(
            value
        ):

            return 0.0

        return abs(
            float(value)
        )

    # --------------------------------------------------------------
    # Categorical - Categorical
    # --------------------------------------------------------------

    elif (
        not s1_numeric
        and
        not s2_numeric
    ):

        return cramers_v(
            s1,
            s2
        )

    # --------------------------------------------------------------
    # Categorical - Numeric
    # --------------------------------------------------------------

    elif not s1_numeric:

        return correlation_ratio(
            s1,
            s2
        )

    else:

        return correlation_ratio(
            s2,
            s1
        )


# ======================================================================
# 13. MIXED ASSOCIATION MATRIX
# ======================================================================

def build_mixed_association_matrix(
    X
):

    numeric_cols, _ = (
        get_feature_types(
            X
        )
    )

    numeric_set = set(
        numeric_cols
    )

    features = list(
        X.columns
    )

    p = len(
        features
    )

    matrix = pd.DataFrame(
        np.eye(p),

        index=features,

        columns=features
    )

    print(
        "\nCalculating Mixed Association Matrix..."
    )

    for i in range(p):

        for j in range(
            i + 1,
            p
        ):

            f1 = features[i]

            f2 = features[j]

            value = (
                mixed_association_pair(
                    X[f1],
                    X[f2],

                    f1
                    in numeric_set,

                    f2
                    in numeric_set
                )
            )

            matrix.loc[
                f1,
                f2
            ] = value

            matrix.loc[
                f2,
                f1
            ] = value

    return matrix


# ======================================================================
# 14. ORIGINAL-FEATURE ENCODING
# ======================================================================

def ordinal_encode_original_features(X_train, X_val=None):
    """One output column per original feature; no missing-value imputation."""
    _require_complete_input(X_train, "Ranking training data")
    if X_val is not None:
        _require_complete_input(X_val, "Ranking evaluation data")
    numeric_cols, _ = get_feature_types(X_train)
    numeric_set = set(numeric_cols)
    train_out = pd.DataFrame(index=X_train.index)
    if X_val is not None:
        val_out = pd.DataFrame(index=X_val.index)
    discrete_mask = []
    for col in X_train.columns:
        if col in numeric_set:
            train_out[col] = pd.to_numeric(X_train[col], errors="raise").astype(float)
            if X_val is not None:
                val_out[col] = pd.to_numeric(X_val[col], errors="raise").astype(float)
            discrete_mask.append(col in DISCRETE_NUMERIC_COLS)
        else:
            train_values = X_train[col].astype(str)
            categories = sorted(train_values.unique())
            mapping = {category: idx for idx, category in enumerate(categories)}
            train_out[col] = train_values.map(mapping).astype(int)
            if X_val is not None:
                # A non-missing level unseen in training retains the original reserved code -1.
                val_out[col] = X_val[col].astype(str).map(lambda value: mapping.get(value, -1)).astype(int)
            discrete_mask.append(True)
    discrete_mask = np.asarray(discrete_mask, dtype=bool)
    if X_val is None:
        return train_out, discrete_mask
    return train_out, val_out, discrete_mask


# ======================================================================
# 15. MUTUAL INFORMATION
# ======================================================================

def calculate_mi_scores(
    X,
    y
):

    (
        X_encoded,
        discrete_mask
    ) = ordinal_encode_original_features(
        X
    )

    scores = mutual_info_classif(
        X_encoded,
        y,
        n_neighbors=MI_N_NEIGHBORS,

        discrete_features=
            discrete_mask,

        random_state=
            RANDOM_STATE
    )

    series = pd.Series(
        scores,
        index=X.columns
    )

    return series.sort_values(
        ascending=False
    )


# ======================================================================
# 16. REDUNDANCY FILTER
# ======================================================================

def remove_redundant_features(
    X_train,
    y_train,
    association_matrix,
    threshold=0.90
):

    """
    Procedure:

    1. Rank candidate features by MI with target.
    2. Traverse from strongest to weakest.
    3. If new feature has association > threshold
       with an already-retained feature:
           remove the new weaker feature.
    """

    relevance = (
        calculate_mi_scores(
            X_train,
            y_train
        )
    )

    ordered_features = (
        relevance.index.tolist()
    )

    retained = []

    removed_rows = []

    for feature in (
        ordered_features
    ):

        conflicts = []

        for existing in (
            retained
        ):

            association = (
                association_matrix.loc[
                    feature,
                    existing
                ]
            )

            if association > threshold:

                conflicts.append(
                    (
                        existing,
                        association
                    )
                )

        if len(
            conflicts
        ) == 0:

            retained.append(
                feature
            )

        else:

            strongest = max(
                conflicts,
                key=lambda item:
                    item[1]
            )

            kept_feature = (
                strongest[0]
            )

            removed_rows.append({

                "Removed_Feature":
                    feature,

                "Retained_Feature":
                    kept_feature,

                "Association":
                    strongest[1],

                "Removed_MI":
                    relevance[
                        feature
                    ],

                "Retained_MI":
                    relevance[
                        kept_feature
                    ]
            })

    return (
        retained,
        pd.DataFrame(
            removed_rows
        )
    )


# ======================================================================
# 17. MI RANKING
# ======================================================================

def rank_features_mi(
    X,
    y
):

    scores = calculate_mi_scores(
        X,
        y
    )

    return pd.DataFrame({

        "Feature":
            scores.index,

        "Score":
            scores.values,

        "Rank":
            np.arange(
                1,
                len(scores) + 1
            )
    })


# ======================================================================
# 18. LASSO RANKING
# ======================================================================

def rank_features_lasso(
    X,
    y
):

    X_encoded, _ = (
        ordinal_encode_original_features(
            X
        )
    )

    scaler = (
        StandardScaler()
    )

    X_scaled = (
        scaler.fit_transform(
            X_encoded
        )
    )

    model = LogisticRegression(

        penalty="l1",

        solver="liblinear",

        C=1.0,

        max_iter=4000,

        random_state=
            RANDOM_STATE
    )

    model.fit(
        X_scaled,
        y
    )

    importance = np.abs(
        model.coef_[0]
    )

    scores = pd.Series(
        importance,
        index=X.columns
    ).sort_values(
        ascending=False
    )

    return pd.DataFrame({

        "Feature":
            scores.index,

        "Score":
            scores.values,

        "Rank":
            np.arange(
                1,
                len(scores) + 1
            )
    })


# ======================================================================
# 19. mRMR RANKING
# ======================================================================

def rank_features_mrmr(
    X,
    y,
    association_matrix
):

    """
    Greedy mRMR:

    score =
        normalized relevance to Y
        -
        average redundancy
        with selected variables
    """

    mi = calculate_mi_scores(
        X,
        y
    )

    if mi.max() > mi.min():

        relevance = (
            mi - mi.min()
        ) / (
            mi.max() - mi.min()
        )

    else:

        relevance = pd.Series(
            0.0,
            index=mi.index
        )

    candidates = list(
        relevance.index
    )

    selected = []

    scores = {}

    while candidates:

        best_feature = None

        best_score = -np.inf

        for feature in candidates:

            relevance_score = (
                relevance[
                    feature
                ]
            )

            if len(
                selected
            ) == 0:

                redundancy = 0.0

            else:

                redundancy = np.mean([
                    association_matrix.loc[
                        feature,
                        already_selected
                    ]

                    for already_selected
                    in selected
                ])

            score = (
                relevance_score
                -
                redundancy
            )

            if score > best_score:

                best_score = score

                best_feature = (
                    feature
                )

        selected.append(
            best_feature
        )

        scores[
            best_feature
        ] = best_score

        candidates.remove(
            best_feature
        )

    return pd.DataFrame({

        "Feature":
            selected,

        "Score":
            [
                scores[
                    feature
                ]
                for feature in selected
            ],

        "Rank":
            np.arange(
                1,
                len(selected) + 1
            )
    })


# ======================================================================
# 20. BORUTA-SHAP RANKING
# ======================================================================

def rank_features_boruta_shap(
    X,
    y,
    rounds=8,
    seed=42
):

    """
    Fast Boruta-SHAP implementation.

    No external shap package is required.

    We use XGBoost native:
        pred_contribs=True

    For each round:
        real features
        +
        randomly shuffled shadow features

    A real feature gets a "hit" if:
        SHAP(real) > max SHAP(shadow)

    Final ordering:
        Hit Ratio descending
        then Mean SHAP descending
    """

    import xgboost as xgb

    X_encoded, _ = prepare_xgboost_data(X, X)

    X_encoded = (
        X_encoded
        .reset_index(
            drop=True
        )
    )

    y_array = np.asarray(
        y
    )

    features = list(
        X_encoded.columns
    )

    hit_count = {
        feature: 0
        for feature in features
    }

    shap_total = {
        feature: 0.0
        for feature in features
    }

    rng = np.random.RandomState(
        seed
    )

    for round_idx in range(
        rounds
    ):

        shadow = pd.DataFrame(
            index=X_encoded.index
        )

        for feature in features:
            values = rng.permutation(X_encoded[feature].to_numpy())
            if isinstance(X_encoded[feature].dtype, pd.CategoricalDtype):
                shadow["shadow__" + feature] = pd.Categorical(
                    values, dtype=X_encoded[feature].dtype)
            else:
                shadow["shadow__" + feature] = values

        combined = pd.concat(
            [
                X_encoded,
                shadow
            ],
            axis=1
        )

        model = XGBClassifier(
            enable_categorical=True,
            max_cat_to_onehot=1,

            n_estimators=120,

            max_depth=4,

            learning_rate=0.08,

            subsample=0.85,

            colsample_bytree=0.85,

            objective=
                "binary:logistic",

            eval_metric=
                "logloss",

            tree_method=
                "hist",

            random_state=
                seed + round_idx,

            n_jobs=-1
        )

        model.fit(
            combined,
            y_array
        )

        dmatrix = xgb.DMatrix(combined, enable_categorical=True)

        contributions = (
            model
            .get_booster()
            .predict(
                dmatrix,
                pred_contribs=True
            )
        )

        contributions = np.asarray(
            contributions
        )

        # Last column = bias
        shap_importance = np.mean(
            np.abs(
                contributions[
                    :, :-1
                ]
            ),
            axis=0
        )

        importance = pd.Series(
            shap_importance,
            index=
                combined.columns
        )

        shadow_cols = [
            col
            for col
            in combined.columns
            if col.startswith(
                "shadow__"
            )
        ]

        shadow_max = importance[
            shadow_cols
        ].max()

        for feature in features:

            value = importance[
                feature
            ]

            shap_total[
                feature
            ] += value

            if value > shadow_max:

                hit_count[
                    feature
                ] += 1

        print(
            f"    Boruta-SHAP round "
            f"{round_idx + 1}/{rounds}"
        )

        del model

        del shadow

        del combined

        del contributions

        gc.collect()

    rows = []

    for feature in features:

        rows.append({

            "Feature":
                feature,

            "Hit_Ratio":
                hit_count[
                    feature
                ] / rounds,

            "Mean_SHAP":
                shap_total[
                    feature
                ] / rounds
        })

    result = pd.DataFrame(
        rows
    )

    result = (
        result
        .sort_values(
            [
                "Hit_Ratio",
                "Mean_SHAP"
            ],

            ascending=[
                False,
                False
            ]
        )
        .reset_index(
            drop=True
        )
    )

    result[
        "Rank"
    ] = np.arange(
        1,
        len(result) + 1
    )

    # Simple unified score for output only
    if (
        result[
            "Mean_SHAP"
        ].max()
        > 0
    ):

        normalized_shap = (
            result[
                "Mean_SHAP"
            ]
            /
            result[
                "Mean_SHAP"
            ].max()
        )

    else:

        normalized_shap = 0.0

    result[
        "Score"
    ] = (
        result[
            "Hit_Ratio"
        ]
        +
        0.01
        *
        normalized_shap
    )

    return result


# ======================================================================
# 21. RUN ALL FOUR FS METHODS
# ======================================================================

def run_all_feature_rankings(
    X,
    y,
    association_matrix,
    boruta_rounds,
    seed
):

    mi_rank = (
        rank_features_mi(
            X,
            y
        )
    )

    lasso_rank = (
        rank_features_lasso(
            X,
            y
        )
    )

    mrmr_rank = (
        rank_features_mrmr(
            X,
            y,
            association_matrix
        )
    )

    boruta_rank = (
        rank_features_boruta_shap(
            X,
            y,

            rounds=
                boruta_rounds,

            seed=seed
        )
    )

    return {

        "MI":
            mi_rank,

        "LASSO":
            lasso_rank,

        "mRMR":
            mrmr_rank,

        "Boruta-SHAP":
            boruta_rank
    }


# ======================================================================
# 22. ONE-HOT COMPATIBILITY
# ======================================================================

def encode_single_columns(X_train, X_val, scale_numeric=False, clip_numeric=False):
    """Fit on training rows only. Preserve input order and exactly one column per feature.

    Nominal code 0 is reserved for non-missing levels unseen in training.
    Missing/Unknown input is rejected; no values are imputed.
    Category codes are NEVER scaled or clipped, including codes above 10.
    """
    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Training/evaluation columns or their order differ.")
    _require_complete_input(X_train, "Model training data")
    _require_complete_input(X_val, "Model evaluation data")
    numeric_cols, categorical_cols = get_feature_types(X_train)
    train = pd.DataFrame(index=X_train.index)
    evaluation = pd.DataFrame(index=X_val.index)
    metadata = {"columns": list(X_train.columns), "categorical_indices": [],
                "category_dimensions": [], "vocabularies": {}}
    for position, column in enumerate(X_train.columns):
        if column in categorical_cols:
            values = X_train[column].astype(str)
            levels = sorted(values.unique())
            mapping = {level: code + 1 for code, level in enumerate(levels)}
            train[column] = values.map(mapping).astype(np.int64)
            evaluation[column] = (X_val[column].astype(str)
                                  .map(lambda value: mapping.get(value, 0)).astype(np.int64))
            metadata["categorical_indices"].append(position)
            metadata["category_dimensions"].append(len(levels) + 1)
            metadata["vocabularies"][column] = mapping
        else:
            train[column] = pd.to_numeric(X_train[column], errors="raise").astype(float)
            evaluation[column] = pd.to_numeric(X_val[column], errors="raise").astype(float)
    if scale_numeric and numeric_cols:
        scaler = StandardScaler()
        train[numeric_cols] = scaler.fit_transform(train[numeric_cols])
        evaluation[numeric_cols] = scaler.transform(evaluation[numeric_cols])
        if clip_numeric:
            train[numeric_cols] = train[numeric_cols].clip(-10.0, 10.0)
            evaluation[numeric_cols] = evaluation[numeric_cols].clip(-10.0, 10.0)
    train = train.loc[:, X_train.columns]
    evaluation = evaluation.loc[:, X_train.columns]
    if train.shape[1] != X_train.shape[1] or evaluation.shape[1] != X_train.shape[1]:
        raise RuntimeError("Single-column encoding changed feature count.")
    if not np.isfinite(train.to_numpy(dtype=float)).all() or not np.isfinite(evaluation.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values remain after fold-safe preprocessing.")
    return train, evaluation, metadata


# ======================================================================
# 23. TREE MODEL PREPROCESSOR
# ======================================================================

def prepare_xgboost_data(X_train, X_val):
    """Shared train-fitted categorical vocabulary for original/shadow XGBoost."""
    training, evaluation, metadata = encode_single_columns(X_train, X_val)
    for position, size in zip(metadata["categorical_indices"], metadata["category_dimensions"]):
        column = training.columns[position]
        dtype = pd.CategoricalDtype(categories=list(range(size)), ordered=False)
        training[column] = training[column].astype(dtype)
        evaluation[column] = evaluation[column].astype(dtype)
    return training, evaluation


# ======================================================================
# 24. BINARY METRICS
# ======================================================================

def calculate_binary_metrics(
    y_true,
    y_pred,
    y_prob
):

    metrics = {

        "Accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "Precision":
            precision_score(
                y_true,
                y_pred,

                pos_label=1,

                zero_division=0
            ),

        "Recall":
            recall_score(
                y_true,
                y_pred,

                pos_label=1,

                zero_division=0
            ),

        "F1":
            f1_score(
                y_true,
                y_pred,

                pos_label=1,

                zero_division=0
            )
    }

    try:

        metrics[
            "ROC_AUC"
        ] = roc_auc_score(
            y_true,
            y_prob
        )

    except Exception:

        metrics[
            "ROC_AUC"
        ] = np.nan

    return metrics


# ======================================================================
# 25. XGBOOST BASELINE
# ======================================================================

def predict_xgboost(
    X_train,
    y_train,
    X_val
):

    X_train_encoded, X_val_encoded = prepare_xgboost_data(X_train, X_val)

    """
    Deliberately fixed baseline parameters.

    Do NOT optimize them now.

    Later:
        DE / PSO / Bayesian / GA ...
    can be used after the final model is selected.
    """

    model = XGBClassifier(
        enable_categorical=True,
        max_cat_to_onehot=1,

        n_estimators=150,

        max_depth=5,

        learning_rate=0.08,

        subsample=0.90,

        colsample_bytree=0.90,

        objective=
            "binary:logistic",

        eval_metric=
            "logloss",

        tree_method=
            "hist",

        random_state=
            RANDOM_STATE,

        n_jobs=-1
    )

    model.fit(
        X_train_encoded,
        y_train
    )

    prediction = model.predict(
        X_val_encoded
    )

    probability = (
        model.predict_proba(
            X_val_encoded
        )[:, 1]
    )

    return (
        prediction,
        probability
    )


# ======================================================================
# 26. RANDOM FOREST BASELINE
# ======================================================================

def predict_random_forest(
    X_train,
    y_train,
    X_val
):

    X_train_encoded, X_val_encoded, _ = encode_single_columns(X_train, X_val)

    model = (
        RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_split=8,
            min_samples_leaf=3,
            max_features="sqrt",
            bootstrap=True,
            max_samples=0.80,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )

    model.fit(
        X_train_encoded,
        y_train
    )

    prediction = model.predict(
        X_val_encoded
    )

    probability = (
        model.predict_proba(
            X_val_encoded
        )[:, 1]
    )

    return (
        prediction,
        probability
    )


# ======================================================================
# 27. FT DATA PREPARATION
# ======================================================================

def prepare_ft_transformer_data(
    X_train,
    X_val
):

    (
        numeric_cols,
        categorical_cols
    ) = get_feature_types(
        X_train
    )
    _require_complete_input(X_train, "FT-Transformer training data")
    _require_complete_input(X_val, "FT-Transformer evaluation data")

    # --------------------------------------------------------------
    # Numeric
    # --------------------------------------------------------------

    if len(
        numeric_cols
    ) > 0:

        train_numeric = (
            pd.DataFrame(
                index=
                    X_train.index
            )
        )

        val_numeric = (
            pd.DataFrame(
                index=
                    X_val.index
            )
        )

        for col in numeric_cols:

            train_values = (
                pd.to_numeric(
                    X_train[col],
                    errors="coerce"
                )
            )

            train_numeric[col] = (
                train_values
            )

            val_numeric[col] = (
                pd.to_numeric(
                    X_val[col],
                    errors="coerce"
                )
            )

        scaler = (
            StandardScaler()
        )

        numeric_train = (
            scaler
            .fit_transform(
                train_numeric
            )
            .astype(
                np.float32
            )
        )

        numeric_val = (
            scaler
            .transform(
                val_numeric
            )
            .astype(
                np.float32
            )
        )

    else:

        numeric_train = np.zeros(
            (
                len(X_train),
                0
            ),
            dtype=np.float32
        )

        numeric_val = np.zeros(
            (
                len(X_val),
                0
            ),
            dtype=np.float32
        )

    # --------------------------------------------------------------
    # Categorical
    # --------------------------------------------------------------

    cardinalities = []

    train_cat_columns = []

    val_cat_columns = []

    for col in categorical_cols:

        train_values = (
            X_train[col]
            .astype(str)
        )

        categories = sorted(
            train_values.unique()
        )

        # 0 reserved for unseen validation categories
        mapping = {

            category:
                idx + 1

            for idx, category
            in enumerate(
                categories
            )
        }

        train_encoded = (
            train_values
            .map(lambda value: mapping.get(value, 0))
            .astype(int)
            .to_numpy()
        )

        val_encoded = (
            X_val[col]
            .astype(str)
            .map(lambda value: mapping.get(value, 0))
            .astype(int)
            .to_numpy()
        )

        train_cat_columns.append(
            train_encoded
        )

        val_cat_columns.append(
            val_encoded
        )

        cardinalities.append(
            len(categories) + 1
        )

    if len(
        categorical_cols
    ) > 0:

        categorical_train = (
            np.stack(
                train_cat_columns,
                axis=1
            )
            .astype(
                np.int64
            )
        )

        categorical_val = (
            np.stack(
                val_cat_columns,
                axis=1
            )
            .astype(
                np.int64
            )
        )

    else:

        categorical_train = (
            np.zeros(
                (
                    len(X_train),
                    0
                ),
                dtype=
                    np.int64
            )
        )

        categorical_val = (
            np.zeros(
                (
                    len(X_val),
                    0
                ),
                dtype=
                    np.int64
            )
        )

    return (

        numeric_train,

        categorical_train,

        numeric_val,

        categorical_val,

        cardinalities
    )


# ======================================================================
# 28. LIGHTWEIGHT FT-TRANSFORMER
# ======================================================================

def predict_ft_transformer(
    X_train,
    y_train,
    X_val,
    seed
):

    import torch

    import torch.nn as nn

    from torch.utils.data import (
        TensorDataset,
        DataLoader
    )

    set_all_seeds(
        seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    (
        numeric_train,
        categorical_train,
        numeric_val,
        categorical_val,
        cardinalities
    ) = prepare_ft_transformer_data(
        X_train,
        X_val
    )

    n_numeric = (
        numeric_train.shape[1]
    )

    class LightweightFTTransformer(
        nn.Module
    ):

        def __init__(
            self
        ):

            super().__init__()

            self.numeric_embeddings = (
                nn.ModuleList([

                    nn.Linear(
                        1,
                        FT_D_TOKEN
                    )

                    for _ in range(
                        n_numeric
                    )
                ])
            )

            self.category_embeddings = (
                nn.ModuleList([

                    nn.Embedding(
                        cardinality,
                        FT_D_TOKEN
                    )

                    for cardinality
                    in cardinalities
                ])
            )

            self.cls_token = (
                nn.Parameter(
                    torch.zeros(
                        1,
                        1,
                        FT_D_TOKEN
                    )
                )
            )

            encoder_layer = (
                nn.TransformerEncoderLayer(

                    d_model=
                        FT_D_TOKEN,

                    nhead=
                        FT_N_HEADS,

                    dim_feedforward=
                        FT_D_TOKEN * 2,

                    dropout=
                        0.10,

                    activation=
                        "gelu",

                    batch_first=
                        True
                )
            )

            self.transformer = (
                nn.TransformerEncoder(

                    encoder_layer,

                    num_layers=
                        FT_N_LAYERS
                )
            )

            self.norm = (
                nn.LayerNorm(
                    FT_D_TOKEN
                )
            )

            self.head = (
                nn.Linear(
                    FT_D_TOKEN,
                    1
                )
            )

        def forward(
            self,
            x_numeric,
            x_category
        ):

            tokens = []

            # Numeric tokens
            for idx, layer in enumerate(
                self.numeric_embeddings
            ):

                token = layer(
                    x_numeric[
                        :,
                        idx:idx + 1
                    ]
                )

                tokens.append(
                    token.unsqueeze(1)
                )

            # Category tokens
            for idx, embedding in enumerate(
                self.category_embeddings
            ):

                token = embedding(
                    x_category[
                        :,
                        idx
                    ]
                )

                tokens.append(
                    token.unsqueeze(1)
                )

            if len(tokens) == 0:

                raise RuntimeError(
                    "FT-Transformer received zero features."
                )

            x = torch.cat(
                tokens,
                dim=1
            )

            cls = (
                self.cls_token.expand(
                    x.shape[0],
                    -1,
                    -1
                )
            )

            x = torch.cat(
                [
                    cls,
                    x
                ],
                dim=1
            )

            x = self.transformer(
                x
            )

            cls_output = (
                self.norm(
                    x[:, 0]
                )
            )

            return (
                self.head(
                    cls_output
                )
                .squeeze(1)
            )

    model = (
        LightweightFTTransformer()
        .to(device)
    )

    optimizer = (
        torch.optim.AdamW(

            model.parameters(),

            lr=1e-3,

            weight_decay=
                1e-4
        )
    )

    criterion = (
        nn.BCEWithLogitsLoss()
    )

    dataset = TensorDataset(

        torch.tensor(
            numeric_train,
            dtype=
                torch.float32
        ),

        torch.tensor(
            categorical_train,
            dtype=
                torch.long
        ),

        torch.tensor(
            np.asarray(
                y_train
            ),
            dtype=
                torch.float32
        )
    )

    loader = DataLoader(

        dataset,

        batch_size=
            min(
                FT_BATCH_SIZE,
                len(dataset)
            ),

        shuffle=True,

        num_workers=0
    )

    model.train()

    # Fixed number of epochs.
    # Outer validation fold is NOT used for early stopping.
    for _ in range(
        FT_EPOCHS
    ):

        for (
            batch_numeric,
            batch_category,
            batch_y
        ) in loader:

            batch_numeric = (
                batch_numeric.to(
                    device
                )
            )

            batch_category = (
                batch_category.to(
                    device
                )
            )

            batch_y = (
                batch_y.to(
                    device
                )
            )

            optimizer.zero_grad()

            logits = model(
                batch_numeric,
                batch_category
            )

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            optimizer.step()

    model.eval()

    with torch.no_grad():

        val_numeric_tensor = (
            torch.tensor(
                numeric_val,
                dtype=
                    torch.float32,
                device=device
            )
        )

        val_category_tensor = (
            torch.tensor(
                categorical_val,
                dtype=
                    torch.long,
                device=device
            )
        )

        logits = model(
            val_numeric_tensor,
            val_category_tensor
        )

        probability = (
            torch.sigmoid(
                logits
            )
            .cpu()
            .numpy()
        )

    prediction = (
        probability >= 0.5
    ).astype(int)

    del model

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    gc.collect()

    return (
        prediction,
        probability
    )


# ======================================================================
# 28A. COMMON DENSE PREPROCESSING FOR TABNET / TABPFN
# ======================================================================

def prepare_dense_tabular_data(X_train, X_val):
    """Single-column numeric/categorical inputs plus explicit category metadata."""
    training, evaluation, metadata = encode_single_columns(
        X_train, X_val, scale_numeric=True, clip_numeric=True)
    return (training.to_numpy(dtype=np.float32), evaluation.to_numpy(dtype=np.float32),
            metadata["categorical_indices"], metadata["category_dimensions"])


# ======================================================================
# 28B. TABNET BASELINE
# ======================================================================

def choose_tabnet_batch_sizes(
    n_samples,
    preferred_batch_size,
    preferred_virtual_batch_size,
    minimum_tail_size=16
):
    """
    Avoid a very small final mini-batch.

    With 1,027 samples, batch sizes 128 and 64 both leave a final batch
    containing only three rows. Such a tiny batch can destabilize TabNet's
    Ghost Batch Normalization and make the attention mask NaN. The selected
    batch size keeps the tail empty or at least minimum_tail_size rows.
    """

    if n_samples < 4:
        raise ValueError(
            "TabNet requires at least four training samples."
        )

    batch_size = min(
        int(preferred_batch_size),
        int(n_samples)
    )

    while batch_size > 32:
        remainder = n_samples % batch_size

        if (
            remainder == 0
            or remainder >= minimum_tail_size
        ):
            break

        batch_size -= 1

    virtual_batch_size = min(
        int(preferred_virtual_batch_size),
        batch_size
    )

    # Prefer a virtual batch size that exactly divides the main batch.
    while (
        virtual_batch_size > 2
        and batch_size % virtual_batch_size != 0
    ):
        virtual_batch_size -= 1

    return (
        batch_size,
        virtual_batch_size
    )

def predict_tabnet(
    X_train,
    y_train,
    X_val,
    seed
):
    try:
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier
    except ImportError as exc:
        raise ImportError(
            "TabNet is enabled but pytorch-tabnet is not installed. "
            "In the PyCharm terminal run: pip install pytorch-tabnet"
        ) from exc

    # Disable MKLDNN for this model only. Some Windows CPU combinations of
    # PyTorch and pytorch-tabnet can produce non-finite BatchNorm outputs.
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False

    set_all_seeds(seed)

    X_train_array, X_val_array, cat_idxs, cat_dims = prepare_dense_tabular_data(
        X_train,
        X_val
    )

    (
        batch_size,
        virtual_batch_size
    ) = choose_tabnet_batch_sizes(
        n_samples=len(X_train_array),
        preferred_batch_size=TABNET_BATCH_SIZE,
        preferred_virtual_batch_size=TABNET_VIRTUAL_BATCH_SIZE,
        minimum_tail_size=TABNET_MIN_TAIL_BATCH
    )

    tail_size = len(X_train_array) % batch_size

    print(
        "        TabNet input: "
        f"shape={X_train_array.shape}, "
        f"min={X_train_array.min():.4f}, "
        f"max={X_train_array.max():.4f}, "
        f"finite={np.isfinite(X_train_array).all()}, "
        f"batch={batch_size}, "
        f"virtual_batch={virtual_batch_size}, "
        f"tail={tail_size}"
    )

    model = TabNetClassifier(
        cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=1,
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.AdamW,
        optimizer_params={
            "lr": 5e-3,
            "weight_decay": 1e-5
        },
        clip_value=1.0,
        mask_type="entmax",
        seed=seed,
        verbose=0,
        device_name="cpu"
    )

    # Fixed epochs and no outer-fold early stopping: the validation fold is
    # used only for unbiased scoring, exactly as for the other models.
    try:
        model.fit(
            X_train_array,
            np.asarray(y_train, dtype=np.int64),
            max_epochs=TABNET_EPOCHS,
            patience=0,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            num_workers=0,
            drop_last=False
        )

    except RuntimeError as exc:
        error_text = str(exc).lower()
        numerical_error = (
            "index -1 is out of bounds" in error_text
            or "nan" in error_text
            or "inf" in error_text
        )

        if not numerical_error:
            raise

        print(
            "        TabNet numerical instability detected; "
            "retrying with conservative settings."
        )

        del model
        gc.collect()
        set_all_seeds(seed)

        model = TabNetClassifier(
            cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=1,
            n_d=8,
            n_a=8,
            n_steps=3,
            gamma=1.2,
            lambda_sparse=1e-5,
            optimizer_fn=torch.optim.AdamW,
            optimizer_params={
                "lr": 1e-3,
                "weight_decay": 1e-5
            },
            clip_value=1.0,
            mask_type="entmax",
            seed=seed,
            verbose=0,
            device_name="cpu"
        )

        (
            retry_batch_size,
            retry_virtual_batch_size
        ) = choose_tabnet_batch_sizes(
            n_samples=len(X_train_array),
            preferred_batch_size=64,
            preferred_virtual_batch_size=16,
            minimum_tail_size=TABNET_MIN_TAIL_BATCH
        )

        print(
            "        TabNet retry batches: "
            f"batch={retry_batch_size}, "
            f"virtual_batch={retry_virtual_batch_size}, "
            f"tail={len(X_train_array) % retry_batch_size}"
        )

        model.fit(
            X_train_array,
            np.asarray(y_train, dtype=np.int64),
            max_epochs=TABNET_EPOCHS,
            patience=0,
            batch_size=retry_batch_size,
            virtual_batch_size=retry_virtual_batch_size,
            num_workers=0,
            drop_last=False
        )

    probability = model.predict_proba(X_val_array)[:, 1]
    prediction = (probability >= 0.5).astype(int)

    del model
    gc.collect()

    return prediction, probability


# ======================================================================
# 28C. TABPFN BASELINE
# ======================================================================

def predict_tabpfn(
    X_train,
    y_train,
    X_val,
    seed
):
    try:
        import inspect
        from tabpfn import TabPFNClassifier
    except ImportError as exc:
        raise ImportError(
            "TabPFN is enabled but tabpfn is not installed. "
            "In the PyCharm terminal run: pip install tabpfn"
        ) from exc

    set_all_seeds(seed)

    X_train_array, X_val_array, cat_idxs, cat_dims = prepare_dense_tabular_data(
        X_train,
        X_val
    )

    # Keep compatibility with commonly used TabPFN releases: only pass
    # constructor arguments that exist in the installed version.
    signature = inspect.signature(TabPFNClassifier)
    supported = signature.parameters
    candidate_kwargs = {
        "device": "cpu",
        "categorical_features_indices": cat_idxs,
        "n_estimators": TABPFN_N_ESTIMATORS,
        "random_state": seed,
        "ignore_pretraining_limits": True,
        "model_path": str(TABPFN_MODEL_PATH)
    }

    if cat_idxs and "categorical_features_indices" not in supported:
        raise TypeError("Installed tabpfn cannot accept categorical_features_indices; upgrade tabpfn.")
    if "model_path" not in supported:
        raise TypeError(
            "The installed tabpfn version does not expose the model_path "
            "argument. Upgrade it in the PyCharm terminal with: "
            "pip install --upgrade tabpfn"
        )
    model_kwargs = {
        key: value
        for key, value in candidate_kwargs.items()
        if key in supported
    }

    try:
        model = TabPFNClassifier(**model_kwargs)
        model.fit(
            X_train_array,
            np.asarray(y_train, dtype=np.int64)
        )
        probability = model.predict_proba(X_val_array)[:, 1]
    except Exception as exc:
        raise RuntimeError(
            "TabPFN failed while loading the local model file. Confirm that "
            "TABPFN_MODEL_PATH points to the complete .safetensors file and "
            "that your installed tabpfn version supports CPU inference. "
            f"Original error: {exc}"
        ) from exc

    prediction = (probability >= 0.5).astype(int)

    del model
    gc.collect()

    return prediction, probability


# ======================================================================
# 29. MODEL DISPATCH
# ======================================================================

def evaluate_one_model(
    model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    fold_seed
):

    if model_name == "XGBoost":

        prediction, probability = (
            predict_xgboost(
                X_train,
                y_train,
                X_val
            )
        )

    elif model_name == "RF":

        prediction, probability = (
            predict_random_forest(
                X_train,
                y_train,
                X_val
            )
        )

    elif model_name == "FT-Transformer":

        prediction, probability = (
            predict_ft_transformer(

                X_train,

                y_train,

                X_val,

                seed=
                    fold_seed
            )
        )

    elif model_name == "TabNet":

        prediction, probability = predict_tabnet(
            X_train,
            y_train,
            X_val,
            seed=fold_seed
        )

    elif model_name == "TabPFN":

        prediction, probability = predict_tabpfn(
            X_train,
            y_train,
            X_val,
            seed=fold_seed
        )

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return (
        calculate_binary_metrics(

            y_val,

            prediction,

            probability
        )
    )


# ======================================================================
# 29A. ONE-FIT TRAIN / TEST PREDICTIONS
# ======================================================================

def predict_one_model_once(
    model_name,
    X_train,
    y_train,
    X_eval,
    seed
):
    """Fit one baseline model once and predict one evaluation frame."""

    if model_name == "XGBoost":

        return predict_xgboost(
            X_train,
            y_train,
            X_eval
        )

    if model_name == "RF":

        return predict_random_forest(
            X_train,
            y_train,
            X_eval
        )

    if model_name == "FT-Transformer":

        return predict_ft_transformer(
            X_train,
            y_train,
            X_eval,
            seed=seed
        )

    if model_name == "TabNet":

        return predict_tabnet(
            X_train,
            y_train,
            X_eval,
            seed=seed
        )

    if model_name == "TabPFN":

        return predict_tabpfn(
            X_train,
            y_train,
            X_eval,
            seed=seed
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# ======================================================================
# 30. TOP-N CV
# ======================================================================



# ======================================================================
# 31. INITIAL N VALUES
# ======================================================================

def get_initial_n_values(
    total_features
):

    if total_features <= MIN_FEATURES:

        return [
            total_features
        ]

    values = list(
        range(
            MIN_FEATURES,

            total_features + 1,

            N_SEARCH_STEP
        )
    )

    if total_features not in values:

        values.append(
            total_features
        )

    return sorted(
        set(values)
    )


# ======================================================================
# 32. AGGREGATE TOP-N RESULTS
# ======================================================================

def aggregate_top_n_results(detailed):
    """Fold mean/SD for EACH method × evaluator × N; never average models."""
    rows = []
    for (method, model, n), group in detailed.groupby(["FS_Method", "Evaluator", "N_Features"], sort=False):
        row = {"FS_Method": method, "Evaluator": model, "N_Features": int(n),
               "Number_of_Folds": len(group)}
        for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
            row[metric + "_Mean"] = group[metric].mean()
            row[metric + "_SD"] = group[metric].std(ddof=1)
            row[metric + "_MeanSD"] = f"{row[metric + '_Mean']:.4f} ± {row[metric + '_SD']:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================
# 33. LOCAL N REFINEMENT
# ======================================================================

def determine_refinement_n_values(summary, fs_method, total_features):
    """Union of neighbours of EVERY evaluator's exact F1 peaks; shared N grid."""
    subset = summary.loc[summary["FS_Method"] == fs_method]
    candidates = set()
    for _, group in subset.groupby("Evaluator"):
        best = group["F1_Mean"].max()
        for n in group.loc[group["F1_Mean"] == best, "N_Features"].astype(int):
            candidates.update(n + offset for offset in [-1, 0, 1])
    tested = set(subset["N_Features"].astype(int))
    return sorted(n for n in candidates - tested
                  if min(MIN_FEATURES, total_features) <= n <= total_features)


# ======================================================================
# 34. SEARCH N*
# ======================================================================



# ======================================================================
# 35. CALCULATE N*
# ======================================================================



# ======================================================================
# 35A. FINAL N* TRAIN / CV / HOLDOUT-TEST EVALUATION
# ======================================================================



# ======================================================================
# 36. CREATE WIDE MODEL TABLE
# ======================================================================

def create_five_model_wide_table(
    evaluator_summary
):

    value_columns = [

        "Accuracy_Mean",

        "Precision_Mean",

        "Recall_Mean",

        "F1_Mean",

        "ROC_AUC_Mean"
    ]

    wide = (
        evaluator_summary
        .pivot_table(

            index=[
                "FS_Method",
                "N_Features"
            ],

            columns=
                "Evaluator",

            values=
                value_columns
        )
    )

    wide.columns = [

        f"{model}_{metric}"

        for metric, model
        in wide.columns
    ]

    wide = (
        wide
        .reset_index()
        .sort_values(
            [
                "FS_Method",
                "N_Features"
            ]
        )
    )

    return wide


# ======================================================================
# 37. COMBINED FEATURE RANKINGS
# ======================================================================

def combine_rankings(
    rankings
):

    all_features = sorted(
        set(

            feature

            for ranking
            in rankings.values()

            for feature
            in ranking[
                "Feature"
            ]
        )
    )

    combined = pd.DataFrame({

        "Feature":
            all_features
    })

    for method, ranking in (
        rankings.items()
    ):

        rank_map = dict(
            zip(
                ranking[
                    "Feature"
                ],
                ranking[
                    "Rank"
                ]
            )
        )

        combined[
            method
            + "_Rank"
        ] = (
            combined[
                "Feature"
            ]
            .map(
                rank_map
            )
        )

    return combined


# ======================================================================
# 38. N* FEATURE SETS
# ======================================================================

def build_nstar_feature_table(rankings, nstar_df):
    rows = []
    for _, item in nstar_df.iterrows():
        method, model, n = item["FS_Method"], item["Evaluator"], int(item["N_Star"])
        features = rankings[method]["Feature"].iloc[:n].tolist()
        if len(features) != n:
            raise RuntimeError(f"Final refit has fewer than N* features for {method} × {model}.")
        rows.extend({"FS_Method": method, "Evaluator": model, "N_Star": n,
                     "Rank": rank, "Feature": feature}
                    for rank, feature in enumerate(features, 1))
    return pd.DataFrame(rows)


# ======================================================================
# 39. SPEARMAN RANK STABILITY
# ======================================================================

def ranking_spearman(
    reference_ranking,
    new_ranking
):

    """
    Both methods provide complete rankings
    of the same redundancy-filtered feature universe.

    Spearman rho measures ranking consistency.
    """

    reference_map = dict(
        zip(
            reference_ranking[
                "Feature"
            ],
            reference_ranking[
                "Rank"
            ]
        )
    )

    new_map = dict(
        zip(
            new_ranking[
                "Feature"
            ],
            new_ranking[
                "Rank"
            ]
        )
    )

    common_features = sorted(
        set(
            reference_map
        )
        &
        set(
            new_map
        )
    )

    if len(
        common_features
    ) < 3:

        return np.nan

    reference_values = [

        reference_map[
            feature
        ]

        for feature
        in common_features
    ]

    new_values = [

        new_map[
            feature
        ]

        for feature
        in common_features
    ]

    rho, _ = spearmanr(
        reference_values,
        new_values
    )

    return float(
        rho
    )


# ======================================================================
# 40. JACCARD SUBSET STABILITY
# ======================================================================

def jaccard_index(
    set_a,
    set_b
):

    set_a = set(
        set_a
    )

    set_b = set(
        set_b
    )

    union = (
        set_a
        |
        set_b
    )

    if len(
        union
    ) == 0:

        return np.nan

    intersection = (
        set_a
        &
        set_b
    )

    return (
        len(intersection)
        /
        len(union)
    )


# ======================================================================
# 41. STABILITY ANALYSIS
# ======================================================================



# ======================================================================
# 42. PERFORMANCE + STABILITY SUMMARY
# ======================================================================

def build_comprehensive_fs_summary(nstar_df, stability_summary):
    # Keep a neutral method/model order; no overall score or winner.
    return nstar_df.merge(stability_summary,
                          on=["FS_Method", "Evaluator", "N_Star"],
                          how="left", validate="one_to_one").sort_values(
                              ["FS_Method", "Evaluator"]).reset_index(drop=True)


# ======================================================================
# 43. ASSOCIATION HEATMAP
# ======================================================================

def plot_association_heatmap(
    matrix
):

    plt.rcParams[
        "font.family"
    ] = "Times New Roman"

    plt.rcParams[
        "axes.grid"
    ] = False

    n_features = len(
        matrix
    )

    fig_size = max(
        8,
        n_features * 0.42
    )

    fig, ax = plt.subplots(
        figsize=(
            fig_size,
            fig_size
        )
    )

    image = ax.imshow(

        matrix.values,

        vmin=0,

        vmax=1,

        aspect="auto",

        cmap="coolwarm"
    )

    ax.set_xticks(
        np.arange(
            n_features
        )
    )

    ax.set_yticks(
        np.arange(
            n_features
        )
    )

    ax.set_xticklabels(

        matrix.columns,

        rotation=90,

        fontsize=7
    )

    ax.set_yticklabels(

        matrix.index,

        fontsize=7
    )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        "Association Strength"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "mixed_association_heatmap.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.savefig(
        OUTPUT_DIR /
        "mixed_association_heatmap.svg",

        bbox_inches="tight"
    )

    plt.close()


# ======================================================================
# 44. N* CURVES
# ======================================================================

def plot_nstar_curves(summary, nstar_df):
    plt.rcParams["font.family"] = "Times New Roman"
    for model in EVALUATORS:
        data = summary.loc[summary["Evaluator"] == model]
        for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
            fig, ax = plt.subplots(figsize=(8, 6))
            for method, group in data.groupby("FS_Method", sort=False):
                group = group.sort_values("N_Features")
                line, = ax.plot(group["N_Features"], group[metric + "_Mean"],
                                marker="o", linewidth=1.5, markersize=4, label=method)
                chosen = nstar_df.loc[(nstar_df["FS_Method"] == method)
                                      & (nstar_df["Evaluator"] == model)].iloc[0]
                point = group.loc[group["N_Features"] == int(chosen["N_Star"])].iloc[0]
                ax.scatter(int(chosen["N_Star"]), point[metric + "_Mean"],
                           s=90, marker="*", color=line.get_color(), zorder=5)
            ax.set(xlabel="Number of Selected Features", ylabel=metric.replace("_", "-"),
                   title=f"{model}: selection CV (stars mark F1-selected N*)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False)
            fig.tight_layout()
            safe = model.replace("-", "_")
            for extension in ["png", "svg"]:
                fig.savefig(OUTPUT_DIR / f"Nstar_{safe}_{metric}.{extension}", dpi=300, bbox_inches="tight")
            plt.close(fig)


# ======================================================================
# 45. STABILITY PLOTS
# ======================================================================

def plot_stability_summary(stability_summary):
    plt.rcParams["font.family"] = "Times New Roman"
    # Full-ranking Spearman is method-specific, independent of the evaluator.
    ranking = stability_summary.drop_duplicates("FS_Method")
    items = [("Spearman", "All_methods", ranking)]
    items += [("Jaccard", model, group) for model, group in stability_summary.groupby("Evaluator")]
    for metric, model, group in items:
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = [f"{row.FS_Method} (N={int(row.N_Star)})" if metric == "Jaccard" else row.FS_Method
                  for row in group.itertuples(index=False)]
        ax.bar(labels, group[metric + "_Mean"], yerr=group[metric + "_SD"], capsize=4)
        ax.set(ylabel=f"{metric} Stability", title=model,
               ylim=(-1.05 if metric == "Spearman" else 0, 1.05))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        for extension in ["png", "svg"]:
            fig.savefig(OUTPUT_DIR / f"FS_stability_{metric}_{model.replace('-', '_')}.{extension}",
                        dpi=300, bbox_inches="tight")
        plt.close(fig)


# ======================================================================
# 46. SELECTION FREQUENCY PLOTS
# ======================================================================

def plot_selection_frequency(selection_frequency, nstar_df):
    plt.rcParams["font.family"] = "Times New Roman"
    for (method, model), group in selection_frequency.groupby(["FS_Method", "Evaluator"]):
        n = int(group["N_Star"].iloc[0])
        display = group.nlargest(min(len(group), max(n + 5, 15)), "Selection_Frequency")
        display = display.sort_values("Selection_Frequency")
        fig, ax = plt.subplots(figsize=(8, max(6, len(display) * 0.34)))
        ax.barh(display["Feature"], display["Selection_Frequency"])
        ax.set(xlabel="Selection Frequency", xlim=(0, 1.05), title=f"{method} × {model}; N*={n}")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        safe = (method + "_" + model).replace("-", "_")
        for extension in ["png", "svg"]:
            fig.savefig(OUTPUT_DIR / f"Selection_Frequency_{safe}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)


# ======================================================================
# 47. MAIN
# ======================================================================



# ======================================================================
# RUN
# ======================================================================

# ======================================================================
# 审稿返修：严格折内特征选择、嵌套评价与可恢复输出
# ======================================================================
# 本区仅修改本文件的特征选择/评价流程，不含国家、时间、Optuna、TabPFN SHAP。
# N*搜索的内层分数用于选择，外层五折分数用于评价，两者分别输出。

import argparse
import hashlib
import inspect
import io
import platform
import sys
import time
from contextlib import redirect_stdout
from importlib import metadata as package_metadata
from scipy.stats import norm

INNER_CV_SPLITS = 3
# User-requested fixed supplementary reference, NOT a declared winner.
# These settings do not enter N* selection or the 20-combination review table.
PRIMARY_FS_METHOD = "Boruta-SHAP"
PRIMARY_MODEL = "TabPFN"
BOOTSTRAP_RESAMPLES = 2000
PERMUTATION_RESAMPLES = 5000
CONFIDENCE_LEVEL = 0.95
RUN_ALL23_COMPARISON = True
RUN_STABILITY = True
RESUME = True
MI_N_NEIGHBORS = 3  # sklearn原默认值；仅显式记录，不改变原算法
REVISION_SCHEMA = "nested_fs_per_combination_no_onehot_outer_stability_v2"
_RUN = {}


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      default=_json_default).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _file_hash(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2,
                  default=_json_default, allow_nan=True)
    os.replace(temporary, path)


def _write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def _save(frame, filename):
    _write_csv(OUTPUT_DIR / filename, frame)
    print(f"[Saved] {OUTPUT_DIR / filename}")


def _event(kind, **information):
    path = OUTPUT_DIR / "run_events.jsonl"
    item = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": kind, **information}
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False,
                                default=_json_default) + "\n")


def _versions():
    result = {"Python": sys.version, "Platform": platform.platform()}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost",
                 "torch", "pytorch-tabnet", "tabpfn", "matplotlib", "shap"]:
        try:
            result[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def _settings():
    # 所有保留参数均取自原文件，不凭文稿推测版本或配置。
    return {
        "schema": REVISION_SCHEMA,
        "data_path": str(DATA_PATH), "seed": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "holdout_stratification": "binary_target + original_four_time_groups",
        "time_group_bins": ["-inf", 1999, 2007, 2015, "+inf"],
        "time_group_labels": ["Before_2000", "2000_2007", "2008_2015", "2016_2024"],
        "target_mapping": {"1": 1, "2": 0, "3": 0},
        "outer_splits": FS_CV_SPLITS, "inner_splits": INNER_CV_SPLITS,
        "final_development_selection_splits": FS_CV_SPLITS,
        "evaluators": EVALUATORS,
        "association_threshold": ASSOCIATION_THRESHOLD,
        "minimum_features": MIN_FEATURES, "n_search_step": N_SEARCH_STEP,
        "nstar_selection_rule": NSTAR_SELECTION_RULE,
        "nstar_tie_break": NSTAR_TIE_BREAK,
        "nstar_search": "coarse grid plus immediate neighbours of exact F1 maxima",
        "boruta_rounds": BORUTA_ROUNDS,
        "boruta_auxiliary_model": "XGBoost (original implementation, not RF)",
        "boruta_attributions": "native XGBoost pred_contribs=True, mean absolute margins",
        "boruta_rule": "hit ratio descending, then mean absolute contribution descending",
        "ranking_encoding": "MI/mRMR/LASSO ordinal; Boruta-SHAP native XGBoost categorical; no external onehot",
        "MI": {"estimator": "sklearn.feature_selection.mutual_info_classif",
               "n_neighbors": MI_N_NEIGHBORS,
               "continuous_discretization": "none",
               "discrete_columns": DISCRETE_NUMERIC_COLS + NOMINAL_COLS},
        "L1_logistic": {"C": 1.0, "solver": "liblinear", "max_iter": 4000,
                        "standardized_ordinal_input": True,
                        "rank": "absolute coefficient; zero-score variables remain in ranking"},
        "mRMR": {"relevance": "min-max normalized MI within training portion",
                 "redundancy": "mean mixed association with already-selected variables",
                 "score": "normalized relevance minus mean redundancy",
                 "tie_rule": "first in candidate order, as in original code"},
        "stability_splits": STABILITY_SPLITS,
        "stability_repeats": STABILITY_REPEATS,
        "stability_boruta_rounds": BORUTA_STABILITY_ROUNDS,
        "stability_scope": "ranking and combination-specific fixed-N subsets conditional on development redundancy universe",
        "TabPFN_n_estimators": TABPFN_N_ESTIMATORS,
        "TabPFN_model_path": str(TABPFN_MODEL_PATH),
        "FT_epochs": FT_EPOCHS, "FT_d_token": FT_D_TOKEN,
        "FT_n_heads": FT_N_HEADS, "FT_n_layers": FT_N_LAYERS,
        "FT_batch_size": FT_BATCH_SIZE,
        "TabNet_epochs": TABNET_EPOCHS,
        "TabNet_batch_size": TABNET_BATCH_SIZE,
        "TabNet_virtual_batch_size": TABNET_VIRTUAL_BATCH_SIZE,
        "TabNet_min_tail_batch": TABNET_MIN_TAIL_BATCH,
        "numeric_columns": MODEL_NUMERIC_COLS,
        "nominal_columns": NOMINAL_COLS,
        "threshold": 0.5, "SMOTE": False, "hyperparameter_optimization": False,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_type": "paired class-stratified percentile, conditional on fitted predictions",
        "confidence_level": CONFIDENCE_LEVEL,
        "permutation_resamples": PERMUTATION_RESAMPLES,
        "all23_comparison": RUN_ALL23_COMPARISON,
        "all23_evaluators": EVALUATORS,
        "missing_values": "reject; no imputation",
        "primary_method_for_supplements": PRIMARY_FS_METHOD,
        "primary_model_for_supplements": PRIMARY_MODEL,
        "prediction_encoding": {
            "external_onehot": False, "columns_per_original_feature": 1,
            "XGBoost": "native category; hist; max_cat_to_onehot=1",
            "RF": "training-vocabulary integer codes; may depend on arbitrary nominal order",
            "FT-Transformer": "categorical embeddings; unchanged implementation",
            "TabNet": "cat_idxs/cat_dims; cat_emb_dim=1",
            "TabPFN": "single-column codes and categorical_features_indices",
            "unseen_category_code": 0,
        },
        "outer_selection_robustness": {
            "source": "actual outer-training selections with independently chosen N*",
            "primary": "Nogueira stability (2018), descriptive across overlapping folds",
            "auxiliary": ["pairwise Jaccard", "selection frequencies", "N* variation"],
            "candidate_universe": "complete original predictor list; fold-removed variables remain as zero",
            "test_data_used": False, "additional_predictor_fitting": False,
            "independence_based_CI": False,
        },
        "excluded_modules": ["LOCO", "chronological validation", "Optuna", "TabPFN SHAP"],
    }


def _code_fingerprint():
    # 排版、画图、CI格式调整不应使模型缓存失效；科学计算函数变化则失效。
    names = ["_require_complete_input", "_missing_cells", "clean_data", "convert_target_to_binary", "standardize_ship_type",
             "get_feature_types", "cramers_v", "correlation_ratio",
             "mixed_association_pair", "build_mixed_association_matrix",
             "ordinal_encode_original_features", "calculate_mi_scores",
             "remove_redundant_features", "rank_features_mi", "rank_features_lasso",
             "rank_features_mrmr", "rank_features_boruta_shap", "run_all_feature_rankings",
             "encode_single_columns", "prepare_xgboost_data", "predict_xgboost",
             "predict_random_forest", "prepare_ft_transformer_data", "predict_ft_transformer",
             "prepare_dense_tabular_data", "choose_tabnet_batch_sizes", "predict_tabnet",
             "predict_tabpfn", "predict_one_model_once", "set_all_seeds"]
    return _digest({name: inspect.getsource(globals()[name]) for name in names})


def _fitting_settings(settings):
    """只排除不改变单次排名/模型拟合的选N及结果汇总设置。"""
    excluded = {
        "schema", "data_path", "bootstrap_resamples", "permutation_resamples",
        "confidence_level", "F1_tolerance", "recall_tolerance",
        "no_feasible_policy", "nstar_selection_rule", "nstar_tie_break",
        "nstar_search", "all23_evaluators", "primary_method_for_supplements", "primary_model_for_supplements", "outer_selection_robustness",
    }
    return {key: value for key, value in settings.items() if key not in excluded}


def _prepare_model_cache(settings, versions, data_hash, checkpoint_hash):
    """精确验证后复用原模型缓存；新N*及统计表始终重新生成。"""
    code = _code_fingerprint()
    fitting_signature = _digest({
        "data_sha256": data_hash, "checkpoint_sha256": checkpoint_hash,
        "code": code, "settings": _fitting_settings(settings), "versions": versions,
    })
    signature = fitting_signature
    cache = OUTPUT_DIR / "cache" / signature[:20]
    _RUN.pop("resume_output_dir", None)
    candidates = list(dict.fromkeys([
        OUTPUT_DIR / "run_manifest.json",
        PREVIOUS_OUTPUT_DIR / "per_combination_no_onehot" / "run_manifest.json",
        PREVIOUS_OUTPUT_DIR / "run_manifest.json",
        OUTPUT_DIR.parent / "run_manifest.json",
    ]))
    if RESUME:
        for manifest_path in candidates:
            if not manifest_path.is_file():
                continue
            try:
                with manifest_path.open(encoding="utf-8") as stream:
                    previous = json.load(stream)
                if (previous.get("data_sha256") != data_hash
                        or previous.get("checkpoint_sha256") != checkpoint_hash
                        or previous.get("versions") != versions
                        or _fitting_settings(previous["settings"])
                        != _fitting_settings(settings)):
                    continue
                previous_signature = previous["signature"]
                # 新版本记录独立的拟合签名；旧版本则按原算法完整重算签名。
                if previous.get("model_fitting_signature") == fitting_signature:
                    valid_signature = True
                else:
                    old_science = dict(previous["settings"])
                    for field in ["data_path", "bootstrap_resamples",
                                  "permutation_resamples", "confidence_level"]:
                        old_science.pop(field, None)
                    expected = _digest({
                        "data_sha256": data_hash,
                        "checkpoint_sha256": checkpoint_hash,
                        "code": code, "settings": old_science, "versions": versions,
                    })
                    valid_signature = previous_signature == expected
                previous_cache = Path(previous.get(
                    "model_cache_path",
                    str(manifest_path.parent / "cache" / previous_signature[:20])))
                if not valid_signature or not previous_cache.is_dir():
                    continue
                signature, cache = previous_signature, previous_cache
                _RUN["resume_output_dir"] = manifest_path.parent
                print(f"[Resume compatible model cache] {cache}")
                break
            except (OSError, ValueError, KeyError, TypeError):
                continue
    _RUN["signature"] = signature
    _RUN["fitting_signature"] = fitting_signature
    _RUN["cache"] = cache
    cache.mkdir(parents=True, exist_ok=True)


def _require_dependencies():
    import importlib.util
    missing = []
    for name in ["xgboost", "torch", "pytorch_tabnet", "tabpfn"]:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    if missing:
        raise ImportError("Required packages are missing: " + ", ".join(missing))
    check_model_dependencies()


def _missing_cells(frame):
    mask = frame.isna().copy()
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            text = frame[column].astype(str).str.strip().str.casefold()
            mask[column] = mask[column] | text.isin(
                ["unknown", "missing", "nan", "none", "null", "n/a", "na", "", "?"])
    return mask


def _data_and_original_split():
    raw = load_dataset()
    converted = convert_target_to_binary(raw)
    # 与原clean_data顺序完全一致：先二分类映射，再完整行去重、重置索引。
    identity = converted.drop_duplicates().copy()
    source_rows = identity.index.to_numpy() + 2
    identity = identity.reset_index(drop=True)
    df = clean_data(converted)
    if len(identity) != len(df):
        raise RuntimeError("Cleaning changed row identities unexpectedly.")
    country_info = df["Country"].astype(str).copy()
    year_info = pd.to_numeric(df["Year"], errors="coerce").copy()
    X = df.drop(columns=[c for c in [TARGET_COL, "Country", "Year"]
                         if c in df.columns]).copy()
    y = df[TARGET_COL].astype(int).copy()
    get_feature_types(X)
    # 下面的分组、联合分层、随机种子及test_size逐项保留原main代码。
    time_group = pd.cut(year_info, bins=[-np.inf, 1999, 2007, 2015, np.inf],
                        labels=["Before_2000", "2000_2007", "2008_2015", "2016_2024"],
                        include_lowest=True)
    stratify_label = y.astype(str) + "__" + time_group.astype(str)
    all_indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        all_indices, test_size=TEST_SIZE, stratify=stratify_label,
        random_state=RANDOM_STATE)
    meta = pd.DataFrame({
        "Original_Index": all_indices, "Source_CSV_Row": source_rows,
        "Sample_ID": [f"row_{int(i):06d}" for i in all_indices],
        "File_Name": identity["File_Name"].astype(str).to_numpy()
        if "File_Name" in identity else "",
        "Country": country_info.to_numpy(), "Year": year_info.to_numpy(),
        "Time_Group": time_group.astype(str).to_numpy(), "Target": y.to_numpy(),
    }, index=X.index)
    for label, indices in [("Train", train_idx), ("Holdout_Test", test_idx)]:
        table = meta.loc[indices].copy()
        table["Dataset"] = label
        _save(table, "train_indices.csv" if label == "Train" else "test_indices.csv")
    audit = []
    missing = _missing_cells(X)
    for col in X.columns:
        source_missing = _missing_cells(identity[[col]])[col] if col in identity else missing[col]
        audit.append({"Feature": col, "N": len(X),
                      "Original_Missing_or_Unknown": int(source_missing.sum()),
                      "Cleaned_Missing_or_Unknown": int(missing[col].sum()),
                      "Missing_Rate": float(missing[col].mean()),
                      "Note": "Recorded zeros remain observed; no inferred corrections or Clarkson lookup"})
    _save(pd.DataFrame(audit), "DATA_MISSINGNESS_AUDIT.csv")
    _save(meta, "SAMPLE_MANIFEST.csv")
    return X, y, meta, train_idx, test_idx


def _ids(frame):
    return [int(i) for i in frame.index]


def _rank_context(X_train, y_train, X_val=None, y_val=None,
                  seed=42, rounds=None, scope="", apply_redundancy=True):
    """只读取当前训练部分的X/y来计算关联、冗余、编码和排名。"""
    rounds = BORUTA_ROUNDS if rounds is None else rounds
    key = _digest({"kind": "rankings", "signature": _RUN["signature"],
                   "train_ids": _ids(X_train), "columns": list(X_train.columns),
                   "seed": seed, "rounds": rounds, "redundancy": apply_redundancy})
    folder = _RUN["cache"] / "rankings" / key
    done = folder / "completed.json"
    if RESUME and done.is_file():
        with open(done, encoding="utf-8") as stream:
            info = json.load(stream)
        retained = info["retained_features"]
        association = pd.read_csv(folder / "association.csv", index_col=0)
        removed = pd.read_csv(folder / "removed.csv")
        rankings = {method: pd.read_csv(folder / f"ranking_{method.replace('-', '_')}.csv")
                    for method in ["MI", "LASSO", "mRMR", "Boruta-SHAP"]}
        print(f"[Resume rankings] {scope}")
    else:
        association = build_mixed_association_matrix(X_train)
        if apply_redundancy:
            retained, removed = remove_redundant_features(
                X_train, y_train, association, threshold=ASSOCIATION_THRESHOLD)
        else:
            retained, removed = list(X_train.columns), pd.DataFrame()
        removed = removed.reindex(columns=["Removed_Feature", "Retained_Feature",
                                          "Association", "Removed_MI", "Retained_MI"])
        rankings = run_all_feature_rankings(
            X_train[retained], y_train, association.loc[retained, retained],
            boruta_rounds=rounds, seed=seed)
        folder.mkdir(parents=True, exist_ok=True)
        assoc_out = association.reset_index().rename(columns={"index": "Feature"})
        _write_csv(folder / "association.csv", assoc_out)
        _write_csv(folder / "removed.csv", removed)
        for method, ranking in rankings.items():
            _write_csv(folder / f"ranking_{method.replace('-', '_')}.csv", ranking)
        lasso = rankings["LASSO"]
        _write_json(done, {"cache_key": key, "scope": scope,
                          "train_ids": _ids(X_train), "seed": seed, "rounds": rounds,
                          "retained_features": retained,
                          "lasso_nonzero_count": int((lasso["Score"] != 0).sum()),
                          "lasso_nonzero_features": lasso.loc[lasso["Score"] != 0, "Feature"].tolist(),
                          "apply_redundancy": apply_redundancy})
    context = {"X_train": X_train[retained].copy(), "y_train": y_train.copy(),
               "X_val": X_val[retained].copy() if X_val is not None else None,
               "y_val": y_val.copy() if y_val is not None else None,
               "rankings": rankings, "association": association,
               "retained_features": retained, "removed": removed,
               "cache_key": key, "scope": scope}
    return context


class _Tee:
    def __init__(self, console, buffer):
        self.console, self.buffer = console, buffer

    def write(self, value):
        self.console.write(value)
        self.buffer.write(value)
        return len(value)

    def flush(self):
        self.console.flush()





def _predict_cached(model_name, X_train, y_train, X_eval, seed, scope):
    effective_seed = RANDOM_STATE if model_name in ["XGBoost", "RF"] else seed
    key = _digest({"kind": "prediction", "signature": _RUN["signature"],
                   "train_ids": _ids(X_train), "eval_ids": _ids(X_eval),
                   "features": list(X_train.columns), "model": model_name,
                   "seed": effective_seed})
    folder = _RUN["cache"] / "predictions" / key
    done = folder / "completed.json"
    if RESUME and done.is_file():
        values = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
        prediction = values["Prediction"].to_numpy(dtype=int)
        probability = values["Probability_Class1"].to_numpy(dtype=float)
        if values["Original_Index"].tolist() != _ids(X_eval):
            raise RuntimeError("Prediction-cache row identity mismatch.")
        print(f"[Resume prediction] {scope} | {model_name}")
    else:
        training, evaluation = X_train, X_eval
        buffer = io.StringIO()
        start = time.perf_counter()
        try:
            with redirect_stdout(_Tee(sys.stdout, buffer)):
                prediction, probability = predict_one_model_once(
                    model_name, training, y_train, evaluation, seed=seed)
        except Exception as error:
            _event("model_failed", scope=scope, model=model_name,
                   cache_key=key, error=repr(error))
            raise  # 不跳过失败的模型，确保20个组合完整报告
        prediction = np.asarray(prediction, dtype=int).reshape(-1)
        probability = np.asarray(probability, dtype=float).reshape(-1)
        if len(probability) != len(X_eval) or len(prediction) != len(X_eval):
            raise RuntimeError("Prediction length does not match evaluation frame.")
        if (not np.isfinite(probability).all()
                or ((probability < 0) | (probability > 1)).any()
                or not np.isin(prediction, [0, 1]).all()):
            raise RuntimeError("Model returned invalid class predictions/probabilities.")
        folder.mkdir(parents=True, exist_ok=True)
        _write_csv(folder / "predictions.csv", pd.DataFrame({
            "Original_Index": _ids(X_eval), "Prediction": prediction,
            "Probability_Class1": probability}))
        log = buffer.getvalue()
        (folder / "model_stdout.txt").write_text(log, encoding="utf-8")
        _, _, encoding = encode_single_columns(training, evaluation)
        encoding["model"] = model_name
        encoding["external_onehot"] = False
        encoding["fit_scope"] = "training rows only"
        if model_name == "FT-Transformer":
            numeric, categorical = get_feature_types(training)
            encoding["internal_numeric_columns"] = numeric
            encoding["internal_categorical_columns"] = categorical
        _write_json(folder / "input_encoding.json", encoding)
        retry = "retrying with conservative settings" in log
        _write_json(done, {"scope": scope, "cache_key": key, "model": model_name,
                          "train_ids": _ids(X_train), "eval_ids": _ids(X_eval),
                          "features": list(X_train.columns), "seed": effective_seed,
                          "seconds": time.perf_counter() - start,
                          "TabNet_conservative_retry_used": retry,
                          "TabNet_retry_config": {"n_d": 8, "n_a": 8, "n_steps": 3,
                              "gamma": 1.2, "lambda_sparse": 1e-5,
                              "lr": 1e-3, "weight_decay": 1e-5} if retry else None})
        _event("model_completed", scope=scope, model=model_name, cache_key=key,
               seconds=time.perf_counter() - start)
    return prediction, probability, key


def _prediction_table(X_eval, y_eval, prediction, probability, **information):
    table = _RUN["meta"].loc[X_eval.index].copy()
    table["Target"] = np.asarray(y_eval, dtype=int)
    table["Prediction"] = prediction
    table["Probability_Class1"] = probability
    table["Dataset"] = np.where(
        table["Original_Index"].isin(_RUN.get("test_ids", [])),
        "Holdout_Test", "Development")
    if "Outer_Fold" in information:
        table["Dataset"] = "Development_Outer_Validation"
    truth, predicted = np.asarray(y_eval), np.asarray(prediction)
    table["Error_Type"] = np.select(
        [(truth == 1) & (predicted == 1), (truth == 0) & (predicted == 0),
         (truth == 0) & (predicted == 1), (truth == 1) & (predicted == 0)],
        ["TP", "TN", "FP", "FN"], default="Invalid")
    table["Is_Correct"] = truth == predicted
    for key, value in information.items():
        table[key] = value
    return table.reset_index(drop=True)


def calculate_n_star(summary):
    """Per combination F1 maximum on evaluated N; exact ties choose smaller N."""
    if summary.empty:
        raise ValueError("No evaluated candidates are available.")
    rows = []
    for (method, model), group in summary.groupby(["FS_Method", "Evaluator"], sort=False):
        if not np.isfinite(group["F1_Mean"].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite F1 for {method} × {model}.")
        best = group["F1_Mean"].max()
        peaks = group.loc[group["F1_Mean"] == best].sort_values("N_Features")
        chosen = peaks.iloc[0]
        row = {"FS_Method": method, "Evaluator": model, "N_Star": int(chosen["N_Features"]),
               "Best_F1": best, "Best_Recall": group["Recall_Mean"].max(),
               "Selection_Rule": NSTAR_SELECTION_RULE, "Tie_Break": NSTAR_TIE_BREAK,
               "Exact_F1_Tie_Count": len(peaks), "Evaluated_N_Count": group["N_Features"].nunique(),
               "F1_Drop": 0.0, "Recall_Drop": group["Recall_Mean"].max() - chosen["Recall_Mean"],
               "Scope": "within-combination selection CV; no overall winner selected"}
        for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
            row[metric + "_at_NStar"] = chosen[metric + "_Mean"]
            row[metric + "_SD_at_NStar"] = chosen[metric + "_SD"]
        rows.append(row)
    return pd.DataFrame(rows)


def _cv_contexts(X, y, splits, seed, scope):
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    contexts = []
    for fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        context = _rank_context(X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va],
                                seed=RANDOM_STATE, rounds=BORUTA_ROUNDS,
                                scope=f"{scope}/fold_{fold}")
        context["fold"] = fold
        contexts.append(context)
    return contexts


def _checked_aggregate(detailed, expected_folds):
    keys = ["FS_Method", "N_Features", "Evaluator"]
    if detailed.duplicated(keys + ["Fold"]).any():
        raise RuntimeError("Duplicate combination/N/fold rows.")
    counts = detailed.groupby(keys).size()
    if not (counts == expected_folds).all():
        raise RuntimeError("Incomplete fold results for a combination.")
    model_counts = detailed.groupby(["FS_Method", "N_Features", "Fold"])["Evaluator"].nunique()
    if not (model_counts == len(EVALUATORS)).all():
        raise RuntimeError("The shared candidate grid is missing an evaluator.")
    return aggregate_top_n_results(detailed)


def _search_cv(contexts, scope, available_counts=None):
    """N和模型循环只使用每个训练折的排名，不接受完整开发集排名。"""
    rows = []
    scope_dir = OUTPUT_DIR / "selection_runs" / scope
    scope_dir.mkdir(parents=True, exist_ok=True)
    methods = ["MI", "LASSO", "mRMR", "Boruta-SHAP"]
    maximum = {method: min(len(c["rankings"][method]) for c in contexts)
               for method in methods}
    if available_counts is not None:
        maximum = {method: min(count, available_counts[method]) for method, count in maximum.items()}

    def evaluate(method, n):
        for context in contexts:
            fold = context["fold"]
            features = context["rankings"][method]["Feature"].iloc[:n].tolist()
            if len(features) != n:
                raise RuntimeError("Requested feature count is unavailable in a fold.")
            training, evaluation = context["X_train"][features], context["X_val"][features]
            for model in EVALUATORS:
                print(f"[{scope}] {method} | N={n} | fold={fold} | {model}")
                prediction, probability, key = _predict_cached(
                    model, training, context["y_train"], evaluation,
                    seed=RANDOM_STATE + fold, scope=f"{scope}/{method}/N{n}/fold{fold}")
                row = {"FS_Method": method, "N_Features": n, "Evaluator": model,
                       "Fold": fold, "Selection_Scope": scope,
                       "Selected_Features": " | ".join(features), "Cache_Key": key,
                       **calculate_binary_metrics(context["y_val"], prediction, probability)}
                rows.append(row)
                _write_csv(scope_dir / "partial_fold_metrics.csv", pd.DataFrame(rows))

    for method in methods:
        initial = set(get_initial_n_values(maximum[method]))
        # 已经花时间评估过的候选N也保留；只借用N列表，不复用旧容差结论。
        previous_output = _RUN.get("resume_output_dir")
        if RESUME and previous_output is not None:
            previous_grid = (previous_output / "selection_runs" / scope
                             / "each_model_summary.csv")
            if previous_grid.is_file():
                previous = pd.read_csv(previous_grid, float_precision="round_trip")
                extra = previous.loc[previous["FS_Method"] == method, "N_Features"]
                initial.update(int(n) for n in extra
                               if 1 <= int(n) <= maximum[method])
        for n in sorted(initial):
            evaluate(method, n)
    detailed = pd.DataFrame(rows)
    evaluator_summary = _checked_aggregate(detailed, len(contexts))
    for method in methods:
        for n in determine_refinement_n_values(evaluator_summary, method, maximum[method]):
            evaluate(method, n)
    detailed = pd.DataFrame(rows)
    evaluator_summary = _checked_aggregate(detailed, len(contexts))
    nstar = calculate_n_star(evaluator_summary)
    _write_csv(scope_dir / "fold_metrics.csv", detailed)
    _write_csv(scope_dir / "each_model_summary.csv", evaluator_summary)
    _write_csv(scope_dir / "nstar.csv", nstar)
    # 将实际训练折特征集合及样本ID保存，后续调优代码可按同一折重新使用。
    manifests = []
    for context in contexts:
        for method, ranking in context["rankings"].items():
            manifests.append({"Selection_Scope": scope, "Fold": context["fold"],
                              "FS_Method": method, "Ranking_Cache_Key": context["cache_key"],
                              "Train_IDs": json.dumps(_ids(context["X_train"])),
                              "Validation_IDs": json.dumps(_ids(context["X_val"])),
                              "Ordered_Features": " | ".join(ranking["Feature"].tolist())})
    _write_csv(scope_dir / "fold_rankings_manifest.csv", pd.DataFrame(manifests))
    return detailed, evaluator_summary, nstar


def _nested_evaluation(X, y):
    outer = StratifiedKFold(n_splits=FS_CV_SPLITS, shuffle=True,
                            random_state=RANDOM_STATE)
    metrics, predictions, selections, all23_metrics, all23_predictions = [], [], [], [], []
    for fold, (tr, va) in enumerate(outer.split(X, y), start=1):
        print(f"\n{'=' * 72}\nOUTER FOLD {fold}/{FS_CV_SPLITS}\n{'=' * 72}")
        train, valid = X.iloc[tr], X.iloc[va]
        train_y, valid_y = y.iloc[tr], y.iloc[va]
        inner_seed = RANDOM_STATE + 100 * fold
        contexts = _cv_contexts(train, train_y, INNER_CV_SPLITS,
                                 inner_seed, f"outer_{fold}_inner")
        reference = _rank_context(train, train_y, valid, valid_y,
                                  seed=RANDOM_STATE, scope=f"outer_{fold}_refit")
        _, _, nstar = _search_cv(
            contexts, f"outer_{fold}_inner",
            available_counts={method: len(ranking) for method, ranking in reference["rankings"].items()})
        _save(nstar.assign(Outer_Fold=fold), f"outer_folds/fold_{fold}_NSTAR.csv")
        fold_metrics, fold_predictions = [], []
        for _, selected in nstar.iterrows():
            method, model, n = selected["FS_Method"], selected["Evaluator"], int(selected["N_Star"])
            features = reference["rankings"][method]["Feature"].iloc[:n].tolist()
            if len(features) != n:
                raise RuntimeError("Outer refit has fewer features than selected N*.")
            selections.append({"Outer_Fold": fold, "FS_Method": method, "Evaluator": model, "N_Star": n,
                               "Selection_Rule": selected["Selection_Rule"],
                               "Tie_Break": selected["Tie_Break"],
                               "Selected_Features": " | ".join(features),
                               "Selected_Features_JSON": json.dumps(features, ensure_ascii=False),
                               "Available_Features_JSON": json.dumps(reference["retained_features"], ensure_ascii=False),
                               "N_Available_Outer_Train": len(reference["retained_features"]),
                               "SelectionCV_F1_at_NStar": selected["F1_at_NStar"],
                               "Inner_CV_Splits": INNER_CV_SPLITS,
                               "Train_IDs": json.dumps(_ids(train)),
                               "Validation_IDs": json.dumps(_ids(valid)),
                               "Inner_Split_Seed": inner_seed,
                               "Ranking_Cache_Key": reference["cache_key"]})
            pred, prob, key = _predict_cached(
                model, train[features], train_y, valid[features],
                seed=RANDOM_STATE + fold,
                scope=f"outer_{fold}/{method}/{model}/selected_N{n}")
            row = {"FS_Method": method, "Evaluator": model, "Outer_Fold": fold,
                   "Fold": fold, "N_Star": n,
                   "Selected_Features": " | ".join(features), "Cache_Key": key,
                   "Selection_Rule": selected["Selection_Rule"],
                   **calculate_binary_metrics(valid_y, pred, prob)}
            fold_metrics.append(row)
            fold_predictions.append(_prediction_table(
                valid, valid_y, pred, prob, FS_Method=method, Evaluator=model,
                Outer_Fold=fold, N_Star=n, Cache_Key=key))
            _save(pd.DataFrame(fold_metrics), f"outer_folds/fold_{fold}_metrics.csv")
            _save(pd.concat(fold_predictions, ignore_index=True),
                  f"outer_folds/fold_{fold}_predictions.csv")
        metrics.extend(fold_metrics)
        predictions.extend(fold_predictions)
        if RUN_ALL23_COMPARISON:
            # 同一外层训练/验证划分；全特征基线每个模型只拟合一次，供四方法共用。
            for model in EVALUATORS:
                pred, prob, key = _predict_cached(
                    model, train, train_y, valid, seed=RANDOM_STATE + fold,
                    scope=f"outer_{fold}/all23_{model}")
                all23_metrics.append({"Evaluator": model, "Outer_Fold": fold,
                                      "N_Features": len(X.columns),
                                      **calculate_binary_metrics(valid_y, pred, prob)})
                all23_predictions.append(_prediction_table(
                    valid, valid_y, pred, prob, Evaluator=model,
                    Feature_Scheme="All23", N_Features=len(X.columns),
                    Outer_Fold=fold, Cache_Key=key))
            _save(pd.DataFrame(all23_metrics), "ALL23_OUTER_CV_ALL_FOLDS.csv")
            _save(pd.concat(all23_predictions, ignore_index=True),
                  "ALL23_OOF_PREDICTIONS.csv")
        _save(pd.DataFrame(selections), "OUTER_SELECTED_FEATURES.csv")
        _save(pd.DataFrame(metrics), "OUTER_CV_ALL_FOLDS.csv")
        _save(pd.concat(predictions, ignore_index=True), "OUTER_CV_OOF_PREDICTIONS.csv")
    detailed = pd.DataFrame(metrics)
    oof = pd.concat(predictions, ignore_index=True)
    for (_, _), group in oof.groupby(["FS_Method", "Evaluator"]):
        if len(group) != len(X) or group["Original_Index"].nunique() != len(X):
            raise RuntimeError("OOF rows must predict each development observation once.")
    summary = _outer_summary(detailed)
    _save(summary, "OUTER_CV_MODEL_SUMMARY.csv")
    _save(pd.DataFrame(selections), "OUTER_SELECTED_FEATURES.csv")
    if all23_metrics:
        _all23_outer_tables(detailed, pd.DataFrame(all23_metrics),
                            pd.concat(all23_predictions, ignore_index=True), len(X))
    export_outer_selection_robustness(pd.DataFrame(selections), list(X.columns), summary)
    return detailed, summary, oof



def nogueira_stability(selection_matrix):
    """Nogueira, Sechidis & Brown (JMLR 2018), Definition 4.

    Rows are actual selections across outer folds, columns are a FIXED universe
    of original candidate variables. Different row sums are allowed. For M
    folds, s_j^2 = M/(M-1) * pi_j*(1-pi_j), and
    Phi = 1 - mean(s_j^2) / ((k_bar/p)*(1-k_bar/p)).
    Negative estimates are retained. All-zero/all-one matrices are undefined.
    Overlapping CV training sets imply descriptive use, not independent-sample
    confidence intervals or hypothesis tests.
    https://jmlr.org/papers/v18/17-514.html
    """
    matrix = np.asarray(selection_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError("Nogueira stability requires M>=2 and p>=1.")
    if not np.isfinite(matrix).all() or not np.isin(matrix, [0, 1]).all():
        raise ValueError("Selection matrix must contain only binary 0/1 entries.")
    m, p = matrix.shape
    frequency = matrix.mean(axis=0)
    variance = (m / (m - 1)) * frequency * (1.0 - frequency)
    fraction = float(matrix.mean())
    denominator = fraction * (1.0 - fraction)
    if fraction == 0.0:
        score, status = np.nan, "undefined_no_features_selected_in_any_fold"
    elif fraction == 1.0:
        score, status = np.nan, "undefined_all_candidates_selected_in_every_fold"
    else:
        score = float(1.0 - variance.mean() / denominator)
        status = "defined_descriptive_overlapping_outer_folds"
    return {"Nogueira_Stability": score, "Nogueira_Status": status,
            "Nogueira_Mean_Selection_Variance": float(variance.mean()),
            "Nogueira_Chance_Denominator": denominator,
            "Mean_Selected_Fraction": fraction,
            "Number_of_Outer_Folds": m, "Number_of_Candidate_Features": p,
            "Selection_Frequencies": frequency, "Selection_Variances": variance}


def _parse_outer_list(row, json_column, fallback_column=None):
    if json_column in row and pd.notna(row[json_column]):
        values = json.loads(str(row[json_column]))
        if not isinstance(values, list):
            raise ValueError(f"{json_column} must be a JSON list.")
        return values
    if fallback_column is not None:
        text = row.get(fallback_column, "")
        return [] if pd.isna(text) or str(text).strip() == "" else str(text).split(" | ")
    return None


def _outer_fold_split_audit(selections):
    """Verify that all combinations used the same outer folds and no holdout IDs."""
    required = {"Train_IDs", "Validation_IDs"}
    if not required.issubset(selections.columns):
        return pd.DataFrame(), pd.DataFrame(), "split_IDs_not_recorded_in_source"
    rows, overlap_rows, split_sets = [], [], {}
    holdout = set(_RUN.get("test_ids", []))
    expected_train = set(_RUN.get("train_ids", []))
    common_universe, all_validation = None, set()
    for fold, group in selections.groupby("Outer_Fold", sort=True):
        train_sets = [set(json.loads(str(value))) for value in group["Train_IDs"]]
        valid_sets = [set(json.loads(str(value))) for value in group["Validation_IDs"]]
        training, validation = train_sets[0], valid_sets[0]
        if any(part != training for part in train_sets) or any(part != validation for part in valid_sets):
            raise RuntimeError(f"Combinations do not share identical IDs in outer fold {fold}.")
        if training & validation or (training | validation) & holdout:
            raise RuntimeError("Outer fold IDs overlap validation/holdout data.")
        universe = training | validation
        if common_universe is None:
            common_universe = universe
        if universe != common_universe or (expected_train and universe != expected_train):
            raise RuntimeError("Outer folds do not cover the same complete development set.")
        if all_validation & validation:
            raise RuntimeError("An observation appears in multiple outer validation folds.")
        all_validation.update(validation)
        split_sets[int(fold)] = (training, validation)
        rows.append({"Outer_Fold": int(fold), "N_Train": len(training), "N_Validation": len(validation),
                     "Train_Validation_Intersection": len(training & validation),
                     "Holdout_Intersection": len(universe & holdout),
                     "All_Combinations_Share_These_IDs": True,
                     "Train_IDs": json.dumps(sorted(training)),
                     "Validation_IDs": json.dumps(sorted(validation))})
    if all_validation != common_universe:
        raise RuntimeError("Outer validation folds do not predict every development observation once.")
    folds = sorted(split_sets)
    for i, first in enumerate(folds):
        for second in folds[i + 1:]:
            train_a, valid_a = split_sets[first]
            train_b, valid_b = split_sets[second]
            overlap_rows.append({"Outer_Fold_A": first, "Outer_Fold_B": second,
                                 "Train_Intersection": len(train_a & train_b),
                                 "Train_Union": len(train_a | train_b),
                                 "Train_Jaccard": len(train_a & train_b) / len(train_a | train_b),
                                 "Validation_Intersection": len(valid_a & valid_b),
                                 "Interpretation": "overlapping training sets; descriptive stability only"})
    return pd.DataFrame(rows), pd.DataFrame(overlap_rows), "passed"


def build_outer_selection_robustness(selections, candidate_features):
    """Aggregate the ACTUAL five outer selections for each method/model pair.

    No final-development N*, test labels, full-data ranking or new model fit is
    used. Candidate variables removed by a fold's redundancy filter stay in the
    common universe and are coded 0. Legacy CSVs without availability metadata
    remain usable, without inventing which variables were available in a fold.
    """
    selections = selections.copy()
    candidates = list(candidate_features)
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("Original candidate feature universe must be nonempty and unique.")
    keys = ["FS_Method", "Evaluator"]
    required = keys + ["Outer_Fold", "N_Star"]
    if any(column not in selections for column in required):
        raise ValueError("Incomplete outer selection table schema.")
    if selections.duplicated(keys + ["Outer_Fold"]).any():
        raise ValueError("Duplicate outer fold selection for a combination.")
    folds = list(range(1, FS_CV_SPLITS + 1))
    expected_combinations = {(method, model) for method in ["MI", "LASSO", "mRMR", "Boruta-SHAP"]
                             for model in EVALUATORS}
    actual_combinations = set(map(tuple, selections[keys].drop_duplicates().to_numpy()))
    if actual_combinations != expected_combinations:
        raise ValueError("Outer robustness requires all configured method/model combinations.")
    rows, pairwise, binary, binary_long, selected_long, frequencies, n_summaries, n_wide, n_distribution = ([] for _ in range(9))
    candidate_set = set(candidates)
    for (method, model), group in selections.groupby(keys, sort=True):
        group = group.sort_values("Outer_Fold")
        if group["Outer_Fold"].tolist() != folds:
            raise ValueError(f"Incomplete or invalid outer folds for {method} × {model}.")
        selected_sets, available_sets, matrix_rows, counts = [], [], [], []
        for _, item in group.iterrows():
            features = _parse_outer_list(item, "Selected_Features_JSON", "Selected_Features")
            available = _parse_outer_list(item, "Available_Features_JSON")
            n = int(item["N_Star"])
            if n != item["N_Star"] or len(features) != n or len(set(features)) != n:
                raise ValueError("Selected feature count does not match N* or contains duplicates.")
            if not set(features).issubset(candidate_set):
                raise ValueError("Selected features outside the original candidate universe.")
            if available is not None and (len(set(available)) != len(available)
                                          or not set(available).issubset(candidate_set)
                                          or not set(features).issubset(set(available))):
                raise ValueError("Invalid available-feature metadata for an outer fold.")
            fold = int(item["Outer_Fold"])
            base = {"FS_Method": method, "Evaluator": model, "Outer_Fold": fold, "N_Star": n}
            selected = set(features)
            encoded = [int(feature in selected) for feature in candidates]
            binary.append({**base, **dict(zip(candidates, encoded))})
            rank_map = {feature: rank for rank, feature in enumerate(features, 1)}
            for feature, flag in zip(candidates, encoded):
                eligible = feature in available if available is not None else np.nan
                status = ("selected" if flag else
                          "available_not_selected" if available is not None and eligible else
                          "removed_before_top_N_selection" if available is not None else
                          "not_selected_availability_not_recorded")
                binary_long.append({**base, "Feature": feature, "Selected": flag,
                                    "Selected_Rank": rank_map.get(feature, np.nan),
                                    "Available_After_Redundancy": eligible, "Selection_Status": status})
            selected_long.extend({**base, "Rank": rank, "Feature": feature}
                                 for rank, feature in enumerate(features, 1))
            matrix_rows.append(encoded)
            selected_sets.append(selected)
            available_sets.append(set(available) if available is not None else None)
            counts.append(n)
        matrix = np.asarray(matrix_rows, dtype=int)
        estimate = nogueira_stability(matrix)
        combination_pairs = []
        for i, first in enumerate(folds):
            for j in range(i + 1, len(folds)):
                second = folds[j]
                a, b = selected_sets[i], selected_sets[j]
                intersection, union = a & b, a | b
                value = len(intersection) / len(union) if union else np.nan
                pair = {"FS_Method": method, "Evaluator": model,
                        "Outer_Fold_A": first, "Outer_Fold_B": second,
                        "N_Star_A": len(a), "N_Star_B": len(b),
                        "Intersection_Count": len(intersection), "Union_Count": len(union),
                        "Only_A_Count": len(a - b), "Only_B_Count": len(b - a),
                        "Symmetric_Difference_Count": len(a ^ b), "Jaccard": value,
                        "Max_Jaccard_Given_Sizes": min(len(a), len(b)) / max(len(a), len(b)) if union else np.nan,
                        "Expected_Random_Intersection": len(a) * len(b) / len(candidates),
                        "Shared_Features": " | ".join(f for f in candidates if f in intersection),
                        "Only_A_Features": " | ".join(f for f in candidates if f in a - b),
                        "Only_B_Features": " | ".join(f for f in candidates if f in b - a),
                        "Scope": "actual fold-specific N*; pairwise values are dependent"}
                combination_pairs.append(pair)
                pairwise.append(pair)
        m = len(folds)
        availability_known = all(part is not None for part in available_sets)
        for position, feature in enumerate(candidates):
            selected_count = int(matrix[:, position].sum())
            availability = sum(feature in part for part in available_sets) if availability_known else np.nan
            denominator = estimate["Nogueira_Chance_Denominator"]
            frequencies.append({"FS_Method": method, "Evaluator": model, "Feature": feature,
                                "Selection_Count": selected_count, "Total_Outer_Folds": m,
                                "Selection_Frequency": selected_count / m,
                                "Selected_Folds": " | ".join(str(folds[i]) for i in range(m) if matrix[i, position]),
                                "Available_After_Redundancy_Count": availability,
                                "Availability_Recorded": availability_known,
                                "Conditional_Frequency_When_Available": selected_count / availability
                                if availability_known and availability > 0 else np.nan,
                                "Unbiased_Selection_Variance": estimate["Selection_Variances"][position],
                                "Nogueira_Variance_Contribution": estimate["Selection_Variances"][position]
                                / (len(candidates) * denominator) if denominator > 0 else np.nan})
        count_array = np.asarray(counts, dtype=int)
        unique_counts, repetitions = np.unique(count_array, return_counts=True)
        modes = unique_counts[repetitions == repetitions.max()]
        n_stats = {"FS_Method": method, "Evaluator": model, "Number_of_Outer_Folds": m,
                   "N_Star_Per_Fold": " | ".join(map(str, counts)),
                   "N_Star_Mean": float(count_array.mean()), "N_Star_SD": float(count_array.std(ddof=1)),
                   "N_Star_Median": float(np.median(count_array)),
                   "N_Star_Min": int(count_array.min()), "N_Star_Max": int(count_array.max()),
                   "N_Star_Range": int(np.ptp(count_array)),
                   "N_Star_IQR": float(np.quantile(count_array, .75) - np.quantile(count_array, .25)),
                   "N_Star_Number_of_Distinct_Values": len(unique_counts),
                   "N_Star_Modes": " | ".join(map(str, modes)),
                   "N_Star_Exact_Agreement": len(unique_counts) == 1}
        n_summaries.append(n_stats)
        n_wide.append({"FS_Method": method, "Evaluator": model,
                       **{f"N_Star_Fold_{fold}": count for fold, count in zip(folds, counts)}})
        n_distribution.extend({"FS_Method": method, "Evaluator": model, "N_Star": int(n),
                               "Fold_Count": int(times), "Fold_Frequency": times / m}
                              for n, times in zip(unique_counts, repetitions))
        values = np.asarray([pair["Jaccard"] for pair in combination_pairs])
        common = set.intersection(*selected_sets)
        union = set.union(*selected_sets)
        row = {**n_stats,
               **{key: value for key, value in estimate.items()
                  if key not in ["Selection_Frequencies", "Selection_Variances"]},
               "N_Unique_Selected_Sets": len({frozenset(part) for part in selected_sets}),
               "Feature_Set_Exact_Agreement": all(part == selected_sets[0] for part in selected_sets),
               "N_Always_Selected": len(common), "N_Ever_Selected": len(union),
               "Always_Selected_Features": " | ".join(f for f in candidates if f in common),
               "Number_of_Pairwise_Comparisons": len(values),
               "Jaccard_Pairwise_Mean": float(np.mean(values)),
               "Jaccard_Pairwise_SD": float(np.std(values, ddof=1)),
               "Jaccard_Pairwise_Min": float(np.min(values)),
               "Jaccard_Pairwise_Max": float(np.max(values)),
               "Evaluation_Scope": "actual selections in overlapping outer training folds; descriptive only",
               "Uses_Final_Development_NStar": False, "Uses_Holdout_Data": False,
               "Automatic_Winner_Selected": False}
        rows.append(row)
    return {"OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv": pd.DataFrame(rows),
            "OUTER_NSTAR_SUMMARY.csv": pd.DataFrame(n_summaries),
            "OUTER_NSTAR_FOLD_VALUES_WIDE.csv": pd.DataFrame(n_wide),
            "OUTER_NSTAR_DISTRIBUTION.csv": pd.DataFrame(n_distribution),
            "OUTER_SELECTION_PAIRWISE_JACCARD.csv": pd.DataFrame(pairwise),
            "OUTER_SELECTION_FEATURE_FREQUENCY.csv": pd.DataFrame(frequencies),
            "OUTER_SELECTION_BINARY_MATRIX.csv": pd.DataFrame(binary),
            "OUTER_SELECTION_BINARY_LONG.csv": pd.DataFrame(binary_long),
            "OUTER_SELECTED_FEATURES_LONG.csv": pd.DataFrame(selected_long)}


def export_outer_selection_robustness(selections, candidate_features, outer_summary=None):
    tables = build_outer_selection_robustness(selections, candidate_features)
    audit, overlaps, audit_status = _outer_fold_split_audit(selections)
    if not audit.empty:
        tables["OUTER_FOLD_SPLIT_AUDIT.csv"] = audit
        tables["OUTER_FOLD_TRAINING_OVERLAP.csv"] = overlaps
    summary = tables["OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv"]
    if outer_summary is not None:
        keys = ["FS_Method", "Evaluator"]
        if outer_summary.duplicated(keys).any():
            raise ValueError("Outer performance summary has duplicate combinations.")
        common = [column for column in outer_summary if column in summary and column not in keys]
        performance = outer_summary.rename(columns={column: "Performance_" + column for column in common})
        combined = summary.merge(performance, on=keys, how="left", validate="one_to_one", indicator=True)
        if not (combined["_merge"] == "both").all():
            raise ValueError("An outer stability combination has no matched performance result.")
        tables["OUTER_ROBUSTNESS_WITH_PERFORMANCE.csv"] = combined.drop(columns="_merge")
    meanings = {
        "OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv": "主表：每组合一个Nogueira值、五折N*变化和辅助Jaccard；仅描述性比较",
        "OUTER_NSTAR_SUMMARY.csv": "五折实际N*的均值、SD、中位数、范围、IQR和众数；不用于确定最终N*",
        "OUTER_NSTAR_FOLD_VALUES_WIDE.csv": "每组合一行，五列分别保存五个外层折的N*",
        "OUTER_NSTAR_DISTRIBUTION.csv": "实际出现的N*取值及其折数、频率",
        "OUTER_SELECTION_PAIRWISE_JACCARD.csv": "每组合10组比较；保留交并集、两侧独有特征及数量；10组并非独立",
        "OUTER_SELECTION_FEATURE_FREQUENCY.csv": "每个原始候选变量的五折入选频率和Nogueira方差计算项；分母为5",
        "OUTER_SELECTION_BINARY_MATRIX.csv": "Nogueira计算输入：每个组合5行，候选特征固定为列，入选1/未入选0",
        "OUTER_SELECTION_BINARY_LONG.csv": "所有组合×折×原始候选变量的完整0/1记录，包括未入选变量",
        "OUTER_SELECTED_FEATURES_LONG.csv": "逐组合逐折入选特征及其排序位置",
        "OUTER_FOLD_SPLIT_AUDIT.csv": "共享外层划分及训练/验证/留出样本ID隔离检查",
        "OUTER_FOLD_TRAINING_OVERLAP.csv": "外层训练样本的两两重叠，说明稳定性比较的相关性",
        "OUTER_ROBUSTNESS_WITH_PERFORMANCE.csv": "将外层选择稳定性与同一组合的外层五项预测指标合并；不含测试指标",
    }
    dictionary = []
    for name, frame in tables.items():
        _save(frame, name)
        dictionary.append({"File": name, "Rows": len(frame), "Columns": len(frame.columns),
                           "Description_CN": meanings.get(name, ""),
                           "Grouping_Keys": "FS_Method + Evaluator" if "FS_Method" in frame else "Outer_Fold",
                           "Uses_Holdout": False})
    table_dictionary = pd.DataFrame(dictionary)
    _save(table_dictionary, "OUTER_ROBUSTNESS_TABLE_DICTIONARY.csv")
    scope = {"reference": "Nogueira, Sechidis & Brown (2018), JMLR 18(174), Definition 4",
             "reference_url": "https://jmlr.org/papers/v18/17-514.html",
             "formula": "1 - mean_j[M/(M-1)*pi_j*(1-pi_j)] / [(k_bar/p)*(1-k_bar/p)]",
             "outer_folds": FS_CV_SPLITS, "candidate_features": list(candidate_features),
             "candidate_universe_source": "complete original predictor list supplied to outer CV; never union of selected features",
             "fold_specific_N_star_allowed": True,
             "redundancy_removed_features": "remain in original universe as unselected (0)",
             "primary_measure": "Nogueira_Stability", "auxiliary_measure": "pairwise Jaccard",
             "negative_values": "retained; no clipping to zero",
             "all_or_no_candidates_in_every_fold": "undefined; NaN with explicit status, not forced to 1",
             "inference": "descriptive; overlapping fivefold training sets; no independence-based CI or p-values",
             "sample_ID_audit": audit_status,
             "no_additional_predictor_training": True, "no_test_labels_or_predictions_used": True,
             "does_not_choose_final_N_star_or_overall_winner": True,
             "fixed_N_supplement": "existing FS_STABILITY_* tables remain a separate conditional analysis",
             "preprocessing_scope": "base script preprocessing and split preserved; this addition does not change pre-split column filtering"}
    _write_json(OUTPUT_DIR / "OUTER_SELECTION_ROBUSTNESS_SCOPE.json", scope)
    _RUN["outer_selection_robustness_summary"] = summary
    try:
        __import__("openpyxl")  # Optional convenience export; all CSVs are already saved.
    except ImportError:
        print("[Outer robustness] All CSV tables saved; install openpyxl for a combined Excel workbook.")
    else:
        sheets = {
            "OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv": "Stability_summary",
            "OUTER_NSTAR_SUMMARY.csv": "Nstar_summary",
            "OUTER_NSTAR_FOLD_VALUES_WIDE.csv": "Nstar_by_fold",
            "OUTER_NSTAR_DISTRIBUTION.csv": "Nstar_distribution",
            "OUTER_SELECTION_PAIRWISE_JACCARD.csv": "Pairwise_Jaccard",
            "OUTER_SELECTION_FEATURE_FREQUENCY.csv": "Feature_frequency",
            "OUTER_SELECTION_BINARY_MATRIX.csv": "Selection_matrix",
            "OUTER_SELECTION_BINARY_LONG.csv": "Selection_long",
            "OUTER_SELECTED_FEATURES_LONG.csv": "Selected_features",
            "OUTER_FOLD_SPLIT_AUDIT.csv": "Split_audit",
            "OUTER_FOLD_TRAINING_OVERLAP.csv": "Training_overlap",
            "OUTER_ROBUSTNESS_WITH_PERFORMANCE.csv": "Performance_stability",
        }
        with pd.ExcelWriter(OUTPUT_DIR / "OUTER_ROBUSTNESS_TABLES.xlsx", engine="openpyxl") as writer:
            for name, frame in tables.items():
                sheet = sheets[name]
                frame.to_excel(writer, sheet_name=sheet, index=False)
                worksheet = writer.sheets[sheet]
                worksheet.freeze_panes = "A2"
                worksheet.auto_filter.ref = worksheet.dimensions
            table_dictionary.to_excel(writer, sheet_name="Table_dictionary", index=False)
            pd.DataFrame([{"Key": key, "Value": json.dumps(value, ensure_ascii=False)}
                          for key, value in scope.items()]).to_excel(writer, sheet_name="Scope", index=False)
        print(f"[Saved] {OUTPUT_DIR / 'OUTER_ROBUSTNESS_TABLES.xlsx'}")
    return summary


def summarize_existing_outer_results(source_directory):
    """No data file/weights needed: reconstruct stability from complete old tables."""
    source = Path(source_directory)
    with (source / "run_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    candidates = manifest.get("features")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Source run_manifest.json lacks the complete original feature universe.")
    _RUN["train_ids"] = manifest.get("train_ids", [])
    _RUN["test_ids"] = manifest.get("test_ids", [])
    selections = pd.read_csv(source / "OUTER_SELECTED_FEATURES.csv", float_precision="round_trip")
    performance = pd.read_csv(source / "OUTER_CV_MODEL_SUMMARY.csv", float_precision="round_trip")
    result = export_outer_selection_robustness(selections, candidates, performance)
    _write_json(OUTPUT_DIR / "OUTER_ROBUSTNESS_SOURCE.json", {
        "source_directory": str(source.resolve()),
        "source_selection_sha256": _file_hash(source / "OUTER_SELECTED_FEATURES.csv"),
        "source_performance_sha256": _file_hash(source / "OUTER_CV_MODEL_SUMMARY.csv"),
        "source_manifest_sha256": _file_hash(source / "run_manifest.json"),
        "retraining_performed": False, "complete_combinations": len(result)})
    return result


def _outer_summary(detailed):
    rows = []
    for (method, model), group in detailed.groupby(["FS_Method", "Evaluator"]):
        if len(group) != FS_CV_SPLITS:
            raise RuntimeError("Outer summary is incomplete.")
        row = {"FS_Method": method, "Evaluator": model,
               "Evaluation_Scope": "outer CV of fold-specific selection pipeline",
               "N_Star_Per_Fold": " | ".join(map(str, group.sort_values("Outer_Fold")["N_Star"])),
               "Number_of_Folds": len(group)}
        for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
            row[metric + "_Mean"] = group[metric].mean()
            row[metric + "_SD"] = group[metric].std(ddof=1)
            row[metric + "_MeanSD"] = f"{row[metric + '_Mean']:.4f} ± {row[metric + '_SD']:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def _all23_outer_tables(selected, all23, all23_oof, n_observations):
    """输出同模型、同外层折的N*流程与全特征基线差值；SD不冒充CI。"""
    metric_names = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    if set(all23["Evaluator"]) != set(EVALUATORS):
        raise RuntimeError("The all-feature comparison is missing an evaluator.")
    if all23.duplicated(["Evaluator", "Outer_Fold"]).any():
        raise RuntimeError("Duplicate all-feature model/fold results.")
    summary = []
    for model, group in all23.groupby("Evaluator"):
        if len(group) != FS_CV_SPLITS:
            raise RuntimeError("The all-feature outer CV summary is incomplete.")
        predicted = all23_oof.loc[all23_oof["Evaluator"] == model]
        if (len(predicted) != n_observations
                or predicted["Original_Index"].nunique() != n_observations):
            raise RuntimeError("All-feature OOF rows must predict each observation once.")
        row = {"Evaluator": model, "N_Features": int(group["N_Features"].iloc[0]),
               "Number_of_Folds": len(group),
               "Evaluation_Scope": "outer CV of the all-feature baseline"}
        for metric in metric_names:
            row[metric + "_Mean"] = group[metric].mean()
            row[metric + "_SD"] = group[metric].std(ddof=1)
            row[metric + "_MeanSD"] = (
                f"{row[metric + '_Mean']:.4f} ± {row[metric + '_SD']:.4f}")
        summary.append(row)
    _save(all23, "ALL23_OUTER_CV_ALL_FOLDS.csv")
    _save(pd.DataFrame(summary), "ALL23_OUTER_CV_MODEL_SUMMARY.csv")
    _save(all23_oof, "ALL23_OOF_PREDICTIONS.csv")
    keep = ["FS_Method", "Evaluator", "Outer_Fold", "N_Star"] + metric_names
    paired = selected[keep].merge(
        all23[["Evaluator", "Outer_Fold", "N_Features"] + metric_names],
        on=["Evaluator", "Outer_Fold"], how="left", validate="many_to_one",
        suffixes=("_Selected", "_All23"), indicator=True)
    if not (paired["_merge"] == "both").all():
        raise RuntimeError("Unmatched selected/all-feature outer fold.")
    paired = paired.drop(columns="_merge")
    for metric in metric_names:
        paired[metric + "_Difference"] = (
            paired[metric + "_Selected"] - paired[metric + "_All23"])
    _save(paired, "SELECTED_VS_ALL23_OUTER_FOLD_DIFFERENCES.csv")
    comparison = []
    for (method, model), group in paired.groupby(["FS_Method", "Evaluator"]):
        for metric in metric_names:
            comparison.append({
                "FS_Method": method, "Evaluator": model, "Metric": metric,
                "N_Star_Per_Fold": " | ".join(map(
                    str, group.sort_values("Outer_Fold")["N_Star"])),
                "All23_N_Features": int(group["N_Features"].iloc[0]),
                "Selected_Mean": group[metric + "_Selected"].mean(),
                "Selected_SD": group[metric + "_Selected"].std(ddof=1),
                "All23_Mean": group[metric + "_All23"].mean(),
                "All23_SD": group[metric + "_All23"].std(ddof=1),
                "Difference_Selected_minus_All23_Mean": group[metric + "_Difference"].mean(),
                "Difference_Selected_minus_All23_SD": group[metric + "_Difference"].std(ddof=1),
                "Number_of_Folds": len(group),
                "Evaluation_Scope": "paired outer folds; SD is descriptive, not a confidence interval",
            })
    _save(pd.DataFrame(comparison), "SELECTED_VS_ALL23_OUTER_CV_COMPARISON.csv")
    # 保留原TabPFN文件名，便于继续使用已有绘图程序。
    _save(all23.loc[all23["Evaluator"] == "TabPFN"], "ALL23_TABPFN_OUTER_CV.csv")
    _save(all23_oof.loc[all23_oof["Evaluator"] == "TabPFN"],
          "ALL23_TABPFN_OOF_PREDICTIONS.csv")


def evaluate_feature_selection_stability(X_train, y_train, reference_rankings,
                                         nstar_df, association_matrix):
    """Shared resampled rankings; fixed N* subset metrics for every combination.

    Spearman describes the method's full ranking, so it repeats across models.
    Jaccard/frequency depend on the combination-specific N*. N is not reselected
    here; this is conditional ranking/subset stability, not repeated nested CV.
    """
    cv = RepeatedStratifiedKFold(n_splits=STABILITY_SPLITS,
                                 n_repeats=STABILITY_REPEATS, random_state=RANDOM_STATE)
    rows = []
    count = {(item.FS_Method, item.Evaluator): {f: 0 for f in X_train.columns}
             for item in nstar_df.itertuples(index=False)}
    total = STABILITY_SPLITS * STABILITY_REPEATS
    for run, (subset, _) in enumerate(cv.split(X_train, y_train), start=1):
        context = _rank_context(X_train.iloc[subset], y_train.iloc[subset],
                                seed=RANDOM_STATE + run * 10,
                                rounds=BORUTA_STABILITY_ROUNDS,
                                scope=f"stability_{run}", apply_redundancy=False)
        correlations = {method: ranking_spearman(reference, context["rankings"][method])
                        for method, reference in reference_rankings.items()}
        for item in nstar_df.itertuples(index=False):
            method, model, n = item.FS_Method, item.Evaluator, int(item.N_Star)
            ranking = context["rankings"][method]
            top = ranking["Feature"].iloc[:n].tolist()
            for feature in top:
                count[(method, model)][feature] += 1
            rows.append({"Run": run, "FS_Method": method, "Evaluator": model, "N_Star": n,
                         "Spearman_Rho": correlations[method],
                         "Jaccard": jaccard_index(reference_rankings[method]["Feature"].iloc[:n], top),
                         "Selected_Features": " | ".join(top),
                         "Scope": "fixed combination N*, conditional on reference feature universe"})
        _save(pd.DataFrame(rows), "FS_STABILITY_DETAILED.csv")
    detailed = pd.DataFrame(rows)
    summary, frequency = [], []
    for (method, model), group in detailed.groupby(["FS_Method", "Evaluator"]):
        n = int(group["N_Star"].iloc[0])
        row = {"FS_Method": method, "Evaluator": model, "N_Star": n, "Stability_Runs": len(group)}
        for output, column in [("Spearman", "Spearman_Rho"), ("Jaccard", "Jaccard")]:
            row[output + "_Mean"] = group[column].mean()
            row[output + "_SD"] = group[column].std(ddof=1)
            row[output + "_MeanSD"] = f"{row[output + '_Mean']:.4f} ± {row[output + '_SD']:.4f}"
        summary.append(row)
        for feature, value in count[(method, model)].items():
            frequency.append({"FS_Method": method, "Evaluator": model, "N_Star": n,
                              "Feature": feature, "Selection_Count": value,
                              "Total_Runs": total, "Selection_Frequency": value / total})
    return detailed, pd.DataFrame(summary), pd.DataFrame(frequency)


def _metric_vector(y, pred, prob):
    # 与原五项指标一致；二元计数直接计算，便于快速bootstrap。
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
    tp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    return np.array([np.mean(y == pred), tp / (tp + fp) if tp + fp else 0.0,
                     tp / (tp + fn) if tp + fn else 0.0,
                     2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                     roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan])


def _bootstrap_indices(y, repeats, seed):
    y = np.asarray(y)
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    if not groups or min(map(len, groups)) == 0:
        raise ValueError("No observations for bootstrap.")
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        yield np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])


def _metric_ci(y, pred, prob, seed):
    samples = np.array([_metric_vector(np.asarray(y)[idx], np.asarray(pred)[idx], np.asarray(prob)[idx])
                        for idx in _bootstrap_indices(y, BOOTSTRAP_RESAMPLES, seed)])
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    rows = []
    point = _metric_vector(y, pred, prob)
    for column, name in enumerate(["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]):
        finite = samples[:, column][np.isfinite(samples[:, column])]
        lower, upper = np.quantile(finite, [alpha, 1 - alpha]) if len(finite) else (np.nan, np.nan)
        rows.append({"Metric": name, "Value": point[column], "CI_Lower": lower,
                     "CI_Upper": upper, "Confidence_Level": CONFIDENCE_LEVEL,
                     "Valid_Bootstrap_Resamples": len(finite),
                     "CI_Scope": "class-stratified resampling of fixed fitted predictions"})
    return pd.DataFrame(rows)


def _paired_difference(y, pred_a, prob_a, pred_b, prob_b, seed):
    y, pred_a, prob_a, pred_b, prob_b = map(np.asarray, [y, pred_a, prob_a, pred_b, prob_b])
    samples = []
    for idx in _bootstrap_indices(y, BOOTSTRAP_RESAMPLES, seed):
        samples.append(_metric_vector(y[idx], pred_a[idx], prob_a[idx])
                       - _metric_vector(y[idx], pred_b[idx], prob_b[idx]))
    samples = np.asarray(samples)
    point = _metric_vector(y, pred_a, prob_a) - _metric_vector(y, pred_b, prob_b)
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    rows = []
    for col, name in enumerate(["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]):
        finite = samples[:, col][np.isfinite(samples[:, col])]
        low, high = np.quantile(finite, [alpha, 1 - alpha]) if len(finite) else (np.nan, np.nan)
        rows.append({"Metric": name, "Difference_A_minus_B": point[col],
                     "CI_Lower": low, "CI_Upper": high,
                     "Confidence_Level": CONFIDENCE_LEVEL,
                     "Valid_Bootstrap_Resamples": len(finite)})
    return pd.DataFrame(rows)


def _delong_paired(y, score_a, score_b):
    # DeLong结构分量：同一批正负样本，保留两模型AUC间的协方差。
    y = np.asarray(y)
    positives, negatives = y == 1, y == 0
    m, n = int(positives.sum()), int(negatives.sum())
    if min(m, n) < 2:
        return np.nan
    components = []
    for values in [np.asarray(score_a), np.asarray(score_b)]:
        difference = values[positives, None] - values[negatives][None, :]
        comparison = (difference > 0).astype(float) + 0.5 * (difference == 0)
        components.append((comparison.mean(axis=1), comparison.mean(axis=0)))
    d_pos = components[0][0] - components[1][0]
    d_neg = components[0][1] - components[1][1]
    delta = d_pos.mean()
    variance = d_pos.var(ddof=1) / m + d_neg.var(ddof=1) / n
    if variance <= 0:
        return 1.0 if abs(delta) < 1e-14 else np.nan
    return float(2 * norm.sf(abs(delta) / np.sqrt(variance)))


def _f1_permutation(y, pred_a, pred_b, seed):
    y, pred_a, pred_b = map(np.asarray, [y, pred_a, pred_b])
    def score(pred):
        tp = np.sum((y == 1) & (pred == 1))
        denominator = y.sum() + pred.sum()
        return 2 * tp / denominator if denominator else 0.0
    observed = abs(score(pred_a) - score(pred_b))
    rng, exceed = np.random.default_rng(seed), 0
    for _ in range(PERMUTATION_RESAMPLES):
        swap = rng.random(len(y)) < 0.5
        a, b = np.where(swap, pred_b, pred_a), np.where(swap, pred_a, pred_b)
        exceed += abs(score(a) - score(b)) >= observed - 1e-14
    return (exceed + 1) / (PERMUTATION_RESAMPLES + 1)


def _holm(values):
    values = np.asarray(values, dtype=float)
    output = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid])]
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, values[index] * (len(order) - rank)))
        output[index] = previous
    return output


def _holdout_evaluation(X_train, y_train, X_test, y_test,
                        reference, nstar, selection_summary, outer_summary):
    metrics, comparisons, predictions, intervals, bundles = [], [], [], [], {}
    for _, item in nstar.iterrows():
        method, model, n = item["FS_Method"], item["Evaluator"], int(item["N_Star"])
        model_index = EVALUATORS.index(model)
        features = reference["rankings"][method]["Feature"].iloc[:n].tolist()
        if len(features) != n:
            raise RuntimeError("Final feature list does not match the combination N*.")
        evaluation = pd.concat([X_train[features], X_test[features]], axis=0)
        pred, prob, key = _predict_cached(
            model, X_train[features], y_train, evaluation,
            seed=RANDOM_STATE + 1000 + model_index,
            scope=f"final/{method}/{model}/N{n}")
        n_train = len(X_train)
        train_pred, test_pred = pred[:n_train], pred[n_train:]
        train_prob, test_prob = prob[:n_train], prob[n_train:]
        train_metric = calculate_binary_metrics(y_train, train_pred, train_prob)
        test_metric = calculate_binary_metrics(y_test, test_pred, test_prob)
        outer = outer_summary[(outer_summary["FS_Method"] == method)
                              & (outer_summary["Evaluator"] == model)].iloc[0]
        selection = selection_summary[(selection_summary["FS_Method"] == method)
                                      & (selection_summary["Evaluator"] == model)
                                      & (selection_summary["N_Features"] == n)].iloc[0]
        base = {"FS_Method": method, "N_Star": n, "Evaluator": model,
                "Selected_Features": " | ".join(features)}
        metrics.append({**base, "Evaluation_Set": "Train_Resubstitution", **train_metric})
        metrics.append({**base, "Evaluation_Set": "Development_Outer_CV_Pipeline_Mean",
                        **{m: outer[m + "_Mean"] for m in train_metric}})
        metrics.append({**base, "Evaluation_Set": "Holdout_Test", **test_metric})
        row = {**base, "CV_Scope": "outer CV; feature count and members may vary by fold"}
        for metric in train_metric:
            row.update({"Train_" + metric: train_metric[metric],
                        "CV_" + metric + "_Mean": outer[metric + "_Mean"],
                        "CV_" + metric + "_SD": outer[metric + "_SD"],
                        "SelectionCV_" + metric + "_Mean": selection[metric + "_Mean"],
                        "Test_" + metric: test_metric[metric],
                        "Train_Test_" + metric + "_Gap": train_metric[metric] - test_metric[metric],
                        "CV_Test_" + metric + "_Gap": outer[metric + "_Mean"] - test_metric[metric]})
        comparisons.append(row)
        table = _prediction_table(X_test, y_test, test_pred, test_prob,
                                  FS_Method=method, Evaluator=model, N_Star=n, Cache_Key=key)
        predictions.append(table)
        bundles[(method, model)] = {"prediction": test_pred, "probability": test_prob,
                                     "features": features, "table": table}
        intervals.append(_metric_ci(y_test, test_pred, test_prob, RANDOM_STATE + 5000)
                         .assign(FS_Method=method, Evaluator=model, N_Star=n))
        _save(pd.concat(predictions, ignore_index=True), "FINAL_HOLDOUT_PREDICTIONS.csv")
        _save(pd.concat(intervals, ignore_index=True), "FINAL_HOLDOUT_METRICS_95CI.csv")
        _save(pd.DataFrame(metrics), "FINAL_NSTAR_TRAIN_CV_TEST_METRICS_LONG.csv")
        _save(pd.DataFrame(comparisons), "FINAL_NSTAR_TRAIN_CV_TEST_COMPARISON.csv")
    return bundles


def _baseline_statistics(y_test, bundles):
    if PRIMARY_FS_METHOD is None or PRIMARY_MODEL is None:
        return
    primary = bundles[(PRIMARY_FS_METHOD, PRIMARY_MODEL)]
    rows, differences = [], []
    for model in EVALUATORS:
        if model == PRIMARY_MODEL:
            continue
        comparison = bundles[(PRIMARY_FS_METHOD, model)]
        delta = _paired_difference(y_test, primary["prediction"], primary["probability"],
                                   comparison["prediction"], comparison["probability"],
                                   seed=RANDOM_STATE + 6000)
        differences.append(delta.assign(Model_A=PRIMARY_MODEL, Model_B=model,
                                        FS_Method=PRIMARY_FS_METHOD))
        rows.append({"FS_Method": PRIMARY_FS_METHOD, "Model_A": PRIMARY_MODEL, "Model_B": model,
                     "N_Star_A": len(primary["features"]),
                     "N_Star_B": len(comparison["features"]),
                     "F1_Permutation_P": _f1_permutation(
                         y_test, primary["prediction"], comparison["prediction"], RANDOM_STATE + 6001),
                     "AUC_DeLong_P": _delong_paired(
                         y_test, primary["probability"], comparison["probability"])})
    result = pd.DataFrame(rows)
    for field in ["F1_Permutation_P", "AUC_DeLong_P"]:
        result[field + "_Holm"] = _holm(result[field])
    result["Multiplicity_Family"] = "four baseline comparisons; corrected separately by metric"
    result["Reference_Role"] = "user-preserved fixed supplementary reference; not an overall winner"
    _save(result, "REFERENCE_COMBINATION_PAIRED_TESTS.csv")
    _save(pd.concat(differences, ignore_index=True), "REFERENCE_COMBINATION_PAIRED_DIFFERENCES_95CI.csv")
    if PRIMARY_FS_METHOD == "Boruta-SHAP" and PRIMARY_MODEL == "TabPFN":
        _save(result, "BASELINE_TABPFN_PAIRED_TESTS.csv")
        _save(pd.concat(differences, ignore_index=True), "BASELINE_TABPFN_PAIRED_DIFFERENCES_95CI.csv")


def _all23_holdout(X_train, y_train, X_test, y_test, bundles):
    # 五个全特征模型各拟合一次；四种选择方法共享同模型的全特征对照。
    all23, predictions, metrics, baseline_intervals, train_test = {}, [], [], [], []
    for index, model in enumerate(EVALUATORS):
        prediction, probability, key = _predict_cached(
            model, X_train, y_train, pd.concat([X_train, X_test]),
            seed=RANDOM_STATE + 1000 + index, scope=f"final/all23_{model}")
        n_train = len(X_train)
        pred, prob = prediction[n_train:], probability[n_train:]
        table = _prediction_table(
            X_test, y_test, pred, prob, Evaluator=model, Feature_Scheme="All23",
            N_Features=X_train.shape[1], Cache_Key=key)
        interval = _metric_ci(y_test, pred, prob, RANDOM_STATE + 7000)
        all23[model] = {"prediction": pred, "probability": prob,
                        "table": table, "intervals": interval}
        predictions.append(table)
        point = calculate_binary_metrics(y_test, pred, prob)
        base = {"Evaluator": model, "N_Features": X_train.shape[1]}
        metrics.append({**base, **point})
        train_test.extend([
            {**base, "Evaluation_Set": "Train_Resubstitution",
             **calculate_binary_metrics(y_train, prediction[:n_train], probability[:n_train])},
            {**base, "Evaluation_Set": "Holdout_Test", **point},
        ])
        baseline_intervals.append(interval.assign(**base, Feature_Scheme="All23"))
        _save(pd.concat(predictions, ignore_index=True), "ALL23_HOLDOUT_PREDICTIONS.csv")
        _save(pd.DataFrame(metrics), "ALL23_HOLDOUT_METRICS.csv")
        _save(pd.DataFrame(train_test), "ALL23_TRAIN_TEST_METRICS_LONG.csv")
        _save(pd.concat(baseline_intervals, ignore_index=True),
              "ALL23_HOLDOUT_METRICS_95CI.csv")

    all_intervals, differences, comparisons = [], [], []
    for (method, model), chosen in bundles.items():
        baseline = all23[model]
        info = {"FS_Method": method, "Evaluator": model,
                "N_Star": len(chosen["features"]),
                "All23_N_Features": X_train.shape[1]}
        selected_interval = _metric_ci(
            y_test, chosen["prediction"], chosen["probability"], RANDOM_STATE + 7000)
        intervals = pd.concat([
            selected_interval.assign(Feature_Scheme="Selected",
                                     N_Features=len(chosen["features"])),
            baseline["intervals"].assign(Feature_Scheme="All23",
                                         N_Features=X_train.shape[1]),
        ], ignore_index=True).assign(**info)
        delta = _paired_difference(
            y_test, chosen["prediction"], chosen["probability"],
            baseline["prediction"], baseline["probability"], RANDOM_STATE + 7000)
        delta = delta.assign(**info, Comparison="Selected minus All23",
                             CI_Scope="paired class-stratified resampling of fixed fitted predictions")
        selected_values = selected_interval[["Metric", "Value", "CI_Lower", "CI_Upper"]].rename(
            columns={"Value": "Selected_Value", "CI_Lower": "Selected_CI_Lower",
                     "CI_Upper": "Selected_CI_Upper"})
        baseline_values = baseline["intervals"][["Metric", "Value", "CI_Lower", "CI_Upper"]].rename(
            columns={"Value": "All23_Value", "CI_Lower": "All23_CI_Lower",
                     "CI_Upper": "All23_CI_Upper"})
        comparison = selected_values.merge(baseline_values, on="Metric", validate="one_to_one")
        comparison = comparison.merge(delta, on="Metric", validate="one_to_one")
        all_intervals.append(intervals)
        differences.append(delta)
        comparisons.append(comparison)
        _save(pd.concat(all_intervals, ignore_index=True),
              "SELECTED_VS_ALL23_ALL_MODELS_95CI.csv")
        _save(pd.concat(differences, ignore_index=True),
              "SELECTED_VS_ALL23_ALL_MODELS_PAIRED_DIFFERENCES_95CI.csv")
        _save(pd.concat(comparisons, ignore_index=True),
              "SELECTED_VS_ALL23_HOLDOUT_COMPARISON.csv")
        if method == PRIMARY_FS_METHOD and model == "TabPFN":
            # 保留原文件名及原来的Boruta-SHAP–TabPFN比较含义。
            _save(intervals, "SELECTED_VS_ALL23_TABPFN_95CI.csv")
            _save(delta, "SELECTED_VS_ALL23_PAIRED_DIFFERENCES_95CI.csv")
    _save(all23["TabPFN"]["table"], "ALL23_TABPFN_HOLDOUT_PREDICTIONS.csv")
    return all23





def _selection_audit(summary, nstar):
    keys = ["FS_Method", "Evaluator"]
    audit = summary.merge(nstar[keys + ["N_Star", "Best_F1", "Selection_Rule", "Tie_Break"]],
                          on=keys, how="left", validate="many_to_one")
    audit["Is_Exact_F1_Maximum"] = audit["F1_Mean"] == audit["Best_F1"]
    audit["Is_Selected_NStar"] = audit["N_Features"] == audit["N_Star"]
    audit["F1_Drop_From_Maximum"] = audit["Best_F1"] - audit["F1_Mean"]
    audit["Scope"] = "within-combination maximum over evaluated N; no cross-model averaging"
    _save(audit.sort_values(keys + ["N_Features"]), "NSTAR_SELECTION_AUDIT.csv")


def _write_instructions():
    text = f"""四种特征选择方法×五种预测模型：20个组合分别报告，不自动选最佳搭配。
1. 原始留出划分、模型数值参数、阈值0.5、无SMOTE保留。外层五折/内层三折。
2. 每个组合在已评估候选N中，按本模型CV平均F1选N*；未四舍五入F1完全相同时取较小N。无跨模型平均、无容差或1SE。
3. 步长2粗搜索后，补充各模型F1峰值相邻N的并集；同一方法下五个模型评估相同N网格。最大值只指已评估候选，非全部N的穷举最优。需要逐N搜索时将N_SEARCH_STEP=1。
4. OUTER_CV_MODEL_SUMMARY.csv：20个组合的外层五折均值±SD，N*和特征均在每个外层训练部分内重新选择。不是固定最终特征的CV。
5. FINAL_NSTAR_BY_COMBINATION.csv：各组合在完整开发集内部五折选出的最终N*及五项选择CV指标；此表不是独立性能评价。
6. DEVELOPMENT_COMBINATION_REVIEW.csv：各组合最终N*、选择CV、外层CV、最终特征、外层实际选择稳健性和原固定N*条件稳定性，供用户在开发数据上选择搭配；不含测试指标，不预设冠军。
7. NSTAR_SELECTED_FEATURES.csv、FINAL_FEATURE_SELECTION_MANIFEST.json：每个组合的最终原始特征。OUTER_SELECTED_FEATURES.csv保留各折选择及样本ID。
8. FINAL_NSTAR_TRAIN_CV_TEST_COMPARISON.csv：每个组合的训练回代、外层CV、选择CV及独立测试五项指标。FINAL_HOLDOUT_METRICS_95CI.csv给出测试95%CI；逐条预测含国家、年份、数据集及错误类型。
9. 独立测试用于最终评价，不用于选择组合、N或超参数。可先加--development-only生成开发结果，完成选择后同配置续跑测试。
10. 不使用外部独热编码；每个原始变量保持一列。XGBoost使用原生类别、FT与TabNet使用嵌入、TabPFN显式传分类索引。RF和LASSO采用单列整数编码，对无序类别可能受编码顺序影响；LASSO规则未改。
11. 不进行缺失值填补；缺失、Unknown或非法映射会报错，请先核对源数据。类别词表和缩放仅在当前训练部分拟合；验证/测试中新出现的非缺失类别使用保留代码0。类别代码不缩放、不裁剪。
12. Boruta-SHAP仍为XGBoost原生Tree SHAP影子特征排序：主排序8轮、稳定性4轮；现在向XGBoost显式声明原始和影子分类列。
13. FS_STABILITY_*：三次五折得到15次排名，与完整开发集参考比较。Spearman评价完整排序，所以同方法在不同模型下重复；Jaccard/频率按各组合最终固定N*计算。不是15次重新选N，也不是重复嵌套预测验证。
14. 不同N*的Jaccard受子集大小影响；选全部特征时Jaccard=1具有集合上的必然性。不能仅凭此指标判定最好。
15. 测试CI为固定拟合预测的类别分层bootstrap，默认2000次、95%；不含重训不确定性，折间SD不是CI。
16. 全特征对照覆盖20个组合；每模型全特征基线共享一次拟合。SELECTED_VS_ALL23_OUTER_CV_COMPARISON.csv及SELECTED_VS_ALL23_HOLDOUT_COMPARISON.csv给出五项指标和同模型配对差值。
17. 按用户选择保留原补充分析：PRIMARY_FS_METHOD="Boruta-SHAP"、PRIMARY_MODEL="TabPFN"仅作为固定参考，不代表最佳搭配，不进入N*选择或总体优胜判定。保留原BASELINE_TABPFN_*文件；缺失值填补及其敏感性分析已删除。可修改参考搭配，或将两项设为None跳过补充分析。
18. 结果目录保留per_combination_no_onehot_outer_stability。缺失值处理代码已更新，原填补版本的模型缓存不兼容；仍会按原缓存签名校验流程隔离。请保留cache和run_manifest.json。
19. 不输出训练模型权重；保存排名、选择配置、输入类别编码日志及逐条预测。不含时间/国家验证、Optuna、最终TabPFN SHAP。
20. 保留原数据清洗和标签映射，包括此前指出的划分前全缺失/常数列检查；新增外层稳定性模块不改变这部分。无法从CSV推断0/1语义、历史插补或原始报告真实性。
21. 新主稳定性评价直接使用五个外层训练部分实际选出的特征集，每个组合得到一个Nogueira值；每折N*可以不同。它不使用完整开发集最终N*，也不使用独立测试标签或预测。
22. 候选变量全集在五折之间固定。折内冗余过滤剔除的变量仍记0；绝不以“入选特征的并集”替代原始候选全集。每折可用变量另存JSON，供区分未选中和提前剔除。
23. Nogueira按JMLR 2018 Definition 4计算，保留负值。所有折都保留全部候选变量或所有折均不选任何变量时，结果为NaN并给出退化状态，不强行赋为1。
24. Jaccard为辅助结果，保留每组合10组交并集及其原始特征。其均值/SD是相关比较的描述统计，SD不是标准误或CI。Nogueira也只描述这五折，不套用独立重采样CI/p值。
25. OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv为20组合主表；OUTER_ROBUSTNESS_WITH_PERFORMANCE.csv将稳定性与外层五项指标合并。DEVELOPMENT_COMBINATION_REVIEW.csv中的OuterRobustness_*列对应此主评价，原Jaccard_Mean/Spearman_Mean仍对应固定N*补充分析。
26. OUTER_NSTAR_*保存逐折取值、分布及统计量；OUTER_SELECTION_BINARY_MATRIX.csv和BINARY_LONG.csv保留全部入选/未入选记录；OUTER_SELECTION_FEATURE_FREQUENCY.csv保存每个变量的入选次数及Nogueira方差项。
27. OUTER_ROBUSTNESS_TABLE_DICTIONARY.csv解释全部新增表。安装openpyxl时自动额外汇总为OUTER_ROBUSTNESS_TABLES.xlsx；所有CSV始终保存，可用Excel打开。缺少openpyxl不影响实验。
28. 原15次固定N*稳定性分析仍由RUN_STABILITY控制并保留为补充，仍采用原4轮Boruta设置；它与主排序8轮的配置差异需在解读时说明。新的外层稳定性直接复用各折主排序，不存在该轮数混用。
29. 仅汇总完整旧结果时使用--outer-stability-only --outer-results 原去独热结果目录，不读取原CSV、不加载权重、不训练模型。源目录需有OUTER_SELECTED_FEATURES.csv、OUTER_CV_MODEL_SUMMARY.csv和run_manifest.json。缺折、缺组合、变量全集缺失、重复选择记录或ID交叉会报错，不以不完整结果计算。
30. 旧结果没有记录各折可用特征时，仍可计算主稳定性，但Availability_Recorded=False，相关可用次数记NaN，不从入选结果猜测可用范围。
运行：python {Path(__file__).name}
开发结果：python {Path(__file__).name} --development-only
仅检查数据：python {Path(__file__).name} --validate-only
可指定--data、--output、--previous-output；默认数据与本地权重路径使用当前D盘newport目录。
旧结果仅汇总：python {Path(__file__).name} --outer-stability-only --outer-results "原去独热结果目录"
需要Excel合并表时安装：python -m pip install openpyxl
"""
    (OUTPUT_DIR / "RESULTS_GUIDE.txt").write_text(text, encoding="utf-8")



def _development_review(nstar, outer_summary, feature_table, stability_summary=None, outer_robustness=None):
    keys = ["FS_Method", "Evaluator"]
    outer_columns = keys + ["N_Star_Per_Fold"] + [
        metric + ending for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
        for ending in ["_Mean", "_SD", "_MeanSD"]]
    outer = outer_summary[outer_columns].rename(columns={
        col: "OuterCV_" + col for col in outer_columns if col not in keys})
    result = nstar.merge(outer, on=keys, how="left", validate="one_to_one")
    features = feature_table.groupby(keys, sort=False)["Feature"].agg(" | ".join).reset_index()
    result = result.merge(features.rename(columns={"Feature": "Selected_Features"}),
                          on=keys, validate="one_to_one")
    if stability_summary is not None:
        result = result.merge(stability_summary, on=keys + ["N_Star"],
                              how="left", validate="one_to_one")
    if outer_robustness is not None:
        robustness = outer_robustness.rename(columns={
            column: "OuterRobustness_" + column for column in outer_robustness if column not in keys})
        result = result.merge(robustness, on=keys, how="left", validate="one_to_one")
    result["Overall_Winner_Selected"] = False
    _save(result.sort_values(keys), "DEVELOPMENT_COMBINATION_REVIEW.csv")


def main():
    global DATA_PATH, OUTPUT_DIR, PREVIOUS_OUTPUT_DIR, RESUME
    parser = argparse.ArgumentParser(description="Fold-safe feature selection revision; original holdout retained")
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    parser.add_argument("--previous-output", default=str(PREVIOUS_OUTPUT_DIR),
                        help="Previous result directory; reuse cache only after exact compatibility checks")
    parser.add_argument("--validate-only", action="store_true",
                        help="Check data, identities and the unchanged split; no fitting")
    parser.add_argument("--development-only", action="store_true",
                        help="Generate all development/outer CV tables without holdout scoring")
    parser.add_argument("--outer-stability-only", action="store_true",
                        help="Summarize complete saved outer-fold selection tables without fitting or data/weights")
    parser.add_argument("--outer-results", default=str(PREVIOUS_OUTPUT_DIR / "per_combination_no_onehot"),
                        help="Source directory of complete old outer results for --outer-stability-only")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    DATA_PATH, OUTPUT_DIR, RESUME = args.data, Path(args.output), not args.no_resume
    PREVIOUS_OUTPUT_DIR = Path(args.previous_output)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.outer_stability_only:
        _write_instructions()
        result = summarize_existing_outer_results(args.outer_results)
        _event("outer_selection_robustness_summarized", source=args.outer_results, combinations=len(result))
        print("Outer selection robustness tables saved. No models fitted; no holdout scoring.")
        print("Output:", OUTPUT_DIR.resolve())
        return
    X, y, meta, train_idx, test_idx = _data_and_original_split()
    _RUN["meta"] = meta
    _RUN["train_ids"], _RUN["test_ids"] = train_idx.tolist(), test_idx.tolist()
    _write_instructions()
    settings, versions = _settings(), _versions()
    _write_json(OUTPUT_DIR / "experiment_settings.json", settings)
    _write_json(OUTPUT_DIR / "environment_versions.json", versions)
    # --validate-only不导入/加载深度模型或权重。
    if args.validate_only:
        print("Validation completed; no model was fitted.")
        print("Train:", len(train_idx), y.loc[train_idx].value_counts().to_dict())
        print("Test:", len(test_idx), y.loc[test_idx].value_counts().to_dict())
        return
    _require_dependencies()
    data_hash, checkpoint_hash = _file_hash(DATA_PATH), _file_hash(TABPFN_MODEL_PATH)
    _prepare_model_cache(settings, versions, data_hash, checkpoint_hash)
    signature = _RUN["signature"]
    _write_json(OUTPUT_DIR / "run_manifest.json", {
        "signature": signature, "data_sha256": data_hash,
        "checkpoint_sha256": checkpoint_hash,
        "model_fitting_signature": _RUN["fitting_signature"],
        "model_cache_path": str(_RUN["cache"].resolve()),
        "train_ids": train_idx.tolist(), "test_ids": test_idx.tolist(),
        "features": list(X.columns), "settings": settings, "versions": versions})
    _event("run_started", signature=signature)
    train, test, train_y, test_y = X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]
    outer_detailed, outer_summary, oof = _nested_evaluation(train, train_y)
    contexts = _cv_contexts(train, train_y, FS_CV_SPLITS, RANDOM_STATE, "full_development")
    reference = _rank_context(train, train_y, seed=RANDOM_STATE, scope="final_development_refit")
    detailed, evaluator_summary, nstar = _search_cv(
        contexts, "full_development",
        available_counts={method: len(ranking) for method, ranking in reference["rankings"].items()})
    for method, ranking in reference["rankings"].items():
        _save(ranking, f"ranking_{method.replace('-', '_')}.csv")
    _save(combine_rankings(reference["rankings"]), "ALL_FEATURE_RANKINGS.csv")
    _save(pd.DataFrame({"Feature": reference["retained_features"]}), "features_after_redundancy_filter.csv")
    _save(reference["removed"], "redundancy_removed_features.csv")
    _write_csv(OUTPUT_DIR / "mixed_association_matrix.csv",
               reference["association"].reset_index().rename(columns={"index": "Feature"}))
    pair_rows = []
    matrix = reference["association"]
    for i, name in enumerate(matrix.columns):
        for other in matrix.columns[i + 1:]:
            if matrix.loc[name, other] >= ASSOCIATION_THRESHOLD:
                pair_rows.append({"Feature_1": name, "Feature_2": other,
                                  "Association": matrix.loc[name, other]})
    _save(pd.DataFrame(pair_rows, columns=["Feature_1", "Feature_2", "Association"]),
          "high_association_pairs.csv")
    _save(detailed, "Nstar_CV_all_folds.csv")
    _save(evaluator_summary, "Nstar_each_model_summary.csv")
    _save(create_five_model_wide_table(evaluator_summary), "Nstar_five_models_WIDE.csv")
    _save(nstar, "FINAL_NSTAR_BY_COMBINATION.csv")
    _save(build_nstar_feature_table(reference["rankings"], nstar), "NSTAR_SELECTED_FEATURES.csv")
    _selection_audit(evaluator_summary, nstar)
    _write_json(OUTPUT_DIR / "FINAL_FEATURE_SELECTION_MANIFEST.json", {
        "selection_uses": "development data only", "train_ids": train_idx.tolist(),
        "test_ids": test_idx.tolist(), "overall_winner_selected": False, "combinations": {
            row["FS_Method"] + "__" + row["Evaluator"]: {
                "FS_Method": row["FS_Method"], "Evaluator": row["Evaluator"], "N_Star": int(row["N_Star"]),
                "Selection_Rule": row["Selection_Rule"],
                "Tie_Break": row["Tie_Break"],
                "features": reference["rankings"][row["FS_Method"]]["Feature"]
                .iloc[:int(row["N_Star"])].tolist()}
            for _, row in nstar.iterrows()},
        "outer_selections": "OUTER_SELECTED_FEATURES.csv",
        "outer_selection_stability": "OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv",
        "outer_stability_primary_metric": "Nogueira_Stability",
        "outer_stability_scope": "actual fold-specific N* and selected features; descriptive, no test data",
        "outer_stability_tables": "OUTER_ROBUSTNESS_TABLES.xlsx",

        "selection_CV": "Nstar_CV_all_folds.csv",
        "honest_outer_evaluation": "OUTER_CV_ALL_FOLDS.csv"})
    plot_association_heatmap(matrix)
    plot_nstar_curves(evaluator_summary, nstar)
    stable_summary = None
    if RUN_STABILITY:
        stability, stable_summary, frequency = evaluate_feature_selection_stability(
            reference["X_train"], train_y, reference["rankings"], nstar,
            matrix.loc[reference["retained_features"], reference["retained_features"]])
        _save(stability, "FS_STABILITY_DETAILED.csv")
        _save(stable_summary, "FS_STABILITY_SUMMARY.csv")
        _save(frequency, "FS_SELECTION_FREQUENCY.csv")
        _save(build_comprehensive_fs_summary(nstar, stable_summary), "FINAL_FS_COMPREHENSIVE_SUMMARY.csv")
        plot_stability_summary(stable_summary)
        plot_selection_frequency(frequency, nstar)
    _development_review(nstar, outer_summary,
                        build_nstar_feature_table(reference["rankings"], nstar), stable_summary,
                        _RUN.get("outer_selection_robustness_summary"))
    if args.development_only:
        _event("development_completed", signature=signature)
        print("Development results ready; no holdout predictions or metrics computed.")
        print("Review: DEVELOPMENT_COMBINATION_REVIEW.csv")
        return
    # 到这里，方法配置、各N*、最终特征均已确定，之后才读取holdout标签计算结果。
    bundles = _holdout_evaluation(train, train_y, test, test_y,
                                  reference, nstar, evaluator_summary, outer_summary)
    _baseline_statistics(test_y, bundles)
    if RUN_ALL23_COMPARISON:
        _all23_holdout(train, train_y, test, test_y, bundles)
    _event("run_completed", signature=signature)
    print("\nCompleted. All method/model combinations reported separately; no winner selected.")
    print("Outer CV results: OUTER_CV_MODEL_SUMMARY.csv")
    print("Outer selection stability: OUTER_SELECTION_ROBUSTNESS_SUMMARY.csv")
    print("Combined workbook: OUTER_ROBUSTNESS_TABLES.xlsx (if openpyxl is available)")
    print("Final features: FINAL_FEATURE_SELECTION_MANIFEST.json")
    print("Output:", OUTPUT_DIR.resolve())



if __name__ == "__main__":
    main()
