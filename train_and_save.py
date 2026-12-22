import bentoml
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "2016_Building_Energy_Benchmarking.csv"
MODEL_NAME = "seattle_energy_gbr"
RANDOM_STATE = 42

NUM_COLS = [
    "LogPropertyGFATotal",
    "BuildingAge",
    "NumberofBuildings",
    "NumberofFloors",
    "HasNaturalGas",
    "HasDataCenter",
    "HasLaboratory",
    "HasFoodService",
]
CAT_COLS = ["BuildingType", "PrimaryPropertyType"]
FEATURE_ORDER = NUM_COLS + CAT_COLS


def charger_et_nettoyer(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    types_non_res = [
        "NonResidential",
        "Nonresidential COS",
        "SPS-District K-12",
        "Campus",
        "Nonresidential WA",
    ]
    df = raw[raw["BuildingType"].isin(types_non_res)].copy()
    df = df[df["Outlier"].isna()].copy()
    df = df[df["ComplianceStatus"] == "Compliant"].copy()
    df = df[~df["PrimaryPropertyType"].str.contains("Multifamily", case=False, na=False)].copy()
    df = df[
        (df["TotalGHGEmissions"] > 0)
        & (df["SiteEnergyUse(kBtu)"] > 0)
        & (df["Electricity(kBtu)"] >= 0)
    ].copy()

    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].astype("string").str.lower().str.strip()

    df["NumberofBuildings"] = df["NumberofBuildings"].replace(0, np.nan)
    df["NumberofFloors"] = df["NumberofFloors"].replace(0, np.nan)
    return df


def construire_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LogPropertyGFATotal": np.log1p(df["PropertyGFATotal"]),
            "BuildingAge": 2016 - df["YearBuilt"],
            "NumberofBuildings": df["NumberofBuildings"],
            "NumberofFloors": df["NumberofFloors"],
            "HasNaturalGas": (df["NaturalGas(kBtu)"] > 0).astype(int),
            "HasDataCenter": df["ListOfAllPropertyUseTypes"]
            .str.contains("data center", na=False)
            .astype(int),
            "HasLaboratory": df["ListOfAllPropertyUseTypes"]
            .str.contains("laboratory", na=False)
            .astype(int),
            "HasFoodService": df["ListOfAllPropertyUseTypes"]
            .str.contains("restaurant|food service|supermarket", na=False)
            .astype(int),
            "BuildingType": df["BuildingType"],
            "PrimaryPropertyType": df["PrimaryPropertyType"],
        }
    )[FEATURE_ORDER]


def main() -> None:
    df = charger_et_nettoyer(DATA_PATH)
    X = construire_features(df)
    y_log = np.log1p(df["SiteEnergyUse(kBtu)"].copy())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUM_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=5,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )

    pipeline = Pipeline(
        [
            ("prep", preprocessor),
            (
                "model",
                GradientBoostingRegressor(
                    random_state=RANDOM_STATE,
                    learning_rate=0.1,
                    max_depth=2,
                    min_samples_leaf=3,
                    n_estimators=300,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    print(f"Test log -> R2={r2:.3f} | MAE={mae:.3f} | RMSE={rmse:.3f}")

    saved = bentoml.sklearn.save_model(
        MODEL_NAME,
        pipeline,
        signatures={"predict": {"batchable": False}},
        metadata={
            "feature_order": FEATURE_ORDER,
            "target": "log1p(SiteEnergyUse(kBtu))",
            "reference_year": 2016,
            "test_r2_log": round(float(r2), 3),
            "test_rmse_log": round(rmse, 3),
        },
    )
    print(f"Modèle sauvegardé dans BentoML : {saved.tag}")


if __name__ == "__main__":
    main()