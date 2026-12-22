from typing import Literal

import bentoml
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

MODEL_REF = "seattle_energy_gbr:latest"

BuildingTypeLit = Literal[
    "nonresidential",
    "nonresidential cos",
    "campus",
    "sps-district k-12",
    "nonresidential wa",
]

PrimaryPropertyTypeLit = Literal[
    "small- and mid-sized office",
    "other",
    "warehouse",
    "large office",
    "mixed use property",
    "retail store",
    "hotel",
    "worship facility",
    "distribution center",
    "k-12 school",
    "medical office",
    "supermarket / grocery store",
    "self-storage facility",
    "university",
    "residence hall",
    "senior care community",
    "refrigerated warehouse",
    "restaurant",
    "hospital",
    "laboratory",
]


class BuildingInput(BaseModel):
    building_type: BuildingTypeLit = Field(
        ...,
        description="Catégorie générale du bâtiment non résidentiel.",
    )
    primary_property_type: PrimaryPropertyTypeLit = Field(
        ...,
        description="Usage principal déclaré du bâtiment.",
    )
    property_gfa_total: float = Field(
        ...,
        ge=5_000,
        le=10_000_000,
        description="Surface brute totale en pieds carrés (sq ft).",
    )
    year_built: int = Field(
        ...,
        ge=1850,
        le=2026,
        description="Année de construction du bâtiment.",
    )
    number_of_buildings: int = Field(
        default=1,
        ge=1,
        le=200,
        description="Nombre de bâtiments inclus dans la propriété.",
    )
    number_of_floors: int = Field(
        ...,
        ge=1,
        le=150,
        description="Nombre d'étages.",
    )
    has_natural_gas: bool = Field(
        default=False,
        description="True si le bâtiment est raccordé au gaz naturel.",
    )
    has_data_center: bool = Field(
        default=False,
        description="True si le bâtiment héberge un data center.",
    )
    has_laboratory: bool = Field(
        default=False,
        description="True si le bâtiment comprend un laboratoire.",
    )
    has_food_service: bool = Field(
        default=False,
        description="True si le bâtiment comprend un restaurant, service alimentaire ou supermarché.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "building_type": "nonresidential",
                "primary_property_type": "small- and mid-sized office",
                "property_gfa_total": 50000,
                "year_built": 1985,
                "number_of_buildings": 1,
                "number_of_floors": 4,
                "has_natural_gas": True,
                "has_data_center": False,
                "has_laboratory": False,
                "has_food_service": False,
            }
        }
    }


class EnergyPrediction(BaseModel):
    predicted_site_energy_kbtu: float
    predicted_site_energy_kwh: float
    implied_eui_kbtu_per_sf: float
    model_version: str
    note: str


@bentoml.service(name="seattle_energy_service")
class SeattleEnergyService:
    def __init__(self) -> None:
        self.bento_model = bentoml.sklearn.get(MODEL_REF)
        self.model = self.bento_model.load_model()
        self.feature_order: list[str] = self.bento_model.info.metadata["feature_order"]
        self.reference_year: int = int(self.bento_model.info.metadata.get("reference_year", 2016))

    @bentoml.api
    def predict(self, building: BuildingInput) -> EnergyPrediction:
        features = pd.DataFrame(
            [
                {
                    "LogPropertyGFATotal": float(np.log1p(building.property_gfa_total)),
                    "BuildingAge": max(0, self.reference_year - building.year_built),
                    "NumberofBuildings": building.number_of_buildings,
                    "NumberofFloors": building.number_of_floors,
                    "HasNaturalGas": int(building.has_natural_gas),
                    "HasDataCenter": int(building.has_data_center),
                    "HasLaboratory": int(building.has_laboratory),
                    "HasFoodService": int(building.has_food_service),
                    "BuildingType": building.building_type,
                    "PrimaryPropertyType": building.primary_property_type,
                }
            ]
        )[self.feature_order]

        pred_log = float(self.model.predict(features)[0])
        pred_kbtu = float(np.expm1(pred_log))
        pred_kwh = pred_kbtu * 0.293071
        eui = pred_kbtu / building.property_gfa_total

        return EnergyPrediction(
            predicted_site_energy_kbtu=round(pred_kbtu, 1),
            predicted_site_energy_kwh=round(pred_kwh, 1),
            implied_eui_kbtu_per_sf=round(eui, 1),
            model_version=str(self.bento_model.tag),
            note="Estimation basée sur les données Seattle 2016 (erreur relative médiane ~38,5 %).",
        )