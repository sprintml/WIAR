from typing import Dict

from src.models.GeneralVARWrapper import GeneralVARWrapper
from src.models.VAR import VARWrapper


gen_models: Dict[str, GeneralVARWrapper] = {
    "var_16": VARWrapper,
    "var_20": VARWrapper,
    "var_24": VARWrapper,
    "var_30": VARWrapper,
}
