from pathlib import Path

from XPolicyLab.policy.Pi_05_Piper_LiftAnything_Native.model import (
    Model as LiftAnythingModel,
)
from XPolicyLab.policy.Pi_05_Piper_LiftAnything_Native.model import (
    _NORM_HASH_FILE_CONTENT,
)


class Model(LiftAnythingModel):
    POLICY_DIR = Path(__file__).resolve().parent
    EXPECTED_CONFIG = "pi05_piper_general_pickup_smoke"
    EXPECTED_PARAMS_SHA256 = (
        "f1fe256d6376fea44759668ccdf4ef78a08df8c8760fa773671ee050347a0ea3"
    )
    EXPECTED_NORM_SHA256 = (
        "42663f5dac9dd084db021ff5c8cddf5bb770772328eee892bbb78d25ed5431ce"
    )
    ASSET_ID = "tianwenqing/pi05_piper_general_pickup"
    NORM_HASH_MODE = _NORM_HASH_FILE_CONTENT
