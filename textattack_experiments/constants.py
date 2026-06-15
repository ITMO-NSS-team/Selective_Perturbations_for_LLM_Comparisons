from textattack.transformations import (
    CompositeTransformation,
    WordSwapRandomCharacterSubstitution,
    WordSwapWordNet,
    WordSwapNeighboringCharacterSwap,
)

from custom_attack_recipes.bae_garg_2019 import BAEGarg2019
from custom_attack_recipes.deepwordbug_gao_2018 import DeepWordBugGao2018

TRANSFORMATIONS = {
    "CompositeTransformation": CompositeTransformation,
    "WordSwapRandomCharacterSubstitution": WordSwapRandomCharacterSubstitution,
    "WordSwapWordNet": WordSwapWordNet,
    "WordSwapNeighboringCharacterSwap": WordSwapNeighboringCharacterSwap,
}

ATTACK_RECIPES = {
    "BAEGarg2019": BAEGarg2019,
    "DeepWordBugGao2018": DeepWordBugGao2018,
}
