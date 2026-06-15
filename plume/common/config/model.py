from pathlib import Path

from pydantic import model_validator, BaseModel


class ModelConfig(BaseModel):
    cache_path: Path
    surrogate_model_id: str
    target_model_id: str
    other_model_ids: list[str]

    @model_validator(mode="before")
    def fill_model_paths(cls, values: dict):
        cache = (
            Path(values["cache_path"])
            if isinstance(values.get("cache_path"), str)
            else values["cache_path"]
        )

        # ensure everything becomes a str after joining
        values["target_model_id"] = str(cache / values["target_model_id"])
        values["surrogate_model_id"] = str(cache / values["surrogate_model_id"])
        values["other_model_ids"] = [str(cache / m) for m in values["other_model_ids"]]
        values["cache_path"] = str(cache)

        return values
