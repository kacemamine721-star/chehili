"""Runtime settings (secrets from the environment) and YAML configuration loading."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Secrets and paths. No defaults for credentials: a missing key fails when it is used."""

    # Prefixed names (CHEHILI_*) so generic system variables such as DATA_DIR (set by GeoServer) are never used.
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore", env_prefix="CHEHILI_"
    )

    ee_project: str | None = Field(
        default=None, validation_alias=AliasChoices("CHEHILI_EE_PROJECT", "EE_PROJECT")
    )
    firms_map_key: str | None = Field(
        default=None, validation_alias=AliasChoices("CHEHILI_FIRMS_MAP_KEY", "FIRMS_MAP_KEY")
    )
    lsasaf_user: str | None = None  # LSA SAF data server login (CHEHILI_LSASAF_USER / _PASSWORD), MTG fire pixels
    lsasaf_password: str | None = None
    data_dir: Path = ROOT / "data"
    outputs_dir: Path = ROOT / "outputs"
    release_dir: Path = ROOT / "release"
    configs_dir: Path = ROOT / "configs"

    def require(self, name: str) -> str:
        value = getattr(self, name)
        if not value:
            raise RuntimeError(f"{name.upper()} is not set. Add it to {ROOT / '.env'} (see .env.example).")
        return str(value)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_config(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml as a dict."""
    with (get_settings().configs_dir / f"{name}.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
