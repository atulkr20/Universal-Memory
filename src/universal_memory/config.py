from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url:str

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encodings="utf-8",
        extra = "ignore",
    )

    settings = Settings()