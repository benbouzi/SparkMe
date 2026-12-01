"""Shared Google Cloud settings for the Vertex AI engines (Gemini, Claude,
embeddings).

Environment:
    GCP_PROJECT        Google Cloud project id (required).
    GCP_REGION         Vertex AI region, e.g. europe-west9 (Paris) or
                       europe-west1 (Belgium). Required.
    GCP_CREDENTIALS    Optional path to a service-account JSON key. When it
                       is not set, Application Default Credentials are used
                       (the service account of Cloud Run, or
                       `gcloud auth application-default login` locally).
    REQUIRE_EU_DATA_RESIDENCY
                       "true" refuses to start with a region outside the EU,
                       so that participants' data cannot be sent elsewhere
                       by a configuration mistake.
"""

import os
from dataclasses import dataclass
from typing import Any

SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


@dataclass(frozen=True)
class GcpSettings:
    project: str
    region: str
    credentials: Any


def is_eu_region(region: str) -> bool:
    region = region.lower()
    return region == "eu" or region.startswith("europe-")


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def check_region(region: str) -> None:
    if _flag("REQUIRE_EU_DATA_RESIDENCY") and not is_eu_region(region):
        raise ValueError(
            f"REQUIRE_EU_DATA_RESIDENCY is set but the region '{region}' is "
            f"outside the European Union. Use e.g. europe-west9."
        )


def load_gcp_settings(region_env: str = "GCP_REGION") -> GcpSettings:
    project = os.getenv("GCP_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    region = os.getenv(region_env) or os.getenv("GCP_REGION")
    if not project or not region:
        raise ValueError("GCP_PROJECT and GCP_REGION must be provided in .env")
    check_region(region)

    credentials_path = os.getenv("GCP_CREDENTIALS")
    if credentials_path:
        if not os.path.exists(credentials_path):
            raise ValueError(f"GCP_CREDENTIALS path not found: {credentials_path}")
        from google.oauth2 import service_account
        credentials = service_account.Credentials.from_service_account_file(
            credentials_path, scopes=SCOPES)
    else:
        import google.auth
        credentials, _ = google.auth.default(scopes=SCOPES)
    return GcpSettings(project=project, region=region, credentials=credentials)
