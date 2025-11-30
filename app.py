# app.py
from datetime import datetime
from pathlib import Path
from typing import Optional, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============================================================
# Configurações gerais
# ============================================================

# Caminho do modelo treinado (ajuste se necessário)
MODEL_PATH = Path("models/no_show_random_forest_all_datasets_thr025.joblib")

# Threshold de decisão do modelo (label 0/1)
BEST_THRESHOLD = 0.25

# Thresholds para faixas de risco
RISK_THR_LOW = 0.20
RISK_THR_HIGH = 0.60

# Listas de features usadas no treinamento
NUMERIC_FEATURES = [
    "age",
    "waiting_days",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handcap",
    "smokes",
    "tuberculosis",
    "patient_needs_companion",
    "under_12_years_old",
    "over_60_years_old",
    "is_weekend",
    "is_monday",
    "is_friday",
    "appointment_month_num",
    "is_new_patient",
    "is_long_term",
    "has_comorbidity",
    "has_disability_flag",
    "is_vulnerable",
]

CATEGORICAL_FEATURES = [
    "gender",
    "disability",
    "specialty",
    "appt_dow_name",
    "waiting_bucket",
    "age_group",
    "appointment_shift",
    "source_dataset",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ============================================================
# Carregamento do modelo na inicialização
# ============================================================

if not MODEL_PATH.exists():
    raise RuntimeError(f"Arquivo de modelo não encontrado em: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)
PIPELINE = artifact["pipeline"]
MODEL_THRESHOLD = float(artifact.get("threshold", BEST_THRESHOLD))

# ============================================================
# Funções auxiliares (mesma lógica do notebook)
# ============================================================

def clip_or_nan_age(age: pd.Series, min_age: int = 0, max_age: int = 120) -> pd.Series:
    """Idades fora do intervalo [min_age, max_age] viram NaN."""
    age = age.astype("float")
    age = age.where((age >= min_age) & (age <= max_age), np.nan)
    return age


def compute_waiting_days(appointment_dt: pd.Series,
                         registration_dt: pd.Series) -> pd.Series:
    """waiting_days = (appointment - registration).days; negativos -> 0."""
    diff = (appointment_dt - registration_dt).dt.days
    diff = diff.clip(lower=0)
    return diff.astype("float")


def make_age_flags(age: pd.Series):
    """Flags de idade: under_12 / over_60."""
    under_12 = (age < 12).astype("float").fillna(0.0)
    over_60 = (age >= 60).astype("float").fillna(0.0)
    return under_12, over_60


def make_age_group(age: pd.Series) -> pd.Series:
    """Faixa etária categórica. NaN -> 'Unknown'."""
    bins = [0, 5, 12, 18, 30, 45, 60, 80, 120]
    labels = ["0-5", "6-12", "13-18", "19-30", "31-45", "46-60", "61-80", "80+"]
    grp = pd.cut(age, bins=bins, labels=labels)
    grp = grp.astype(str).replace("nan", "Unknown")
    return grp


def make_calendar_features(appointment_dt: pd.Series):
    """
    Gera:
    - appt_dow, appt_dow_name
    - is_weekend, is_monday, is_friday
    - appointment_month_num
    """
    dt = pd.to_datetime(appointment_dt, errors="coerce")

    dow = dt.dt.weekday  # 0=mon .. 6=sun
    dow_map = {0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"}
    dow_name = dow.map(dow_map)

    is_weekend = dow.isin([5, 6]).astype("float").fillna(0.0)
    is_monday = (dow == 0).astype("float").fillna(0.0)
    is_friday = (dow == 4).astype("float").fillna(0.0)

    month_num = dt.dt.month.astype("float")

    return dow, dow_name, is_weekend, is_monday, is_friday, month_num


def make_waiting_bucket(waiting_days: pd.Series) -> pd.Series:
    """Bucket de tempo de espera."""
    bins = [-1, 7, 30, 90, 365, 9999]
    labels = ["<=7d", "8-30d", "31-90d", "91-365d", ">1y"]
    bucket = pd.cut(waiting_days, bins=bins, labels=labels)
    bucket = bucket.astype(str).replace("nan", "Unknown")
    return bucket


def compute_comorbidity_flags(df: pd.DataFrame) -> pd.Series:
    """Flag de comorbidades simples: hypertension, diabetes, alcoholism, tuberculosis."""
    for col in ["hypertension", "diabetes", "alcoholism", "tuberculosis"]:
        df[col] = df[col].astype("float")
    has_comorb = (
        df[["hypertension", "diabetes", "alcoholism", "tuberculosis"]]
        .fillna(0)
        .sum(axis=1)
        > 0
    ).astype("float")
    return has_comorb


def compute_appointment_shift(appointment_dt: pd.Series) -> pd.Series:
    """
    Deriva turno a partir da hora:
    - hour < 12  -> 'morning'
    - else       -> 'afternoon'
    """
    dt = pd.to_datetime(appointment_dt, errors="coerce")
    hour = dt.dt.hour
    shift = np.where(hour < 12, "morning", "afternoon").astype("object")
    shift = pd.Series(shift).fillna("Unknown")
    return shift


def risk_level_from_proba(p: float) -> str:
    """Mapeia probabilidade para faixa de risco."""
    if p >= RISK_THR_HIGH:
        return "alto"
    elif p >= RISK_THR_LOW:
        return "moderado"
    else:
        return "baixo"


def build_features_from_raw(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Recebe um DataFrame com colunas brutas (uma linha) e gera
    as FEATURES usadas pelo modelo (NUMERIC + CATEGORICAL).
    Espera colunas:
      - age, gender
      - appointment_datetime, registration_datetime
      - scholarship, hypertension, diabetes, alcoholism, handcap, smokes, tuberculosis
      - patient_needs_companion, disability, specialty
    """
    df = df_raw.copy()

    # --- Idade ---
    df["age"] = clip_or_nan_age(df["age"])

    # --- Datas / tempo de espera ---
    appt_dt = pd.to_datetime(df["appointment_datetime"], errors="coerce")
    reg_dt = pd.to_datetime(df["registration_datetime"], errors="coerce")

    waiting_days = compute_waiting_days(appointment_dt=appt_dt, registration_dt=reg_dt)
    df["waiting_days"] = waiting_days

    # --- Flags de idade / faixas ---
    df["under_12_years_old"], df["over_60_years_old"] = make_age_flags(df["age"])
    df["age_group"] = make_age_group(df["age"])

    # --- Calendário ---
    (
        df["appt_dow"],
        df["appt_dow_name"],
        df["is_weekend"],
        df["is_monday"],
        df["is_friday"],
        df["appointment_month_num"],
    ) = make_calendar_features(appt_dt)

    # --- Buckets de espera ---
    df["waiting_bucket"] = make_waiting_bucket(df["waiting_days"])
    df["is_new_patient"] = (df["waiting_days"] <= 30).astype("float").fillna(0.0)
    df["is_long_term"] = (df["waiting_days"] > 365).astype("float").fillna(0.0)

    # --- Comorbidades ---
    df["has_comorbidity"] = compute_comorbidity_flags(df)

    # --- Disability flag ---
    df["disability"] = df["disability"].fillna("Unknown").astype(str)
    df["has_disability_flag"] = (
        df["disability"].astype(str).str.lower().ne("unknown")
    ).astype("float")

    # --- Vulnerabilidade ---
    df["handcap"] = df["handcap"].astype("float")
    df["is_vulnerable"] = (
        (df["under_12_years_old"] == 1)
        | (df["over_60_years_old"] == 1)
        | (df["handcap"].fillna(0) > 0)
        | (df["has_comorbidity"] == 1)
        | (df["has_disability_flag"] == 1)
    ).astype("float")

    # --- Turno da consulta ---
    df["appointment_shift"] = compute_appointment_shift(appt_dt)

    # --- Campos categóricos básicos ---
    df["gender"] = df["gender"].fillna("Unknown").astype(str)
    df["specialty"] = df["specialty"].fillna("Unknown").astype(str)
    df["patient_needs_companion"] = df["patient_needs_companion"].astype("float")

    # Fonte do dado em produção
    df["source_dataset"] = "production"

    # Garante que todas as colunas esperadas existem
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "Unknown"

    # Retorna apenas colunas usadas pelo modelo
    return df[FEATURE_COLUMNS]


# ============================================================
# Modelos Pydantic (entrada / saída)
# ============================================================

class AppointmentInput(BaseModel):
    """
    Campos brutos que NÃO podem ser inferidos e que a API recebe.
    Tudo opcional, exceto as datas, mas você pode flexibilizar se quiser.
    """
    age: Optional[float] = Field(
        default=None,
        description="Idade em anos (pode ser null)."
    )
    gender: Optional[Literal["M", "F", "I"]] = Field(
        default=None,
        description="Gênero do paciente (M/F/I)."
    )

    appointment_datetime: datetime = Field(
        description="Data/hora da consulta (ISO 8601)."
    )
    registration_datetime: datetime = Field(
        description="Data/hora de agendamento (ISO 8601)."
    )

    scholarship: Optional[int] = Field(default=None, description="Bolsa (0/1).")
    hypertension: Optional[int] = Field(default=None, description="Hipertensão (0/1).")
    diabetes: Optional[int] = Field(default=None, description="Diabetes (0/1).")
    alcoholism: Optional[int] = Field(default=None, description="Alcoolismo (0/1).")
    handcap: Optional[int] = Field(default=None, description="Handcap (0+).")
    smokes: Optional[int] = Field(default=None, description="Fumante (0/1).")
    tuberculosis: Optional[int] = Field(default=None, description="Tuberculose (0/1).")

    patient_needs_companion: Optional[int] = Field(
        default=None,
        description="Se o paciente precisa de acompanhante (0/1)."
    )
    disability: Optional[str] = Field(
        default=None,
        description="Tipo de deficiência (ex: 'motor', 'intellectual', ou 'Unknown')."
    )
    specialty: Optional[str] = Field(
        default=None,
        description="Especialidade (ex: 'physiotherapy', 'psychotherapy', ...)."
    )


class PredictionResponse(BaseModel):
    proba_no_show: float
    predicted_label: int
    decision_threshold: float
    risk_level: Literal["baixo", "moderado", "alto"]
    risk_thresholds: dict


# ============================================================
# Criação da aplicação FastAPI
# ============================================================

app = FastAPI(
    title="Hackapel No-Show API",
    version="1.0.0",
    description="API de inferência para previsão de no-show em consultas."
)

# CORS básico (ajuste origens conforme sua necessidade)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # em produção, restringir
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "message": "Hackapel No-Show API está no ar."}


@app.post("/predict", response_model=PredictionResponse)
def predict_no_show(payload: AppointmentInput):
    try:
        # 1) Montar DataFrame com uma linha a partir do payload
        raw_dict = payload.dict()
        df_raw = pd.DataFrame([raw_dict])

        # 2) Renomear campos de data para o que a função espera
        df_raw["appointment_datetime"] = df_raw["appointment_datetime"]
        df_raw["registration_datetime"] = df_raw["registration_datetime"]

        # 3) Construir features exatamente como no treinamento
        df_features = build_features_from_raw(df_raw)

        # 4) Inferência usando o pipeline carregado
        proba = float(PIPELINE.predict_proba(df_features)[:, 1][0])

        # 5) Label pelo threshold fixo
        thr = float(MODEL_THRESHOLD)
        label = int(proba >= thr)

        # 6) Faixa de risco
        risk = risk_level_from_proba(proba)

        return PredictionResponse(
            proba_no_show=proba,
            predicted_label=label,
            decision_threshold=thr,
            risk_level=risk,
            risk_thresholds={
                "low_risk_upper": RISK_THR_LOW,
                "high_risk_lower": RISK_THR_HIGH,
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na inferência: {e}")


# Para rodar localmente:
# uvicorn app:app --reload
