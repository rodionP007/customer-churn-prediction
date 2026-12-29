from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, model_validator


YesNo = Literal["Yes", "No"]
InternetServiceOption = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]

    Partner: YesNo
    Dependents: YesNo

    tenure: int = Field(ge=0)

    MultipleLines: Literal["Yes", "No", "No phone service"]

    InternetService: Literal["DSL", "Fiber optic", "No"]

    OnlineSecurity: InternetServiceOption
    OnlineBackup: InternetServiceOption
    DeviceProtection: InternetServiceOption
    TechSupport: InternetServiceOption
    StreamingTV: InternetServiceOption
    StreamingMovies: InternetServiceOption

    Contract: Literal["Month-to-month", "One year", "Two year"]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_internet_services(self):
        services = [
            self.OnlineSecurity,
            self.OnlineBackup,
            self.DeviceProtection,
            self.TechSupport,
            self.StreamingTV,
            self.StreamingMovies
        ]

        if self.InternetService == "No":
            if any(service != "No internet service" for service in services):
                raise ValueError(
                    "Internet services require an internet connection"
                )
        else:
            if any(service == "No internet service" for service in services):
                raise ValueError(
                    "Internet service options are inconsistent"
                )

        return self


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    prediction: Literal[0, 1]

class ModelInfoResponse(BaseModel):
    name: str
    version: str
    run_id: str | None
    status: str

class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=1000)

class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]