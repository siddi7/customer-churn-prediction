"""
FastAPI service for churn prediction model deployment.
"""

from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import asyncio
import logging
from pathlib import Path
import joblib
import uvicorn

from churn_prediction.config import config
from churn_prediction.models.model_factory import BaseModel
from churn_prediction.data.data_loader import DataPreprocessor
from churn_prediction.features.feature_engineer import FeatureEngineer
from churn_prediction.mlops.pipeline import ModelRegistry
from churn_prediction.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

# Security
security = HTTPBearer(auto_error=False)

class CustomerData(BaseModel):
    """Input schema for customer data."""
    customer_id: str = Field(..., description="Unique customer identifier")
    gender: str = Field(..., description="Customer gender (Male/Female)")
    senior_citizen: int = Field(..., ge=0, le=1, description="Senior citizen flag (0/1)")
    partner: str = Field(..., description="Has partner (Yes/No)")
    dependents: str = Field(..., description="Has dependents (Yes/No)")
    tenure: int = Field(..., ge=0, le=100, description="Months with company")
    phone_service: str = Field(..., description="Has phone service (Yes/No)")
    internet_service: str = Field(..., description="Internet service type")
    online_security: str = Field(..., description="Has online security (Yes/No/No internet service)")
    online_backup: str = Field(..., description="Has online backup (Yes/No/No internet service)")
    device_protection: str = Field(..., description="Has device protection (Yes/No/No internet service)")
    tech_support: str = Field(..., description="Has tech support (Yes/No/No internet service)")
    streaming_tv: str = Field(..., description="Has streaming TV (Yes/No/No internet service)")
    streaming_movies: str = Field(..., description="Has streaming movies (Yes/No/No internet service)")
    contract: str = Field(..., description="Contract type")
    paperless_billing: str = Field(..., description="Uses paperless billing (Yes/No)")
    payment_method: str = Field(..., description="Payment method")
    monthly_charges: float = Field(..., gt=0, description="Monthly charges")
    total_charges: float = Field(..., ge=0, description="Total charges")
    
    @validator('gender')
    def validate_gender(cls, v):
        if v not in ['Male', 'Female']:
            raise ValueError('Gender must be Male or Female')
        return v
    
    @validator('partner', 'dependents', 'phone_service', 'paperless_billing')
    def validate_yes_no(cls, v):
        if v not in ['Yes', 'No']:
            raise ValueError('Field must be Yes or No')
        return v

class BatchPredictionRequest(BaseModel):
    """Batch prediction request schema."""
    customers: List[CustomerData] = Field(..., description="List of customers for prediction")
    return_probabilities: bool = Field(default=True, description="Return prediction probabilities")

class PredictionResponse(BaseModel):
    """Prediction response schema."""
    customer_id: str
    churn_prediction: str  # "Yes" or "No"
    churn_probability: float
    risk_category: str  # "Low", "Medium", "High"
    timestamp: datetime

class BatchPredictionResponse(BaseModel):
    """Batch prediction response schema."""
    predictions: List[PredictionResponse]
    total_customers: int
    high_risk_count: int
    processing_time: float

class ModelInfo(BaseModel):
    """Model information schema."""
    model_name: str
    model_version: str
    model_type: str
    deployment_timestamp: datetime
    metrics: Dict[str, float]

class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str
    timestamp: datetime
    model_loaded: bool
    version: str

class ChurnPredictionAPI:
    """Main API class for churn prediction service."""
    
    def __init__(self):
        """Initialize the API."""
        self.model = None
        self.preprocessor = None
        self.feature_engineer = None
        self.model_info = None
        self.model_registry = ModelRegistry()
        self.app = self._create_app()
        
    def _create_app(self) -> FastAPI:
        """Create FastAPI application."""
        app = FastAPI(
            title=config.api.title,
            version=config.api.version,
            description="Experimental customer churn prediction API",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # CORS middleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Add routes
        self._add_routes(app)
        
        return app
    
    def _add_routes(self, app: FastAPI) -> None:
        """Add API routes."""
        
        @app.on_event("startup")
        async def startup_event():
            """Load model on startup."""
            try:
                await self.load_model()
                logger.info("API startup completed successfully")
            except Exception as e:
                logger.error(f"Failed to load model on startup: {str(e)}")
        
        @app.get("/health", response_model=HealthResponse)
        async def health_check():
            """Health check endpoint."""
            return HealthResponse(
                status="healthy" if self.model is not None else "unhealthy",
                timestamp=datetime.now(),
                model_loaded=self.model is not None,
                version=config.api.version
            )
        
        @app.get("/model/info", response_model=ModelInfo)
        async def get_model_info():
            """Get current model information."""
            if self.model_info is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded"
                )
            return self.model_info
        
        @app.post("/predict", response_model=PredictionResponse)
        async def predict_single(
            customer_data: CustomerData,
            credentials: HTTPAuthorizationCredentials = Depends(security)
        ):
            """Predict churn for a single customer."""
            self._validate_auth(credentials)
            
            if self.model is None or self.preprocessor is None or self.feature_engineer is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded"
                )
            
            try:
                start_time = datetime.now()
                prediction = await self._predict_single_customer(customer_data)
                processing_time = (datetime.now() - start_time).total_seconds()
                
                logger.info(f"Single prediction completed in {processing_time:.3f}s")
                return prediction
                
            except Exception as e:
                logger.error(f"Prediction error: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Prediction failed"
                )
        
        @app.post("/predict/batch", response_model=BatchPredictionResponse)
        async def predict_batch(
            request: BatchPredictionRequest,
            background_tasks: BackgroundTasks,
            credentials: HTTPAuthorizationCredentials = Depends(security)
        ):
            """Predict churn for multiple customers."""
            self._validate_auth(credentials)
            
            if self.model is None or self.preprocessor is None or self.feature_engineer is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded"
                )
            
            try:
                start_time = datetime.now()
                predictions = await self._predict_batch_customers(request.customers)
                processing_time = (datetime.now() - start_time).total_seconds()
                
                high_risk_count = sum(1 for p in predictions if p.risk_category == "High")
                
                # Log batch processing in background
                background_tasks.add_task(
                    self._log_batch_prediction,
                    len(request.customers),
                    high_risk_count,
                    processing_time
                )
                
                return BatchPredictionResponse(
                    predictions=predictions,
                    total_customers=len(predictions),
                    high_risk_count=high_risk_count,
                    processing_time=processing_time
                )
                
            except Exception as e:
                logger.error(f"Batch prediction error: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Batch prediction failed"
                )
        
        @app.post("/model/reload")
        async def reload_model(
            credentials: HTTPAuthorizationCredentials = Depends(security)
        ):
            """Reload the model (admin only)."""
            self._validate_auth(credentials, admin_required=True)
            
            try:
                await self.load_model()
                return {"message": "Model reloaded successfully", "timestamp": datetime.now()}
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Model reload failed: {str(e)}"
                )
        
        @app.get("/models/list")
        async def list_available_models(
            credentials: HTTPAuthorizationCredentials = Depends(security)
        ):
            """List all available models in registry."""
            self._validate_auth(credentials)
            
            try:
                models_df = self.model_registry.list_models()
                return models_df.to_dict('records')
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to list models: {str(e)}"
                )
    
    def _validate_auth(self, credentials: HTTPAuthorizationCredentials, admin_required: bool = False):
        """Validate authentication credentials."""
        if credentials is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required"
            )
        
        # Local prototype authentication; administrative routes require a separate deployment design. 
        if admin_required:
            raise HTTPException(status_code=403, detail='Administrative reload is disabled in the public prototype')
        token = credentials.credentials
        import secrets
        if not config.security.secret_key or config.security.secret_key == 'your_secret_key_here' or not secrets.compare_digest(token, config.security.secret_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token"
            )
    
    async def load_model(self) -> None:
        """Load the production model."""
        try:
            # Load the latest production model
            models_df = self.model_registry.list_models()
            
            if len(models_df) == 0:
                raise ValueError("No models found in registry")
            
            # Get the latest model (simplified)
            latest_model_name = models_df.iloc[0]["Model Name"]
            
            self.model, self.model_info_dict = self.model_registry.load_model(latest_model_name)
            
            # Load preprocessor
            preprocessor_path = Path(config.model.registry_path) / "preprocessor.pkl"
            if preprocessor_path.exists():
                self.preprocessor = joblib.load(preprocessor_path)
                self.feature_engineer = FeatureEngineer()
                self.feature_engineer.load_feature_engineer(preprocessor_path.parent / 'feature_engineer.pkl')
            else:
                # Create a default preprocessor
                raise FileNotFoundError('Fitted preprocessing artifact missing')
            
            # Create model info
            self.model_info = ModelInfo(
                model_name=self.model_info_dict["model_name"],
                model_version=str(self.model_info_dict["version"]),
                model_type=self.model_info_dict["model_type"],
                deployment_timestamp=datetime.now(),
                metrics=self.model_info_dict["metrics"]
            )
            
            logger.info(f"Model loaded successfully: {latest_model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    async def _predict_single_customer(self, customer_data: CustomerData) -> PredictionResponse:
        """Make prediction for a single customer."""
        # Convert to DataFrame
        customer_df = pd.DataFrame([customer_data.dict()])
        
        # Preprocess
        X_processed, _ = self.preprocessor.preprocess_data(
            customer_df,
            target_column=None,
            fit_transformers=False
        )
        
        X_processed = self.feature_engineer.engineer_features(X_processed, fit_transformers=False)
        # Make prediction
        prediction = self.model.predict(X_processed)[0]
        probability = self.model.predict_proba(X_processed)[0, 1]
        
        # Determine risk category
        risk_category = self._get_risk_category(probability)
        
        return PredictionResponse(
            customer_id=customer_data.customer_id,
            churn_prediction="Yes" if prediction == 1 else "No",
            churn_probability=float(probability),
            risk_category=risk_category,
            timestamp=datetime.now()
        )
    
    async def _predict_batch_customers(self, customers: List[CustomerData]) -> List[PredictionResponse]:
        """Make predictions for multiple customers."""
        # Convert to DataFrame
        customers_df = pd.DataFrame([customer.dict() for customer in customers])
        
        # Preprocess
        X_processed, _ = self.preprocessor.preprocess_data(
            customers_df,
            target_column=None,
            fit_transformers=False
        )
        
        X_processed = self.feature_engineer.engineer_features(X_processed, fit_transformers=False)
        # Make predictions
        predictions = self.model.predict(X_processed)
        probabilities = self.model.predict_proba(X_processed)[:, 1]
        
        # Create responses
        responses = []
        for i, customer in enumerate(customers):
            risk_category = self._get_risk_category(probabilities[i])
            
            response = PredictionResponse(
                customer_id=customer.customer_id,
                churn_prediction="Yes" if predictions[i] == 1 else "No",
                churn_probability=float(probabilities[i]),
                risk_category=risk_category,
                timestamp=datetime.now()
            )
            responses.append(response)
        
        return responses
    
    def _get_risk_category(self, probability: float) -> str:
        """Determine risk category based on churn probability."""
        if probability >= 0.7:
            return "High"
        elif probability >= 0.4:
            return "Medium"
        else:
            return "Low"
    
    async def _log_batch_prediction(self, total_customers: int, high_risk_count: int, processing_time: float):
        """Log batch prediction metrics."""
        logger.info(f"Batch prediction: {total_customers} customers, {high_risk_count} high-risk, {processing_time:.3f}s")
    
    def run(self, host: str = None, port: int = None, workers: int = None):
        """Run the API server."""
        uvicorn.run(
            self.app,
            host=host or config.api.host,
            port=port or config.api.port,
            workers=workers or config.api.workers
        )

# Global API instance
api = ChurnPredictionAPI()

# FastAPI app for deployment
app = api.app

def serve():
    """Serve the API."""
    api.run()

if __name__ == "__main__":
    serve()