# Design Document: Explainable Customer Churn Prediction System

## Overview

This design document outlines the architecture and implementation strategy for an end-to-end machine learning system that predicts customer churn with explainable AI capabilities. The system follows a modular architecture with clear separation between data processing, model training, prediction serving, and explainability components.

The system is designed as a production-ready ML application suitable for portfolio demonstration, emphasizing best practices in ML engineering including proper data validation, model versioning, API design, and interpretability.

### Key Design Principles

1. **Modularity**: Each component (data, ML, explainability, web) operates independently with well-defined interfaces
2. **Reproducibility**: All data transformations and model training steps are versioned and reproducible
3. **Explainability-First**: SHAP integration is core to the architecture, not an afterthought
4. **Production-Ready**: Includes error handling, logging, monitoring, and deployment considerations
5. **Scalability**: Designed to handle both single predictions and batch processing efficiently

## Architecture Overview

The system follows a layered architecture with four primary layers:

```
┌─────────────────────────────────────────────────────────────┐
│                     Web Interface Layer                      │
│              (Streamlit/Flask + HTML/CSS/JS)                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Application Layer                         │
│         (API Endpoints, Request Handling, Routing)           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   ML & Explainability Layer                  │
│        (Prediction Service, SHAP Engine, Model Manager)      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        Data Layer                            │
│    (Data Ingestion, Preprocessing, Feature Engineering)      │
└─────────────────────────────────────────────────────────────┘
```


## High-Level System Diagram

```
                    ┌──────────────────┐
                    │   User Browser   │
                    └────────┬─────────┘
                             │
                             ▼
              ┌──────────────────────────┐
              │   Web Interface          │
              │   - Input Forms          │
              │   - Visualization        │
              │   - File Upload          │
              └──────────┬───────────────┘
                         │
                         ▼
              ┌──────────────────────────┐
              │   API Layer              │
              │   - /predict             │
              │   - /predict/batch       │
              │   - /explain             │
              └──────────┬───────────────┘
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
┌────────────────┐ ┌──────────┐ ┌──────────────┐
│ Prediction     │ │  SHAP    │ │   Model      │
│ Service        │ │  Engine  │ │   Manager    │
│ - Validate     │ │ - Values │ │ - Load       │
│ - Transform    │ │ - Plots  │ │ - Version    │
│ - Predict      │ │ - Summary│ │ - Metadata   │
└────────┬───────┘ └────┬─────┘ └──────┬───────┘
         │              │               │
         └──────────────┼───────────────┘
                        ▼
              ┌──────────────────┐
              │  XGBoost Model   │
              │  + Preprocessor  │
              └──────────────────┘
                        │
                        ▼
              ┌──────────────────┐
              │  Model Storage   │
              │  (Pickle/Joblib) │
              └──────────────────┘
```

## Data Flow Diagram

```
┌─────────────┐
│  Raw Data   │
│  (CSV)      │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│  Data Ingestion     │
│  - Validate Schema  │
│  - Check Nulls      │
│  - Remove Dupes     │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Preprocessing      │
│  - Impute Missing   │
│  - Handle Outliers  │
│  - Encode Cats      │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Feature Eng        │
│  - Interactions     │
│  - Temporal         │
│  - Normalization    │
└──────┬──────────────┘
       │
       ├──────────────────────┐
       ▼                      ▼
┌──────────────┐      ┌──────────────┐
│ Train/Val/   │      │  Prediction  │
│ Test Split   │      │  Pipeline    │
└──────┬───────┘      └──────┬───────┘
       │                     │
       ▼                     ▼
┌──────────────┐      ┌──────────────┐
│  XGBoost     │      │  Transform   │
│  Training    │      │  New Data    │
└──────┬───────┘      └──────┬───────┘
       │                     │
       ▼                     ▼
┌──────────────┐      ┌──────────────┐
│  Trained     │──────▶  Predict     │
│  Model       │      │  Churn       │
└──────────────┘      └──────┬───────┘
                             │
                             ▼
                      ┌──────────────┐
                      │  SHAP        │
                      │  Explanation │
                      └──────┬───────┘
                             │
                             ▼
                      ┌──────────────┐
                      │  Web UI      │
                      │  Display     │
                      └──────────────┘
```


## Components and Interfaces

### 1. Data Layer

#### Data Ingestion Module

**Responsibilities:**
- Load data from CSV files
- Validate schema and data types
- Check for required columns
- Remove duplicate records
- Generate data quality reports

**Interface:**
```
class DataIngester:
    load_data(file_path: str) -> DataFrame
    validate_schema(df: DataFrame, required_columns: List[str]) -> ValidationResult
    remove_duplicates(df: DataFrame, key_columns: List[str]) -> DataFrame
    generate_quality_report(df: DataFrame) -> DataQualityReport
```

**Key Design Decisions:**
- Use pandas for data manipulation (industry standard, rich ecosystem)
- Implement schema validation using custom validators or pandera library
- Log all data quality issues with severity levels (warning, error, critical)

#### Preprocessing Module

**Responsibilities:**
- Handle missing values (imputation)
- Detect and handle outliers
- Encode categorical variables
- Scale numerical features
- Maintain preprocessing pipeline for consistency

**Interface:**
```
class Preprocessor:
    fit(df: DataFrame) -> Preprocessor
    transform(df: DataFrame) -> DataFrame
    fit_transform(df: DataFrame) -> DataFrame
    save_pipeline(path: str) -> None
    load_pipeline(path: str) -> Preprocessor
```

**Key Design Decisions:**
- Use scikit-learn Pipeline for reproducible transformations
- Separate fit and transform to prevent data leakage
- Save preprocessing pipeline alongside model for inference consistency
- Use ColumnTransformer for different transformations on different column types

#### Feature Engineering Module

**Responsibilities:**
- Create interaction features
- Generate temporal features from dates
- Create domain-specific features
- Perform feature selection
- Track feature importance

**Interface:**
```
class FeatureEngineer:
    create_interactions(df: DataFrame, feature_pairs: List[Tuple]) -> DataFrame
    create_temporal_features(df: DataFrame, date_column: str) -> DataFrame
    select_features(df: DataFrame, target: str, threshold: float) -> List[str]
    get_feature_names() -> List[str]
```

**Key Design Decisions:**
- Create polynomial features for top numerical predictors
- Extract month, day_of_week, days_since from date columns
- Use correlation analysis and mutual information for feature selection
- Maintain feature name mapping for explainability


### 2. ML Layer

#### Model Training Module

**Responsibilities:**
- Split data into train/validation/test sets
- Perform hyperparameter tuning
- Train XGBoost classifier
- Evaluate model performance
- Handle class imbalance
- Save trained models with metadata

**Interface:**
```
class ModelTrainer:
    split_data(df: DataFrame, target: str, test_size: float, val_size: float) -> DataSplits
    tune_hyperparameters(X_train, y_train, param_grid: dict, cv: int) -> dict
    train(X_train, y_train, params: dict) -> XGBClassifier
    evaluate(model, X_test, y_test) -> MetricsDict
    save_model(model, path: str, metadata: dict) -> None
```

**Key Design Decisions:**
- Use stratified split to maintain class distribution
- Apply SMOTE or class weights to handle imbalance
- Use RandomizedSearchCV or Optuna for hyperparameter tuning
- Track experiments using MLflow or custom logging
- Save model in both pickle and JSON formats for portability

**Hyperparameter Search Space:**
- max_depth: [3, 5, 7, 9]
- learning_rate: [0.01, 0.05, 0.1, 0.2]
- n_estimators: [100, 200, 300, 500]
- subsample: [0.6, 0.8, 1.0]
- colsample_bytree: [0.6, 0.8, 1.0]
- min_child_weight: [1, 3, 5]

#### Prediction Service Module

**Responsibilities:**
- Load trained model and preprocessor
- Validate input data
- Transform input using preprocessing pipeline
- Generate predictions
- Handle batch predictions
- Return prediction probabilities

**Interface:**
```
class PredictionService:
    load_model(model_path: str, preprocessor_path: str) -> None
    validate_input(data: dict) -> ValidationResult
    predict_single(customer_data: dict) -> PredictionResult
    predict_batch(customers_df: DataFrame) -> DataFrame
    get_prediction_probability(customer_data: dict) -> float
```

**Key Design Decisions:**
- Cache loaded models in memory for performance
- Implement input validation using pydantic models
- Return both binary prediction and probability score
- Support both dictionary and DataFrame inputs
- Include prediction metadata (timestamp, model version)

#### Model Manager Module

**Responsibilities:**
- Version control for models
- Model registry management
- Model loading and caching
- Model metadata tracking
- Model rollback capabilities

**Interface:**
```
class ModelManager:
    register_model(model_path: str, metadata: dict) -> str
    load_model(version: str) -> Tuple[Model, Preprocessor]
    list_models() -> List[ModelMetadata]
    get_model_metadata(version: str) -> ModelMetadata
    set_active_model(version: str) -> None
```

**Key Design Decisions:**
- Use timestamp-based versioning (YYYYMMDD_HHMMSS)
- Store metadata in JSON alongside model files
- Implement lazy loading with caching for performance
- Track model lineage (training data, features, hyperparameters)


### 3. Explainability Layer

#### SHAP Engine Module

**Responsibilities:**
- Initialize SHAP explainer with trained model
- Compute SHAP values for predictions
- Generate force plots for individual predictions
- Generate summary plots for global explanations
- Generate dependence plots for feature relationships
- Generate waterfall plots for detailed breakdowns

**Interface:**
```
class SHAPEngine:
    initialize(model, X_background: DataFrame) -> None
    compute_shap_values(X: DataFrame) -> np.ndarray
    get_top_features(shap_values: np.ndarray, n: int) -> List[Tuple[str, float]]
    generate_force_plot(shap_values: np.ndarray, X: DataFrame, index: int) -> Plot
    generate_summary_plot(shap_values: np.ndarray, X: DataFrame) -> Plot
    generate_dependence_plot(shap_values: np.ndarray, X: DataFrame, feature: str) -> Plot
    generate_waterfall_plot(shap_values: np.ndarray, X: DataFrame, index: int) -> Plot
```

**Key Design Decisions:**
- Use TreeExplainer for XGBoost (faster than KernelExplainer)
- Use background dataset of 100-500 samples for efficiency
- Cache SHAP explainer object to avoid reinitialization
- Generate plots as base64 encoded images for web display
- Compute SHAP values asynchronously for batch predictions

**SHAP Integration Strategy:**
1. **Individual Predictions**: Generate force plot showing feature contributions
2. **Global Understanding**: Generate summary plot showing overall feature importance
3. **Feature Analysis**: Generate dependence plots for key features
4. **Detailed Breakdown**: Generate waterfall plots for step-by-step explanation

#### Visualization Module

**Responsibilities:**
- Convert SHAP plots to web-compatible formats
- Generate custom visualizations for churn insights
- Create interactive plots using Plotly
- Format explanations for non-technical users

**Interface:**
```
class VisualizationEngine:
    shap_to_base64(plot) -> str
    create_feature_importance_chart(features: List, values: List) -> Plot
    create_probability_gauge(probability: float) -> Plot
    create_customer_profile_chart(customer_data: dict) -> Plot
```

**Key Design Decisions:**
- Use matplotlib for SHAP plots (native integration)
- Use Plotly for interactive custom visualizations
- Convert plots to base64 for embedding in HTML
- Implement responsive design for mobile compatibility


### 4. Web Layer

#### Web Interface (Streamlit Option)

**Responsibilities:**
- Provide user-friendly interface for predictions
- Display input forms for customer data
- Show prediction results with visualizations
- Support file upload for batch predictions
- Display SHAP explanations

**Key Pages:**
1. **Home**: Overview and navigation
2. **Single Prediction**: Form-based input for one customer
3. **Batch Prediction**: File upload for multiple customers
4. **Model Insights**: Global SHAP explanations and model performance
5. **About**: Project documentation and methodology

**Key Design Decisions:**
- Use Streamlit for rapid development and built-in widgets
- Implement session state for multi-page navigation
- Use st.cache for model loading and SHAP computation
- Implement file upload with validation and preview
- Display results in tabs (Prediction, Explanation, Details)

#### Web Interface (Flask Option)

**Responsibilities:**
- Serve HTML templates for UI
- Handle form submissions and file uploads
- Provide REST API endpoints
- Manage sessions and state
- Serve static assets (CSS, JS, images)

**Routes:**
- GET `/`: Home page
- GET `/predict`: Single prediction form
- POST `/predict`: Process single prediction
- GET `/batch`: Batch prediction page
- POST `/batch`: Process batch predictions
- GET `/insights`: Model insights dashboard
- GET `/api/predict`: API endpoint for predictions
- POST `/api/predict/batch`: API endpoint for batch predictions

**Key Design Decisions:**
- Use Flask with Jinja2 templates for flexibility
- Implement RESTful API design principles
- Use Bootstrap for responsive UI
- Implement AJAX for asynchronous predictions
- Use Flask-CORS for API access from external clients


## Data Models

### Input Data Schema

```
CustomerData:
  - customer_id: string (unique identifier)
  - tenure: integer (months with company)
  - monthly_charges: float (monthly bill amount)
  - total_charges: float (total amount charged)
  - contract_type: string (Month-to-month, One year, Two year)
  - payment_method: string (Electronic check, Mailed check, Bank transfer, Credit card)
  - internet_service: string (DSL, Fiber optic, No)
  - phone_service: boolean
  - multiple_lines: boolean
  - online_security: boolean
  - online_backup: boolean
  - device_protection: boolean
  - tech_support: boolean
  - streaming_tv: boolean
  - streaming_movies: boolean
  - paperless_billing: boolean
  - senior_citizen: boolean
  - partner: boolean
  - dependents: boolean
  - gender: string (Male, Female)
  - churn: boolean (target variable, only in training data)
```

### Prediction Result Schema

```
PredictionResult:
  - customer_id: string
  - churn_probability: float (0.0 to 1.0)
  - churn_prediction: boolean (True if probability > 0.5)
  - risk_level: string (Low, Medium, High)
  - top_features: List[FeatureContribution]
  - shap_values: dict (feature -> SHAP value)
  - prediction_timestamp: datetime
  - model_version: string

FeatureContribution:
  - feature_name: string
  - feature_value: any
  - shap_value: float
  - impact: string (Positive, Negative)
```

### Model Metadata Schema

```
ModelMetadata:
  - version: string (timestamp-based)
  - training_date: datetime
  - model_type: string (XGBoost)
  - hyperparameters: dict
  - performance_metrics: dict
    - accuracy: float
    - precision: float
    - recall: float
    - f1_score: float
    - auc_roc: float
  - feature_names: List[string]
  - training_samples: integer
  - class_distribution: dict
  - preprocessing_steps: List[string]
```

### Data Quality Report Schema

```
DataQualityReport:
  - total_records: integer
  - duplicate_records: integer
  - missing_values: dict (column -> count)
  - outliers_detected: dict (column -> count)
  - data_types: dict (column -> type)
  - value_ranges: dict (column -> (min, max))
  - categorical_distributions: dict (column -> value_counts)
  - quality_score: float (0.0 to 1.0)
  - issues: List[QualityIssue]

QualityIssue:
  - severity: string (Warning, Error, Critical)
  - column: string
  - issue_type: string
  - description: string
  - affected_rows: integer
```


## Model Design

### XGBoost Architecture

**Algorithm Choice Rationale:**
- XGBoost chosen for superior performance on tabular data
- Handles mixed data types (numerical and categorical) effectively
- Built-in handling of missing values
- Provides feature importance scores
- Efficient training with parallel processing
- Native support for SHAP TreeExplainer

**Model Configuration:**
```
XGBClassifier:
  objective: binary:logistic
  eval_metric: auc
  scale_pos_weight: computed from class imbalance
  tree_method: hist (for faster training)
  random_state: 42 (for reproducibility)
```

**Training Strategy:**
1. **Data Split**: 70% train, 15% validation, 15% test (stratified)
2. **Class Imbalance Handling**: 
   - Compute scale_pos_weight = (negative samples / positive samples)
   - Alternative: Apply SMOTE on training data only
3. **Hyperparameter Tuning**: 
   - Use RandomizedSearchCV with 5-fold cross-validation
   - Optimize for AUC-ROC score
   - Budget: 50 iterations
4. **Early Stopping**: 
   - Monitor validation AUC
   - Stop if no improvement for 20 rounds
5. **Final Training**: 
   - Retrain on train+validation with best hyperparameters
   - Evaluate on held-out test set

**Feature Importance:**
- Use XGBoost's built-in feature_importances_ (gain-based)
- Complement with SHAP values for more accurate importance
- Track feature importance across model versions

### Model Evaluation Strategy

**Metrics:**
1. **Primary**: AUC-ROC (handles class imbalance well)
2. **Secondary**: Precision, Recall, F1-Score
3. **Business**: Cost-sensitive metrics (false positive vs false negative costs)
4. **Calibration**: Brier score, calibration plots

**Threshold Selection:**
- Default: 0.5 for balanced classification
- Business-driven: Optimize based on retention cost vs churn cost
- Use precision-recall curve to select optimal threshold

**Cross-Validation:**
- 5-fold stratified cross-validation during hyperparameter tuning
- Report mean and standard deviation of metrics
- Check for high variance indicating overfitting


## SHAP Integration Design

### SHAP Explainer Selection

**TreeExplainer for XGBoost:**
- Optimized for tree-based models (fast computation)
- Exact SHAP values (not approximations)
- Handles feature interactions naturally
- Computation time: O(TLD²) where T=trees, L=leaves, D=depth

**Background Dataset:**
- Use 100-500 representative samples from training data
- Select using k-means clustering for diversity
- Store with model for consistent explanations
- Update when model is retrained

### SHAP Value Computation

**For Single Predictions:**
1. Load trained model and SHAP explainer
2. Preprocess input data using saved pipeline
3. Compute SHAP values for the instance
4. Extract base value (expected model output)
5. Generate force plot showing feature contributions
6. Identify top 5 contributing features
7. Return SHAP values with feature names

**For Batch Predictions:**
1. Compute SHAP values for all instances
2. Generate summary plot (beeswarm) for global importance
3. Generate mean absolute SHAP values for ranking
4. Store SHAP values for later analysis
5. Generate dependence plots for top features

### Visualization Strategy

**Individual Explanations (Force Plot):**
- Shows how each feature pushes prediction from base value
- Red bars: features increasing churn probability
- Blue bars: features decreasing churn probability
- Bar length: magnitude of impact
- Display top 10 features for clarity

**Global Explanations (Summary Plot):**
- Beeswarm plot showing feature importance across all predictions
- Y-axis: features ranked by importance
- X-axis: SHAP value (impact on prediction)
- Color: feature value (red=high, blue=low)
- Shows both importance and effect direction

**Feature Dependence Plots:**
- Shows relationship between feature value and SHAP value
- Scatter plot with feature value on X-axis
- SHAP value on Y-axis
- Color by interaction feature (automatic selection)
- Reveals non-linear relationships and interactions

**Waterfall Plots:**
- Step-by-step breakdown of prediction
- Starts from base value (average prediction)
- Shows cumulative effect of each feature
- Ends at final prediction
- Useful for detailed explanations to stakeholders

### Performance Optimization

**Caching Strategy:**
- Cache SHAP explainer object (expensive to initialize)
- Cache background dataset
- Cache computed SHAP values for repeated queries
- Use LRU cache with size limit

**Async Computation:**
- Compute SHAP values asynchronously for batch predictions
- Use multiprocessing for parallel computation
- Show progress bar for long computations
- Allow cancellation of long-running tasks

**Approximation for Speed:**
- For very large datasets, use sampling
- For real-time requirements, compute top-K features only
- Pre-compute SHAP values for common customer profiles


## API Design

### REST API Endpoints

#### POST /api/predict

**Purpose:** Generate churn prediction for a single customer

**Request:**
```json
{
  "customer_id": "CUST_12345",
  "tenure": 24,
  "monthly_charges": 79.99,
  "total_charges": 1919.76,
  "contract_type": "Month-to-month",
  "payment_method": "Electronic check",
  "internet_service": "Fiber optic",
  "phone_service": true,
  "multiple_lines": false,
  "online_security": false,
  "online_backup": true,
  "device_protection": false,
  "tech_support": false,
  "streaming_tv": true,
  "streaming_movies": true,
  "paperless_billing": true,
  "senior_citizen": false,
  "partner": false,
  "dependents": false,
  "gender": "Male"
}
```

**Response (200 OK):**
```json
{
  "customer_id": "CUST_12345",
  "churn_probability": 0.78,
  "churn_prediction": true,
  "risk_level": "High",
  "top_features": [
    {
      "feature_name": "contract_type",
      "feature_value": "Month-to-month",
      "shap_value": 0.23,
      "impact": "Positive"
    },
    {
      "feature_name": "tenure",
      "feature_value": 24,
      "shap_value": -0.15,
      "impact": "Negative"
    }
  ],
  "prediction_timestamp": "2024-01-15T10:30:00Z",
  "model_version": "20240115_093000"
}
```

**Query Parameters:**
- `include_shap`: boolean (default: false) - Include full SHAP values
- `top_n`: integer (default: 5) - Number of top features to return

**Error Responses:**
- 400 Bad Request: Invalid input data
- 422 Unprocessable Entity: Missing required fields
- 500 Internal Server Error: Model prediction failed

#### POST /api/predict/batch

**Purpose:** Generate churn predictions for multiple customers

**Request:**
- Content-Type: multipart/form-data
- Field: file (CSV file with customer data)

**Response (200 OK):**
```json
{
  "predictions": [
    {
      "customer_id": "CUST_12345",
      "churn_probability": 0.78,
      "churn_prediction": true,
      "risk_level": "High"
    },
    {
      "customer_id": "CUST_12346",
      "churn_probability": 0.23,
      "churn_prediction": false,
      "risk_level": "Low"
    }
  ],
  "total_processed": 2,
  "processing_time_ms": 145,
  "model_version": "20240115_093000"
}
```

**Query Parameters:**
- `include_shap`: boolean (default: false) - Include SHAP values for each prediction
- `format`: string (json|csv) - Response format

#### GET /api/explain/{customer_id}

**Purpose:** Get detailed SHAP explanation for a prediction

**Response (200 OK):**
```json
{
  "customer_id": "CUST_12345",
  "shap_values": {
    "contract_type": 0.23,
    "tenure": -0.15,
    "monthly_charges": 0.12,
    "internet_service": 0.18
  },
  "base_value": 0.35,
  "force_plot_base64": "data:image/png;base64,iVBORw0KG...",
  "waterfall_plot_base64": "data:image/png;base64,iVBORw0KG..."
}
```

#### GET /api/model/info

**Purpose:** Get information about the active model

**Response (200 OK):**
```json
{
  "version": "20240115_093000",
  "training_date": "2024-01-15T09:30:00Z",
  "model_type": "XGBoost",
  "performance_metrics": {
    "accuracy": 0.82,
    "precision": 0.79,
    "recall": 0.76,
    "f1_score": 0.77,
    "auc_roc": 0.85
  },
  "feature_count": 23,
  "training_samples": 7043
}
```

#### GET /api/health

**Purpose:** Health check endpoint for monitoring

**Response (200 OK):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "20240115_093000",
  "uptime_seconds": 3600
}
```

### API Design Principles

1. **RESTful**: Follow REST conventions for resource naming and HTTP methods
2. **Versioning**: Include API version in URL (e.g., /api/v1/predict)
3. **Authentication**: Support API key authentication for production
4. **Rate Limiting**: Implement rate limiting to prevent abuse
5. **CORS**: Enable CORS for web client access
6. **Documentation**: Provide OpenAPI/Swagger documentation
7. **Error Handling**: Return consistent error format with details
8. **Logging**: Log all requests with timestamps and response times


## Frontend Design

### User Interface Layout

**Navigation:**
- Top navigation bar with logo and menu items
- Sidebar for quick access to key features
- Breadcrumb navigation for multi-step workflows

**Color Scheme:**
- Primary: Professional blue (#2C3E50)
- Secondary: Accent teal (#16A085)
- Success: Green (#27AE60) for low risk
- Warning: Orange (#F39C12) for medium risk
- Danger: Red (#E74C3C) for high risk
- Background: Light gray (#ECF0F1)

### Page Designs

#### Home Page
- Welcome message and project overview
- Quick stats (total predictions, model accuracy)
- Call-to-action buttons (Make Prediction, Upload Batch)
- Recent predictions table
- Model performance summary

#### Single Prediction Page
- Form with input fields for customer attributes
- Field validation with helpful error messages
- Submit button with loading indicator
- Results section with:
  - Churn probability gauge (0-100%)
  - Risk level badge (Low/Medium/High)
  - Top contributing features table
  - SHAP force plot visualization
  - Recommended actions based on risk level

#### Batch Prediction Page
- File upload area with drag-and-drop
- File format instructions and sample download
- Upload progress bar
- Results table with:
  - Sortable columns
  - Filter by risk level
  - Export to CSV button
  - Pagination for large results
- Summary statistics (total, high risk count, average probability)

#### Model Insights Page
- Model performance metrics cards
- SHAP summary plot (global feature importance)
- Feature dependence plots (interactive selection)
- Model metadata and training information
- Feature importance bar chart
- Confusion matrix visualization

#### About Page
- Project description and methodology
- Technology stack overview
- Dataset information
- Model explanation for non-technical users
- Contact information and GitHub link

### Interactive Elements

**Input Form:**
- Grouped fields by category (Personal, Services, Billing)
- Tooltips explaining each field
- Auto-complete for categorical fields
- Real-time validation feedback
- Clear/Reset button

**Visualizations:**
- Interactive Plotly charts (zoom, pan, hover)
- Responsive design for mobile devices
- Export chart as PNG option
- Toggle between different plot types

**Results Display:**
- Animated transitions for result appearance
- Collapsible sections for detailed information
- Copy-to-clipboard for customer ID and results
- Share prediction link (if implemented)

### Responsive Design

**Desktop (>1024px):**
- Two-column layout for form and results
- Full-width visualizations
- Sidebar navigation

**Tablet (768px-1024px):**
- Single column layout
- Stacked form and results
- Collapsible sidebar

**Mobile (<768px):**
- Vertical stacking of all elements
- Bottom navigation bar
- Simplified visualizations
- Touch-optimized controls


## Deployment Architecture

### Containerization Strategy

**Docker Configuration:**
```
Base Image: python:3.9-slim
Dependencies: requirements.txt
Exposed Port: 8000 (API) or 8501 (Streamlit)
Volume Mounts: 
  - /app/models (for model files)
  - /app/data (for datasets)
  - /app/logs (for application logs)
Environment Variables:
  - MODEL_PATH
  - LOG_LEVEL
  - API_KEY (for authentication)
```

**Multi-Stage Build:**
1. Builder stage: Install dependencies and compile
2. Runtime stage: Copy only necessary files
3. Benefits: Smaller image size, faster deployment

### Cloud Deployment Options

#### Option 1: AWS Deployment

**Architecture:**
```
Internet → Route 53 → ALB → ECS Fargate → Container
                              ↓
                            S3 (models)
                              ↓
                         CloudWatch (logs)
```

**Components:**
- **ECS Fargate**: Serverless container hosting
- **Application Load Balancer**: Traffic distribution and SSL termination
- **S3**: Model storage and versioning
- **CloudWatch**: Logging and monitoring
- **IAM**: Access control and security
- **Route 53**: DNS management

**Scaling:**
- Auto-scaling based on CPU/memory utilization
- Target: 70% CPU utilization
- Min instances: 1, Max instances: 5

#### Option 2: GCP Deployment

**Architecture:**
```
Internet → Cloud Load Balancing → Cloud Run → Container
                                      ↓
                                 Cloud Storage (models)
                                      ↓
                                 Cloud Logging
```

**Components:**
- **Cloud Run**: Fully managed serverless containers
- **Cloud Load Balancing**: Global load distribution
- **Cloud Storage**: Model and data storage
- **Cloud Logging**: Centralized logging
- **IAM**: Security and access control

**Scaling:**
- Automatic scaling from 0 to N instances
- Concurrency: 80 requests per instance
- Cold start optimization with minimum instances

#### Option 3: Azure Deployment

**Architecture:**
```
Internet → Azure Front Door → Container Instances → Container
                                      ↓
                                 Blob Storage (models)
                                      ↓
                                 Application Insights
```

**Components:**
- **Azure Container Instances**: Simple container hosting
- **Azure Front Door**: Global routing and CDN
- **Blob Storage**: Model storage
- **Application Insights**: Monitoring and analytics
- **Azure AD**: Authentication and authorization

### Local Development Setup

**Docker Compose:**
```yaml
services:
  app:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    environment:
      - MODEL_PATH=/app/models/latest
      - LOG_LEVEL=DEBUG
```

**Development Workflow:**
1. Clone repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download sample dataset
4. Train model: `python train.py`
5. Run application: `python app.py` or `streamlit run app.py`
6. Access at http://localhost:8000 or http://localhost:8501


## Folder Structure

```
customer-churn-prediction/
│
├── data/
│   ├── raw/                      # Original datasets
│   ├── processed/                # Cleaned and preprocessed data
│   ├── train/                    # Training data splits
│   ├── test/                     # Test data splits
│   └── sample/                   # Sample data for demo
│
├── models/
│   ├── trained/                  # Saved model files
│   │   ├── model_20240115.pkl
│   │   ├── preprocessor_20240115.pkl
│   │   └── metadata_20240115.json
│   ├── registry.json             # Model registry
│   └── background_data.pkl       # SHAP background dataset
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_preprocessing.ipynb    # Data preprocessing experiments
│   ├── 03_modeling.ipynb         # Model training and tuning
│   └── 04_shap_analysis.ipynb    # SHAP explanation analysis
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ingestion.py          # Data loading and validation
│   │   ├── preprocessing.py      # Data cleaning and preprocessing
│   │   └── feature_engineering.py # Feature creation
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── trainer.py            # Model training logic
│   │   ├── predictor.py          # Prediction service
│   │   └── model_manager.py      # Model versioning and loading
│   │
│   ├── explainability/
│   │   ├── __init__.py
│   │   ├── shap_engine.py        # SHAP computation
│   │   └── visualizations.py     # Plot generation
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py             # API endpoints
│   │   ├── schemas.py            # Pydantic models
│   │   └── middleware.py         # Authentication, logging
│   │
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # Configuration management
│       ├── logger.py             # Logging setup
│       └── validators.py         # Input validation
│
├── web/
│   ├── streamlit_app.py          # Streamlit application (Option 1)
│   ├── flask_app.py              # Flask application (Option 2)
│   ├── templates/                # HTML templates (Flask)
│   │   ├── base.html
│   │   ├── home.html
│   │   ├── predict.html
│   │   └── insights.html
│   └── static/                   # CSS, JS, images (Flask)
│       ├── css/
│       ├── js/
│       └── images/
│
├── tests/
│   ├── __init__.py
│   ├── test_data/
│   │   ├── test_ingestion.py
│   │   ├── test_preprocessing.py
│   │   └── test_feature_engineering.py
│   ├── test_models/
│   │   ├── test_trainer.py
│   │   ├── test_predictor.py
│   │   └── test_model_manager.py
│   ├── test_explainability/
│   │   └── test_shap_engine.py
│   └── test_api/
│       └── test_routes.py
│
├── logs/
│   ├── app.log
│   └── error.log
│
├── config/
│   ├── config.yaml               # Application configuration
│   └── model_config.yaml         # Model hyperparameters
│
├── scripts/
│   ├── train_model.py            # Training script
│   ├── evaluate_model.py         # Evaluation script
│   ├── generate_shap.py          # SHAP generation script
│   └── deploy.sh                 # Deployment script
│
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── .dockerignore
│
├── docs/
│   ├── architecture.md
│   ├── api_documentation.md
│   ├── user_guide.md
│   └── deployment_guide.md
│
├── .gitignore
├── .env.example
├── requirements.txt
├── setup.py
├── README.md
└── LICENSE
```


## Security Considerations

### Data Security

**Sensitive Data Handling:**
- Never log customer PII (names, addresses, phone numbers) in plain text
- Mask sensitive fields in logs (show only last 4 digits of IDs)
- Encrypt data at rest using AES-256
- Encrypt data in transit using TLS 1.3
- Implement data retention policies (delete old predictions after 90 days)

**Data Access Control:**
- Implement role-based access control (RBAC)
- Separate read and write permissions
- Audit all data access with timestamps and user IDs
- Use least privilege principle for service accounts

### API Security

**Authentication:**
- API key authentication for external clients
- JWT tokens for web application sessions
- Rotate API keys regularly (every 90 days)
- Store API keys in environment variables, never in code

**Authorization:**
- Validate user permissions for each request
- Implement rate limiting per API key
- Block suspicious IP addresses after failed attempts

**Input Validation:**
- Validate all inputs against schema
- Sanitize inputs to prevent injection attacks
- Reject requests with unexpected fields
- Implement request size limits (max 10MB)

**Rate Limiting:**
- 100 requests per minute per API key
- 1000 requests per hour per API key
- Return 429 Too Many Requests when exceeded
- Implement exponential backoff for retries

### Model Security

**Model Protection:**
- Store models in secure storage with access controls
- Sign models with checksums to detect tampering
- Version control all models with audit trail
- Implement model rollback capability

**Adversarial Robustness:**
- Validate input ranges to detect adversarial inputs
- Monitor for unusual prediction patterns
- Implement input sanitization and bounds checking
- Log suspicious prediction requests

### Infrastructure Security

**Container Security:**
- Use minimal base images (alpine, slim)
- Scan images for vulnerabilities using Trivy or Snyk
- Run containers as non-root user
- Implement resource limits (CPU, memory)

**Network Security:**
- Use private subnets for backend services
- Implement security groups/firewall rules
- Enable VPC flow logs for monitoring
- Use WAF (Web Application Firewall) for public endpoints

**Secrets Management:**
- Use cloud secret managers (AWS Secrets Manager, GCP Secret Manager)
- Never commit secrets to version control
- Rotate secrets regularly
- Encrypt secrets at rest

### Compliance

**GDPR Compliance:**
- Implement right to deletion (delete customer data on request)
- Provide data export functionality
- Maintain data processing records
- Implement consent management

**Audit Logging:**
- Log all API requests with timestamps
- Log all model predictions with metadata
- Log all data access events
- Retain logs for minimum 1 year


## Scalability Design

### Horizontal Scaling

**Stateless Architecture:**
- Design all services to be stateless
- Store session data in external cache (Redis)
- Enable multiple instances to run concurrently
- Use load balancer for traffic distribution

**Load Balancing Strategy:**
- Round-robin for even distribution
- Least connections for optimal resource usage
- Health checks every 30 seconds
- Automatic removal of unhealthy instances

### Vertical Scaling

**Resource Optimization:**
- Profile application to identify bottlenecks
- Optimize model loading (lazy loading, caching)
- Use efficient data structures (numpy arrays vs lists)
- Implement connection pooling for databases

**Memory Management:**
- Load models once and cache in memory
- Implement LRU cache for SHAP computations
- Clear unused objects with garbage collection
- Monitor memory usage and set alerts

### Caching Strategy

**Model Caching:**
- Cache loaded models in memory (singleton pattern)
- Cache preprocessing pipelines
- Cache SHAP explainer objects
- Invalidate cache on model updates

**Prediction Caching:**
- Cache predictions for identical inputs (1 hour TTL)
- Use Redis for distributed caching
- Implement cache warming for common queries
- Monitor cache hit rate (target: >80%)

**SHAP Caching:**
- Cache SHAP values for repeated customer queries
- Cache background dataset
- Cache summary plots (regenerate daily)
- Use content-based cache keys

### Database Scaling

**If Database is Added:**
- Use read replicas for query scaling
- Implement connection pooling
- Use database indexing on frequently queried fields
- Partition large tables by date

### Asynchronous Processing

**Background Jobs:**
- Use Celery or RQ for async tasks
- Process batch predictions asynchronously
- Generate SHAP plots in background
- Send email notifications asynchronously

**Message Queue:**
- Use Redis or RabbitMQ for task queue
- Implement retry logic for failed tasks
- Monitor queue length and processing time
- Scale workers based on queue depth

### Performance Targets

**Latency:**
- Single prediction: <200ms (p95)
- Batch prediction (100 records): <5s (p95)
- SHAP computation: <500ms (p95)
- Page load time: <2s (p95)

**Throughput:**
- 100 concurrent users
- 1000 predictions per minute
- 10,000 batch predictions per hour

**Availability:**
- 99.9% uptime (8.76 hours downtime per year)
- Zero-downtime deployments
- Automatic failover for critical components


## Error Handling

### Error Categories

**Data Errors:**
- Missing required fields
- Invalid data types
- Out-of-range values
- Malformed CSV files
- Schema mismatches

**Model Errors:**
- Model file not found
- Model loading failures
- Prediction failures
- Feature mismatch errors
- Version incompatibility

**System Errors:**
- Out of memory
- Timeout errors
- Network failures
- File system errors
- External service failures

### Error Response Format

**Standard Error Response:**
```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Missing required field: tenure",
    "details": {
      "field": "tenure",
      "expected_type": "integer",
      "received": null
    },
    "timestamp": "2024-01-15T10:30:00Z",
    "request_id": "req_abc123"
  }
}
```

**HTTP Status Codes:**
- 400: Bad Request (invalid input)
- 401: Unauthorized (missing/invalid API key)
- 403: Forbidden (insufficient permissions)
- 404: Not Found (resource doesn't exist)
- 422: Unprocessable Entity (validation failed)
- 429: Too Many Requests (rate limit exceeded)
- 500: Internal Server Error (unexpected error)
- 503: Service Unavailable (maintenance mode)

### Error Handling Strategy

**Graceful Degradation:**
- Return partial results when possible
- Provide default values for non-critical features
- Show cached results if fresh computation fails
- Display user-friendly error messages

**Retry Logic:**
- Implement exponential backoff for transient errors
- Maximum 3 retry attempts
- Retry only for idempotent operations
- Log all retry attempts

**Circuit Breaker:**
- Implement circuit breaker for external services
- Open circuit after 5 consecutive failures
- Half-open state after 30 seconds
- Close circuit after 2 successful requests

### Logging Strategy

**Log Levels:**
- DEBUG: Detailed diagnostic information
- INFO: General informational messages
- WARNING: Warning messages for potential issues
- ERROR: Error messages for failures
- CRITICAL: Critical errors requiring immediate attention

**Log Format:**
```
[2024-01-15 10:30:00] [INFO] [request_id:req_abc123] [user:user_123] Prediction request received
[2024-01-15 10:30:00] [DEBUG] [request_id:req_abc123] Input validation passed
[2024-01-15 10:30:00] [INFO] [request_id:req_abc123] Prediction completed in 145ms
```

**What to Log:**
- All API requests with timestamps
- All errors with stack traces
- Performance metrics (latency, throughput)
- Model predictions (without PII)
- Authentication attempts
- Configuration changes

**What NOT to Log:**
- Sensitive customer data (PII)
- API keys or passwords
- Full credit card numbers
- Social security numbers


## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Data Layer Properties

**Property 1: CSV Validation Completeness**
*For any* CSV file, the Data_Ingester should correctly identify whether it contains all required columns and valid data types, returning success for valid files and descriptive errors for invalid files.
**Validates: Requirements 1.1, 1.2, 1.3**

**Property 2: Duplicate Removal Accuracy**
*For any* dataset with duplicate customer records, removing duplicates should result in a dataset where each customer_id appears exactly once, and the count of removed duplicates should equal the original count minus the final count.
**Validates: Requirements 1.5**

**Property 3: Missing Value Imputation Correctness**
*For any* dataset with missing values, after imputation, numerical columns should have no missing values and the imputed values should equal the median of non-missing values, while categorical columns should have no missing values and imputed values should equal the mode.
**Validates: Requirements 2.1, 2.2**

**Property 4: Outlier Capping Bounds**
*For any* dataset with outliers beyond 3 standard deviations, after capping, all values should be within the range of the 1st to 99th percentile of the original distribution.
**Validates: Requirements 2.3**

**Property 5: Categorical Encoding Consistency**
*For any* dataset with categorical variables, encoding should produce numerical values, and applying the same encoding to the same categorical value should always produce the same numerical value.
**Validates: Requirements 2.4**

**Property 6: Data Quality Report Completeness**
*For any* preprocessed dataset, the data quality report should contain statistics for all columns including missing value counts, outlier counts, and data types.
**Validates: Requirements 2.5**

**Property 7: Feature Engineering Pipeline Round-Trip**
*For any* dataset, fitting a feature engineering pipeline and then transforming the same data should produce consistent results when the pipeline is saved and reloaded.
**Validates: Requirements 3.5**

**Property 8: Standardization Properties**
*For any* dataset with numerical features, after standardization, each numerical feature should have a mean approximately equal to 0 and standard deviation approximately equal to 1 (within numerical precision).
**Validates: Requirements 3.3**

### Model Layer Properties

**Property 9: Data Split Proportions**
*For any* dataset split into train/validation/test sets, the sizes should be approximately 70%, 15%, and 15% of the total dataset size (within rounding tolerance).
**Validates: Requirements 4.1**

**Property 10: Stratified Sampling Preservation**
*For any* dataset with class imbalance, after stratified splitting, the class distribution in train, validation, and test sets should match the original dataset distribution (within 2% tolerance).
**Validates: Requirements 4.2**

**Property 11: Model Metrics Completeness**
*For any* trained model evaluated on a test set, the evaluation should return all required metrics: accuracy, precision, recall, F1-score, and AUC-ROC.
**Validates: Requirements 4.4**

**Property 12: Model Persistence Round-Trip**
*For any* trained model, saving the model to disk and then loading it should produce a model that generates identical predictions for the same input data.
**Validates: Requirements 4.5**

**Property 13: Prediction Probability Bounds**
*For any* customer data provided to the Prediction_Service, the returned churn probability should be a value between 0 and 1 (inclusive).
**Validates: Requirements 5.1**

**Property 14: Classification Threshold Consistency**
*For any* prediction with probability greater than 0.5, the customer should be classified as high-risk (churn=True), and for any prediction with probability less than or equal to 0.5, the customer should be classified as low-risk (churn=False).
**Validates: Requirements 5.2**

**Property 15: Prediction Error Handling**
*For any* invalid input data (missing required fields, wrong data types, out-of-range values), the Prediction_Service should return an error response with specific validation failure details rather than crashing or returning invalid predictions.
**Validates: Requirements 5.5**

### Explainability Layer Properties

**Property 16: SHAP Value Generation Completeness**
*For any* prediction made by the model, the SHAP_Engine should generate SHAP values for all input features, and these values should sum to the difference between the prediction and the base value (SHAP additivity property).
**Validates: Requirements 6.1, 6.5**

**Property 17: Top Features Ranking**
*For any* prediction with computed SHAP values, the top 5 features should be ranked by absolute SHAP value magnitude, with the first feature having the largest absolute impact.
**Validates: Requirements 6.3**

**Property 18: SHAP Summary Plot Structure**
*For any* set of predictions, the generated SHAP summary plot should include all features and show both positive and negative SHAP values across the prediction set.
**Validates: Requirements 6.4**

### Model Management Properties

**Property 19: Model Version Identifier Format**
*For any* saved model, the version identifier should follow the timestamp format YYYYMMDD_HHMMSS and should be unique for each training run.
**Validates: Requirements 9.1**

**Property 20: Model Artifact Completeness**
*For any* saved model, both the model file and the preprocessing pipeline file should be saved in the same directory with matching version identifiers.
**Validates: Requirements 9.2**

**Property 21: Model Metadata Completeness**
*For any* registered model, the metadata should include all required fields: training_date, performance_metrics (accuracy, precision, recall, F1, AUC-ROC), hyperparameters, and feature_names.
**Validates: Requirements 9.3**

**Property 22: Model Integrity Verification**
*For any* model file, computing its checksum after saving and then verifying the checksum after loading should confirm the file has not been corrupted or tampered with.
**Validates: Requirements 9.4**

**Property 23: Version-Specific Model Loading**
*For any* set of saved model versions, loading a specific version by its identifier should return that exact model, not a different version.
**Validates: Requirements 9.5**

### API Layer Properties

**Property 24: JSON Response Format**
*For any* valid prediction request to the API, the response should be valid JSON containing at minimum the fields: customer_id, churn_probability, churn_prediction, and prediction_timestamp.
**Validates: Requirements 10.3**

**Property 25: API Error Response Format**
*For any* invalid request to the API (malformed JSON, missing fields, invalid types), the response should have HTTP status 400 or 422 and include an error object with code, message, and details fields.
**Validates: Requirements 10.4**

**Property 26: Conditional SHAP Inclusion**
*For any* prediction request with the query parameter include_shap=true, the response should include a shap_values field, and for requests without this parameter or with include_shap=false, the response should not include SHAP values.
**Validates: Requirements 10.5**

**Property 27: Batch CSV Round-Trip Structure**
*For any* valid CSV file uploaded for batch predictions, the downloaded results CSV should contain all original columns plus the prediction columns (churn_probability, churn_prediction), with the same number of rows as the input.
**Validates: Requirements 7.5**

### Monitoring Properties

**Property 28: Prediction Latency Logging**
*For any* prediction request, the system logs should contain an entry with the request timestamp and the latency in milliseconds.
**Validates: Requirements 11.1**

**Property 29: Prediction Distribution Tracking**
*For any* sequence of predictions, the system should maintain statistics on the distribution of predicted probabilities (mean, median, min, max).
**Validates: Requirements 11.2**

**Property 30: Rolling Window Size**
*For any* state of the prediction tracking system, the rolling window should contain at most 1000 predictions, with older predictions being removed as new ones are added.
**Validates: Requirements 11.4**

### Security Properties

**Property 31: PII Masking in Logs**
*For any* log entry, sensitive fields (customer names, addresses, phone numbers, email addresses) should be masked or absent, with only non-sensitive identifiers (customer_id) present.
**Validates: Requirements 12.1**

**Property 32: Data Encryption at Rest**
*For any* personally identifiable information stored to disk, the data should be encrypted, and reading the raw file should not reveal plain text PII.
**Validates: Requirements 12.2**

**Property 33: Input Sanitization**
*For any* user input containing potential injection patterns (SQL injection, XSS, command injection), the sanitized input should have dangerous characters escaped or removed.
**Validates: Requirements 12.3**

**Property 34: Rate Limiting Enforcement**
*For any* API key making requests, after exceeding the rate limit threshold, subsequent requests should receive HTTP 429 (Too Many Requests) responses until the rate limit window resets.
**Validates: Requirements 12.4**

**Property 35: Authentication Requirement**
*For any* API request when authentication is enabled, requests without valid credentials should receive HTTP 401 (Unauthorized) responses, and only requests with valid credentials should be processed.
**Validates: Requirements 12.5**

### Error Handling Properties

**Property 36: Error Log Format Completeness**
*For any* error that occurs in the system, the error log entry should contain all required fields: timestamp, severity level, error message, and stack trace.
**Validates: Requirements 15.1**

**Property 37: Error Categorization Accuracy**
*For any* error that occurs, the error should be categorized as exactly one of: data error, model error, or system error, based on the error's origin.
**Validates: Requirements 15.2**

**Property 38: Error Message Safety**
*For any* critical error returned to users, the error message should not contain internal implementation details such as file paths, database connection strings, or stack traces.
**Validates: Requirements 15.3**

**Property 39: Log File Separation**
*For any* log entry, application logs (INFO, DEBUG) should be written to application log files, and error logs (ERROR, CRITICAL) should be written to error log files, with no overlap.
**Validates: Requirements 15.4**


## Testing Strategy

### Dual Testing Approach

This project employs a comprehensive testing strategy that combines both unit testing and property-based testing. These approaches are complementary and together provide thorough coverage:

- **Unit Tests**: Verify specific examples, edge cases, and error conditions with concrete test cases
- **Property Tests**: Verify universal properties across all inputs through randomized testing

Both testing approaches are necessary for comprehensive coverage. Unit tests catch concrete bugs and validate specific scenarios, while property tests verify general correctness across a wide range of inputs.

### Property-Based Testing

**Framework Selection:**
- **Python**: Use `hypothesis` library for property-based testing
- Hypothesis provides powerful data generation strategies and automatic shrinking of failing examples

**Configuration:**
- Each property test MUST run minimum 100 iterations (due to randomization)
- Use `@given` decorator with appropriate strategies for input generation
- Configure hypothesis settings: `max_examples=100, deadline=None`

**Test Tagging:**
Each property-based test MUST include a comment referencing its design document property:
```python
# Feature: customer-churn-prediction, Property 1: CSV Validation Completeness
@given(csv_data=csv_strategy())
def test_csv_validation_completeness(csv_data):
    # Test implementation
```

**Property Test Implementation:**
- Each correctness property MUST be implemented by a SINGLE property-based test
- Use hypothesis strategies to generate diverse test inputs
- Focus on invariants that should hold for all valid inputs
- Test edge cases through hypothesis's automatic shrinking

### Unit Testing

**Framework:**
- Use `pytest` for unit testing
- Use `pytest-cov` for coverage reporting
- Target: 80% code coverage minimum

**Unit Test Focus:**
- Specific examples demonstrating correct behavior
- Edge cases (boundary values, empty inputs, maximum sizes)
- Error conditions and exception handling
- Integration points between components
- Mock external dependencies (file system, network)

**Test Organization:**
```
tests/
├── test_data/
│   ├── test_ingestion.py          # Data loading and validation
│   ├── test_preprocessing.py      # Imputation, encoding, outliers
│   └── test_feature_engineering.py # Feature creation and pipelines
├── test_models/
│   ├── test_trainer.py            # Model training and evaluation
│   ├── test_predictor.py          # Prediction service
│   └── test_model_manager.py      # Model versioning and loading
├── test_explainability/
│   └── test_shap_engine.py        # SHAP computation and plots
└── test_api/
    └── test_routes.py             # API endpoints and responses
```

### Integration Testing

**Scope:**
- End-to-end workflows (data ingestion → preprocessing → training → prediction)
- API endpoint testing with real HTTP requests
- File upload and download workflows
- Model save/load cycles

**Tools:**
- Use `pytest` with fixtures for integration tests
- Use `requests` library for API testing
- Use temporary directories for file operations

### Test Data Strategy

**Synthetic Data Generation:**
- Create synthetic datasets with known properties for testing
- Use hypothesis strategies for random data generation
- Include edge cases: empty datasets, single row, maximum size
- Include data quality issues: missing values, outliers, duplicates

**Sample Datasets:**
- Provide small sample datasets (100-1000 rows) for quick testing
- Include datasets with various data quality issues
- Version control test datasets in `tests/fixtures/`

### Continuous Integration

**CI Pipeline:**
1. Run linting (flake8, black, mypy)
2. Run unit tests with coverage reporting
3. Run property-based tests (100 iterations each)
4. Run integration tests
5. Generate coverage report (fail if <80%)
6. Build Docker image
7. Run security scans (bandit, safety)

**Tools:**
- GitHub Actions or GitLab CI for automation
- pytest-xdist for parallel test execution
- Coverage.py for coverage reporting

### Performance Testing

**Load Testing:**
- Use `locust` or `k6` for load testing
- Test scenarios:
  - Single prediction endpoint: 100 concurrent users
  - Batch prediction endpoint: 10 concurrent uploads
  - Sustained load: 1000 requests per minute for 10 minutes

**Benchmarking:**
- Measure prediction latency (p50, p95, p99)
- Measure SHAP computation time
- Measure model loading time
- Track performance across model versions

### Test Coverage Goals

**Code Coverage:**
- Overall: 80% minimum
- Data layer: 90% (critical for data quality)
- Model layer: 85% (critical for predictions)
- API layer: 80%
- Explainability layer: 75%

**Property Coverage:**
- All 39 correctness properties MUST have corresponding property tests
- Each property test MUST reference its property number
- Properties marked as "edge-case" should be included in property test generators

### Example Property Test

```python
from hypothesis import given, strategies as st
import pytest

# Feature: customer-churn-prediction, Property 13: Prediction Probability Bounds
@given(customer_data=customer_data_strategy())
def test_prediction_probability_bounds(customer_data):
    """
    For any customer data, predictions should be between 0 and 1.
    Validates: Requirements 5.1
    """
    predictor = PredictionService()
    result = predictor.predict_single(customer_data)
    
    assert 0.0 <= result.churn_probability <= 1.0, \
        f"Probability {result.churn_probability} outside valid range [0, 1]"
```

### Example Unit Test

```python
def test_prediction_service_invalid_input():
    """Test that invalid input returns appropriate error."""
    predictor = PredictionService()
    invalid_data = {"customer_id": "123"}  # Missing required fields
    
    with pytest.raises(ValidationError) as exc_info:
        predictor.predict_single(invalid_data)
    
    assert "tenure" in str(exc_info.value)
    assert "required field" in str(exc_info.value).lower()
```


## Future Enhancements

### Phase 2 Enhancements

**Advanced Model Features:**
- Multi-model ensemble (XGBoost + LightGBM + CatBoost)
- Automated model retraining pipeline with drift detection
- A/B testing framework for model comparison
- Confidence intervals for predictions
- Calibrated probability predictions

**Enhanced Explainability:**
- LIME integration for alternative explanations
- Counterfactual explanations ("What would need to change to prevent churn?")
- Feature contribution trends over time
- Cohort-based analysis (explain patterns for customer segments)
- Natural language explanation generation

**Advanced Features:**
- Real-time prediction streaming with Kafka
- Customer segmentation and clustering
- Churn risk scoring with business impact calculation
- Recommendation engine for retention actions
- Time-series analysis for churn prediction trends

### Phase 3 Enhancements

**MLOps Integration:**
- MLflow for experiment tracking and model registry
- Kubeflow or Airflow for pipeline orchestration
- Model monitoring dashboard with Grafana
- Automated model retraining triggers
- Feature store integration (Feast or Tecton)

**Advanced Analytics:**
- Survival analysis for time-to-churn prediction
- Causal inference for intervention effectiveness
- Multi-touch attribution for retention campaigns
- Customer lifetime value prediction
- Propensity scoring for upsell opportunities

**Production Features:**
- Multi-tenancy support for different business units
- Role-based access control with user management
- Audit logging for compliance
- Data lineage tracking
- Model governance and approval workflows

### Scalability Enhancements

**Performance Optimization:**
- Model serving with TensorFlow Serving or TorchServe
- GPU acceleration for SHAP computation
- Distributed training with Dask or Ray
- Caching layer with Redis for frequent queries
- CDN integration for static assets

**Infrastructure:**
- Kubernetes deployment with auto-scaling
- Service mesh (Istio) for traffic management
- Distributed tracing with Jaeger
- Centralized logging with ELK stack
- Infrastructure as Code with Terraform

### User Experience Enhancements

**Interface Improvements:**
- Mobile application (React Native or Flutter)
- Interactive dashboards with drill-down capabilities
- Customizable alerts and notifications
- Scheduled report generation and email delivery
- Export to PowerPoint/PDF for presentations

**Collaboration Features:**
- Shared workspaces for teams
- Comments and annotations on predictions
- Version control for analysis workflows
- Integration with Slack/Teams for notifications
- Collaborative filtering and saved views

### Data Enhancements

**Data Sources:**
- Integration with CRM systems (Salesforce, HubSpot)
- Real-time data streaming from operational databases
- External data enrichment (demographic, economic indicators)
- Social media sentiment analysis
- Customer support ticket analysis

**Feature Engineering:**
- Automated feature engineering with Featuretools
- Deep learning for automatic feature extraction
- Graph features from customer interaction networks
- NLP features from customer communications
- Time-series features with tsfresh

### Compliance and Governance

**Regulatory Compliance:**
- GDPR compliance toolkit (data deletion, export, consent)
- Model fairness testing and bias detection
- Explainability reports for regulatory requirements
- Data anonymization and pseudonymization
- Compliance audit trail

**Model Governance:**
- Model risk management framework
- Model validation and testing protocols
- Model documentation and lineage
- Approval workflows for production deployment
- Incident response procedures

---

## Summary

This design document provides a comprehensive blueprint for building an explainable customer churn prediction system. The architecture emphasizes:

1. **Modularity**: Clear separation of concerns across data, ML, explainability, and web layers
2. **Explainability**: SHAP integration as a core component, not an afterthought
3. **Production-Ready**: Comprehensive error handling, logging, security, and monitoring
4. **Testability**: 39 correctness properties with dual testing approach (unit + property-based)
5. **Scalability**: Designed for cloud deployment with horizontal scaling capabilities
6. **Portfolio-Ready**: Professional engineering practices suitable for job placement demonstrations

The system leverages industry-standard tools (XGBoost, SHAP, Python, Docker) and follows best practices in ML engineering, making it an excellent portfolio project that demonstrates both technical depth and practical software engineering skills.
