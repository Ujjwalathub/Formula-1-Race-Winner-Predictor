/**
 * F1-Predict API Service
 * 
 * Centralized API communication with the backend.
 * Handles requests, errors, and type safety.
 */

// API Configuration
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
const API_VERSION = import.meta.env.VITE_API_VERSION || "v1";
const API_PREFIX = `/api/${API_VERSION}`;

// Type Definitions
export interface DriverPrediction {
  driver_id: string;
  constructor_id: string;
  grid: number;
  predicted_position: number;
  predicted_continuous: number;
  confidence?: number | null;
}

export interface PredictionMetadata {
  model_version?: string;
  prediction_method?: string;
  cv_mae_mean?: number;
  cv_r2_mean?: number;
  test_mae?: number;
  test_r2?: number;
}

export interface RacePredictionRequest {
  season: number;
  round_num: number;
  circuit_id: string;
  drivers: DriverFeatures[];
}

export interface DriverFeatures {
  driver_id: string;
  constructor_id: string;
  circuit_id: string;
  grid: number;
  driver_rolling_pos_5: number;
  driver_rolling_pts_5: number;
  constructor_rolling_pos_5: number;
  constructor_rolling_pts_5: number;
  driver_dnf_rate_10: number;
  constructor_dnf_rate_10: number;
  circuit_grid_pos_corr: number;
  q1_best_gap: number;
}

export interface RacePredictionResponse {
  season: number;
  round_num: number;
  circuit_id: string;
  predictions: DriverPrediction[];
  metadata?: PredictionMetadata;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  models_loaded: boolean;
}

export interface ModelInfoResponse {
  model_version: string;
  training_date?: string;
  cv_results?: {
    mae_mean?: number;
    mae_std?: number;
    r2_mean?: number;
    r2_std?: number;
  };
  test_performance?: {
    mae?: number;
    r2?: number;
    samples?: number;
  };
  features?: string[];
  artifacts?: any;
}

// API Error Class
export class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
    public details?: any
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/**
 * Make an API request with proper error handling
 */
async function apiRequest<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  
  const defaultOptions: RequestInit = {
    headers: {
      "Content-Type": "application/json",
      "Accept": "application/json",
      ...options.headers,
    },
    ...options,
  };

  try {
    const response = await fetch(url, defaultOptions);
    
    if (!response.ok) {
      let errorMessage = `HTTP ${response.status}: ${response.statusText}`;
      let errorDetails = null;
      
      try {
        const errorData = await response.json();
        errorMessage = errorData.detail || errorMessage;
        errorDetails = errorData;
      } catch {
        // If error response is not JSON, use status text
      }
      
      throw new ApiError(errorMessage, response.status, errorDetails);
    }
    
    return await response.json();
  } catch (error) {
    if (error instanceof ApiError) {
      throw error;
    }
    
    // Network error or other issues
    if (error instanceof TypeError && error.message.includes("fetch")) {
      throw new ApiError(
        "Cannot connect to backend. Please ensure the API server is running.",
        0,
        { originalError: error.message }
      );
    }
    
    throw new ApiError(
      error instanceof Error ? error.message : "Unknown error occurred",
      undefined,
      error
    );
  }
}

/**
 * Check backend health status
 */
export async function checkHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>(`${API_PREFIX}/predict/health`);
}

/**
 * Get model information and metadata
 */
export async function getModelInfo(): Promise<ModelInfoResponse> {
  return apiRequest<ModelInfoResponse>(`${API_PREFIX}/predict/model-info`);
}

/**
 * Predict race results
 */
export async function predictRace(
  request: RacePredictionRequest
): Promise<RacePredictionResponse> {
  return apiRequest<RacePredictionResponse>(`${API_PREFIX}/predict/race`, {
    method: "POST",
    body: JSON.stringify(request),
  });
}

/**
 * Check if backend is reachable
 */
export async function isBackendOnline(): Promise<boolean> {
  try {
    const health = await checkHealth();
    return health.status === "healthy" && health.models_loaded;
  } catch {
    return false;
  }
}

/**
 * Get API base URL (useful for debugging)
 */
export function getApiBaseUrl(): string {
  return API_BASE_URL;
}

/**
 * Get full API URL with prefix
 */
export function getApiUrl(): string {
  return `${API_BASE_URL}${API_PREFIX}`;
}

// Export API configuration
export const apiConfig = {
  baseUrl: API_BASE_URL,
  version: API_VERSION,
  prefix: API_PREFIX,
  fullUrl: `${API_BASE_URL}${API_PREFIX}`,
};
