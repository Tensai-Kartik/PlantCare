import {
  AnalysisResponse,
  QualityCheckResult,
  ModelListResponse,
  ModelDisagreementResult,
  DiseaseListResponse,
  DiseaseInfo,
  ExampleLeaf
} from '../types';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

export type ServerWarmupStatus = 'checking' | 'waking' | 'online' | 'offline';

type StatusListener = (status: ServerWarmupStatus) => void;
const listeners = new Set<StatusListener>();
let currentServerStatus: ServerWarmupStatus = 'checking';

export function getServerStatus(): ServerWarmupStatus {
  return currentServerStatus;
}

export function subscribeServerStatus(listener: StatusListener): () => void {
  listeners.add(listener);
  listener(currentServerStatus);
  return () => {
    listeners.delete(listener);
  };
}

function updateServerStatus(status: ServerWarmupStatus) {
  if (currentServerStatus !== status) {
    currentServerStatus = status;
    listeners.forEach((cb) => cb(status));
  }
}

/**
 * Resilient fetch wrapper that automatically handles Render cold-start wake-up.
 * If backend returns 502/503/504 or network errors while waking up, it retries
 * with exponential backoff until the server is ready.
 */
async function fetchWithRetry(
  url: string,
  options: RequestInit = {},
  maxRetries: number = 5,
  initialDelayMs: number = 2500
): Promise<Response> {
  let lastError: any = null;
  let delay = initialDelayMs;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const res = await fetch(url, options);

      // Render cold-start gateway errors (502/503/504)
      if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < maxRetries) {
        console.info(`[Render Warmup] Backend is waking up (HTTP ${res.status}), retrying in ${delay}ms... (attempt ${attempt + 1}/${maxRetries})`);
        updateServerStatus('waking');
        await new Promise((r) => setTimeout(r, delay));
        delay = Math.min(delay * 1.5, 6000);
        continue;
      }

      if (res.ok) {
        updateServerStatus('online');
      }
      return res;
    } catch (err: any) {
      lastError = err;
      if (attempt < maxRetries) {
        console.info(`[Render Warmup] Waiting for server spin-up, retrying in ${delay}ms... (attempt ${attempt + 1}/${maxRetries})`);
        updateServerStatus('waking');
        await new Promise((r) => setTimeout(r, delay));
        delay = Math.min(delay * 1.5, 6000);
      }
    }
  }

  throw lastError || new Error('Failed to connect to backend after multiple attempts');
}

let warmupInitiated = false;

/**
 * Eagerly ping backend as soon as the app loads to trigger Render container spin-up.
 */
export async function triggerWarmup(): Promise<void> {
  if (warmupInitiated) return;
  warmupInitiated = true;

  try {
    updateServerStatus('checking');
    // Immediate early ping to trigger Render server wake-up as quickly as possible
    fetch(`${API_BASE}/health`, { method: 'GET', cache: 'no-store', mode: 'cors' }).catch(() => {});

    const res = await fetchWithRetry(`${API_BASE}/health`, { method: 'GET', cache: 'no-store' }, 8, 2500);
    if (res.ok) {
      updateServerStatus('online');
    } else {
      updateServerStatus('offline');
    }
  } catch (err) {
    console.warn('[Render Warmup] Background warmup completed with offline fallback:', err);
    updateServerStatus('offline');
  }
}

// Auto-trigger warmup immediately on client load
if (typeof window !== 'undefined') {
  triggerWarmup();
}

export async function fetchHealth(): Promise<{ status: string; calibration_enabled?: boolean; version?: string }> {
  try {
    const res = await fetchWithRetry(`${API_BASE}/health`, { method: 'GET' }, 2, 2000);
    if (!res.ok) throw new Error('Health check failed');
    return await res.json();
  } catch (err) {
    console.warn('Backend offline, running in resilient mode:', err);
    return { status: 'offline', calibration_enabled: true, version: '1.2.0' };
  }
}

export async function fetchModels(): Promise<ModelListResponse> {
  try {
    const res = await fetchWithRetry(`${API_BASE}/models`, { method: 'GET' }, 3, 2000);
    if (!res.ok) throw new Error('Failed to fetch models');
    return await res.json();
  } catch (err) {
    console.warn('Using fallback models metadata:', err);
    return {
      default: 'efficientnet_b0',
      models: [
        {
          id: 'efficientnet_b0',
          name: 'EfficientNet-B0',
          architecture: 'efficientnet_b0',
          version: '2.2.0',
          dataset: 'PlantCare Real Multi-Source (PlantDoc + DigiGreen + PlantVillage + AppleLeaf9 + AgML)',
          dataset_version: '3.4',
          class_count: 21,
          training_date: '2026-12-17',
          temperature: 1.153,
          ece: 0.0416,
          accuracy: 70.76,
          weighted_f1: 0.697,
          latency_ms: 34.04,
          latency_median_ms: 32.35,
          latency_p95_ms: 50.36,
          is_default: true
        },
        {
          id: 'mobilenet_v3_small',
          name: 'MobileNetV3-Small',
          architecture: 'mobilenet_v3_small',
          version: '2.2.0',
          dataset: 'PlantCare Real Multi-Source (PlantDoc + DigiGreen + PlantVillage + AppleLeaf9 + AgML)',
          dataset_version: '3.4',
          class_count: 21,
          training_date: '2026-12-17',
          temperature: 1.113,
          ece: 0.0515,
          accuracy: 63.12,
          weighted_f1: 0.6042,
          latency_ms: 8.5,
          latency_median_ms: 7.72,
          latency_p95_ms: 12.99,
          is_default: false
        },
        {
          id: 'resnet18',
          name: 'ResNet-18',
          architecture: 'resnet18',
          version: '1.2.0',
          dataset: 'Legacy synthetic v1 (not retrained on v3.4)',
          dataset_version: '1.0',
          class_count: 21,
          training_date: '2026-08-26',
          temperature: 1.0,
          ece: undefined,
          accuracy: undefined,
          weighted_f1: undefined,
          latency_ms: undefined,
          latency_median_ms: undefined,
          latency_p95_ms: undefined,
          is_default: false
        }
      ]
    };
  }
}

export async function checkImageQuality(file: File): Promise<QualityCheckResult> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetchWithRetry(`${API_BASE}/quality-check`, {
    method: 'POST',
    body: formData
  }, 4, 3000);

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Image quality check failed');
  }

  return await res.json();
}

export async function analyzePlant(
  file: File,
  modelId?: string,
  skipQualityCheck: boolean = false,
  enableModelComparison: boolean = true
): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append('file', file);
  if (modelId) formData.append('model_id', modelId);
  formData.append('skip_quality_check', String(skipQualityCheck));
  formData.append('enable_model_comparison', String(enableModelComparison));

  const res = await fetchWithRetry(`${API_BASE}/analyze`, {
    method: 'POST',
    body: formData
  }, 6, 3000);

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Plant analysis failed');
  }

  return await res.json();
}

export async function compareModels(file: File): Promise<ModelDisagreementResult> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetchWithRetry(`${API_BASE}/compare-models`, {
    method: 'POST',
    body: formData
  }, 4, 3000);

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Model comparison failed');
  }

  return await res.json();
}

export async function analyzeExample(
  exampleId: string,
  modelId?: string,
  enableModelComparison: boolean = true
): Promise<AnalysisResponse> {
  const url = new URL(`${API_BASE}/analyze-example/${exampleId}`);
  if (modelId) url.searchParams.append('model_id', modelId);
  if (enableModelComparison) url.searchParams.append('enable_model_comparison', 'true');

  const res = await fetchWithRetry(url.toString(), {
    method: 'POST'
  }, 5, 3000);

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Example analysis failed');
  }

  return await res.json();
}

export async function fetchDiseases(params?: {
  plant?: string;
  severity?: string;
  q?: string;
}): Promise<DiseaseListResponse> {
  try {
    const url = new URL(`${API_BASE}/diseases`);
    if (params?.plant && params.plant !== 'all') url.searchParams.append('plant', params.plant);
    if (params?.severity && params.severity !== 'all') url.searchParams.append('severity', params.severity);
    if (params?.q) url.searchParams.append('q', params.q);

    const res = await fetchWithRetry(url.toString(), { method: 'GET' }, 3, 2000);
    if (!res.ok) throw new Error('Failed to fetch disease knowledge base');
    return await res.json();
  } catch (err) {
    console.error('Error fetching diseases:', err);
    throw err;
  }
}

export async function fetchDiseaseDetail(id: string): Promise<DiseaseInfo> {
  const res = await fetchWithRetry(`${API_BASE}/diseases/${id}`, { method: 'GET' }, 3, 2000);
  if (!res.ok) throw new Error(`Disease with ID ${id} not found`);
  return await res.json();
}

export async function fetchExamples(): Promise<ExampleLeaf[]> {
  try {
    const res = await fetchWithRetry(`${API_BASE}/examples`, { method: 'GET' }, 3, 2000);
    if (!res.ok) throw new Error('Failed to fetch examples');
    return await res.json();
  } catch (err) {
    return [
      {
        id: 'tomato_early_blight',
        title: 'Tomato Early Blight',
        plant: 'Tomato',
        condition: 'Alternaria solani',
        image_url: '/examples/tomato_early_blight.jpg',
        is_healthy: false
      },
      {
        id: 'potato_late_blight',
        title: 'Potato Late Blight',
        plant: 'Potato',
        condition: 'Phytophthora infestans',
        image_url: '/examples/potato_late_blight.jpg',
        is_healthy: false
      },
      {
        id: 'apple_scab',
        title: 'Apple Scab',
        plant: 'Apple',
        condition: 'Venturia inaequalis',
        image_url: '/examples/apple_scab.jpg',
        is_healthy: false
      },
      {
        id: 'grape_black_rot',
        title: 'Grape Black Rot',
        plant: 'Grape',
        condition: 'Guignardia bidwellii',
        image_url: '/examples/grape_black_rot.jpg',
        is_healthy: false
      },
      {
        id: 'pepper_bell_bacterial_spot',
        title: 'Pepper Bacterial Spot',
        plant: 'Pepper',
        condition: 'Xanthomonas euvesicatoria',
        image_url: '/examples/pepper_bell_bacterial_spot.jpg',
        is_healthy: false
      },
      {
        id: 'tomato_healthy',
        title: 'Tomato Healthy Leaf',
        plant: 'Tomato',
        condition: 'Solanum lycopersicum',
        image_url: '/examples/tomato_healthy.jpg',
        is_healthy: true
      }
    ];
  }
}
