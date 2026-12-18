import React, { useState, useEffect } from 'react';
import { Sun, Moon, Plus, RotateCcw, Download, Printer, AlertCircle, X } from 'lucide-react';
import { Sidebar } from './components/layout/Sidebar';
import { Header } from './components/layout/Header';
import { Dashboard } from './pages/Dashboard';
import { AnalyzePlant } from './pages/AnalyzePlant';
import { KnowledgeBase } from './pages/KnowledgeBase';
import { CommonDiseases } from './pages/CommonDiseases';
import { TreatmentGuide } from './pages/TreatmentGuide';
import { TipsPrevention } from './pages/TipsPrevention';
import { QualityModal } from './components/quality/QualityModal';
import { AnalyzingScreen } from './components/analysis/AnalyzingScreen';
import { ResultView } from './components/results/ResultView';
import { 
  PageRoute, 
  ThemeMode, 
  ModelMetadata, 
  ExampleLeaf, 
  QualityCheckResult, 
  AnalysisResponse 
} from './types';
import { 
  triggerWarmup,
  fetchModels, 
  fetchExamples, 
  checkImageQuality, 
  analyzePlant, 
  analyzeExample 
} from './services/api';
import { exportAnalysisAsJSON, printDiagnosticReport } from './utils/reportGenerator';

export function App() {
  const [currentPage, setCurrentPage] = useState<PageRoute>('dashboard');
  const [theme, setTheme] = useState<ThemeMode>(() => {
    return (localStorage.getItem('plantcare_theme') as ThemeMode) || 'light';
  });

  const [availableModels, setAvailableModels] = useState<ModelMetadata[]>([
    {
      id: 'efficientnet_b0',
      name: 'EfficientNet-B0',
      architecture: 'efficientnet_b0',
      version: '2.2.0',
      dataset_version: '3.4',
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
      dataset_version: '3.4',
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
      dataset_version: '1.0',
      temperature: 1.0,
      ece: undefined,
      accuracy: undefined,
      weighted_f1: undefined,
      latency_ms: undefined,
      is_default: false
    }
  ]);
  const [selectedModel, setSelectedModel] = useState<string>('efficientnet_b0');
  const [examples, setExamples] = useState<ExampleLeaf[]>([]);
  const [selectedDiseaseForKB, setSelectedDiseaseForKB] = useState<string | null>(null);

  // Direct Analysis State triggered from Dashboard or Analyze page
  const [directAnalysisStep, setDirectAnalysisStep] = useState<'idle' | 'quality' | 'analyzing' | 'result'>('idle');
  const [directFile, setDirectFile] = useState<File | null>(null);
  const [directPreviewUrl, setDirectPreviewUrl] = useState<string | null>(null);
  const [directQuality, setDirectQuality] = useState<QualityCheckResult | null>(null);
  const [directResult, setDirectResult] = useState<AnalysisResponse | null>(null);
  const [directError, setDirectError] = useState<string | null>(null);
  const [isGlobalLoading, setIsGlobalLoading] = useState<boolean>(false);

  useEffect(() => {
    // Apply theme to document root
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    localStorage.setItem('plantcare_theme', theme);
  }, [theme]);

  useEffect(() => {
    // Immediately ping Render backend container as soon as the app is opened
    triggerWarmup();

    // Load models and examples
    fetchModels().then((res) => {
      if (res.models && res.models.length > 0) {
        setAvailableModels(res.models);
        setSelectedModel(res.default || res.models[0].id);
      }
    });

    fetchExamples().then((data) => {
      setExamples(data);
    });
  }, []);

  const handleToggleTheme = () => {
    setTheme(prev => (prev === 'light' ? 'dark' : 'light'));
  };

  const handleDashboardImageSelected = async (file: File) => {
    setDirectFile(file);
    const url = URL.createObjectURL(file);
    setDirectPreviewUrl(url);
    setIsGlobalLoading(true);
    setDirectError(null);

    try {
      const qRes = await checkImageQuality(file);
      setDirectQuality(qRes);
      setDirectAnalysisStep('quality');
    } catch (err: any) {
      console.error('Quality check failed:', err);
      setDirectError(err.message || 'Image quality check failed. Please ensure the backend is online.');
      handleResetDirect();
    } finally {
      setIsGlobalLoading(false);
    }
  };

  const executeDirectAnalysis = async (fileToUse?: File, skipQuality: boolean = false) => {
    const file = fileToUse || directFile;
    if (!file) return;

    setDirectAnalysisStep('analyzing');
    setIsGlobalLoading(true);
    setDirectError(null);

    try {
      const res = await analyzePlant(file, selectedModel, skipQuality, true);
      setDirectResult(res);
      setDirectAnalysisStep('result');
    } catch (err: any) {
      console.error('Analysis error:', err);
      setDirectError(err.message || 'Analysis encountered an issue. Please try another image.');
      handleResetDirect();
    } finally {
      setIsGlobalLoading(false);
    }
  };

  const handleSelectExample = async (exampleId: string) => {
    setIsGlobalLoading(true);
    setDirectError(null);
    const exObj = examples.find(e => e.id === exampleId);
    const previewUrl = exObj?.image_url || `/examples/${exampleId}.jpg`;
    setDirectPreviewUrl(previewUrl);
    setDirectAnalysisStep('analyzing');

    try {
      const res = await analyzeExample(exampleId, selectedModel, true);
      setDirectResult(res);
      setDirectAnalysisStep('result');
    } catch (err: any) {
      console.error('Example analysis error:', err);
      setDirectError(err.message || 'Failed to analyze sample leaf. Please ensure backend is running.');
      handleResetDirect();
    } finally {
      setIsGlobalLoading(false);
    }
  };

  const handleResetDirect = () => {
    setDirectAnalysisStep('idle');
    setDirectFile(null);
    if (directPreviewUrl && !directPreviewUrl.startsWith('/examples')) {
      URL.revokeObjectURL(directPreviewUrl);
    }
    setDirectPreviewUrl(null);
    setDirectQuality(null);
    setDirectResult(null);
  };

  const handleNavigate = (page: PageRoute) => {
    handleResetDirect();
    setDirectError(null);
    setCurrentPage(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleOpenDiseaseInKB = (diseaseId: string) => {
    setSelectedDiseaseForKB(diseaseId);
    handleResetDirect();
    setDirectError(null);
    setCurrentPage('knowledge');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const currentModelName = availableModels.find(m => m.id === selectedModel)?.name || 'EfficientNet-B0';

  const getPageTitle = (page: PageRoute) => {
    switch (page) {
      case 'dashboard': return 'Dashboard Overview';
      case 'analyze': return 'AI Plant Health Diagnosis';
      case 'knowledge': return 'Pathology Knowledge Base';
      case 'diseases': return 'Common Agricultural Diseases';
      case 'treatment': return 'Integrated Disease Treatment Guide';
      case 'prevention': return 'Cultural Best Practices & Prevention';
      default: return 'PlantCare';
    }
  };

  return (
    <div className="min-h-screen flex bg-primary text-primary-color font-sans antialiased">
      {/* Fixed Persistent Desktop Sidebar */}
      <div className="hidden md:block shrink-0 sticky top-0 h-screen z-30">
        <Sidebar
          currentPage={currentPage}
          onNavigate={handleNavigate}
          selectedModel={selectedModel}
          availableModels={availableModels}
          onSelectModel={setSelectedModel}
        />
      </div>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Mobile Header with Burger Navigation Menu */}
        <Header
          currentPage={currentPage}
          onNavigate={handleNavigate}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          onNewAnalysis={() => handleNavigate('analyze')}
          selectedModel={selectedModel}
          availableModels={availableModels}
          onSelectModel={setSelectedModel}
          analysisResult={directAnalysisStep === 'result' ? directResult : null}
          onExportJSON={() => directResult && exportAnalysisAsJSON(directResult)}
          onDownloadReport={() => directResult && printDiagnosticReport(directResult)}
          onResetAnalysis={handleResetDirect}
        />

        {/* Desktop Top Header Bar */}
        <header className="hidden md:flex items-center justify-between px-6 lg:px-8 py-3.5 border-b border-subtle bg-surface/95 backdrop-blur-md sticky top-0 z-30 select-none transition-colors">
          {directAnalysisStep === 'result' && directResult ? (
            /* Post-Analysis Top Bar */
            <div className="w-full flex flex-wrap items-center justify-between gap-3">
              <button
                onClick={handleResetDirect}
                className="flex items-center gap-2 text-xs font-semibold text-secondary-color hover:text-primary-color transition-colors cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>← Back to Dashboard</span>
              </button>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={handleResetDirect}
                  className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold shadow-xs shadow-emerald-600/20 hover:scale-[1.02] active:scale-[0.98] transition-all cursor-pointer"
                  title="Analyze another plant"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Analyze Another Plant</span>
                </button>

                <button
                  onClick={handleToggleTheme}
                  className="p-2 rounded-xl bg-surface-elevated hover:bg-surface text-secondary-color hover:text-primary-color border border-subtle transition-all cursor-pointer"
                  title={`Switch to ${theme === 'light' ? 'Dark' : 'Light'} Mode`}
                >
                  {theme === 'light' ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
                </button>

                <button
                  onClick={() => exportAnalysisAsJSON(directResult)}
                  className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-surface-elevated hover:bg-surface text-xs font-semibold text-secondary-color hover:text-primary-color border border-subtle transition-all cursor-pointer"
                  title="Download JSON metadata"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export to JSON</span>
                </button>

                <button
                  onClick={() => printDiagnosticReport(directResult)}
                  className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-surface-elevated hover:bg-surface text-xs font-semibold text-primary-color border border-subtle transition-all cursor-pointer"
                  title="Print or export diagnostic report"
                >
                  <Printer className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                  <span>Download Report</span>
                </button>
              </div>
            </div>
          ) : (
            /* Standard Pages Top Bar */
            <>
              <div className="flex items-center gap-2 text-sm font-semibold text-secondary-color">
                <span className="text-xs uppercase tracking-wider text-muted-color">PlantCare</span>
                <span className="text-muted-color">/</span>
                <span className="text-primary-color font-bold">
                  {getPageTitle(currentPage)}
                </span>
              </div>

              <div className="flex items-center gap-2.5">
                {currentPage !== 'analyze' && (
                  <button
                    onClick={() => handleNavigate('analyze')}
                    className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold shadow-xs shadow-emerald-600/20 hover:scale-[1.02] active:scale-[0.98] transition-all cursor-pointer"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    <span>Analyze Plant</span>
                  </button>
                )}

                <button
                  onClick={handleToggleTheme}
                  className="p-2 rounded-xl bg-surface-elevated hover:bg-surface text-secondary-color hover:text-primary-color border border-subtle transition-all cursor-pointer"
                  title={`Switch to ${theme === 'light' ? 'Dark' : 'Light'} Mode`}
                >
                  {theme === 'light' ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
                </button>
              </div>
            </>
          )}
        </header>

        {/* Page Container */}
        <main className="flex-1 p-4 sm:p-6 md:p-8 lg:p-10 max-w-7xl w-full mx-auto">
          {/* In-App Error Notification Banner */}
          {directError && (
            <div className="mb-6 p-4 rounded-2xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900/60 text-red-800 dark:text-red-200 flex items-start justify-between gap-3 shadow-xs animate-in fade-in slide-in-from-top-2 duration-300">
              <div className="flex items-start gap-3">
                <AlertCircle className="w-5 h-5 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
                <div>
                  <h4 className="text-xs font-bold uppercase tracking-wider text-red-900 dark:text-red-300">
                    Analysis Notice
                  </h4>
                  <p className="text-xs mt-0.5 text-red-700 dark:text-red-200 leading-relaxed">
                    {directError}
                  </p>
                </div>
              </div>
              <button
                onClick={() => setDirectError(null)}
                className="p-1 rounded-lg text-red-500 hover:text-red-700 dark:hover:text-red-200 hover:bg-red-100 dark:hover:bg-red-900/40 transition-colors"
                title="Dismiss"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* If Direct Analysis from Dashboard is active, render the step */}
          {directAnalysisStep === 'quality' && directPreviewUrl && directQuality ? (
            <div className="space-y-6">
              <QualityModal
                imagePreviewUrl={directPreviewUrl}
                qualityResult={directQuality}
                onProceed={() => executeDirectAnalysis(undefined, false)}
                onRetry={handleResetDirect}
              />
            </div>
          ) : directAnalysisStep === 'analyzing' && directPreviewUrl ? (
            <div className="space-y-6">
              <AnalyzingScreen
                imagePreviewUrl={directPreviewUrl}
                modelName={currentModelName}
              />
            </div>
          ) : directAnalysisStep === 'result' && directResult && directPreviewUrl ? (
            <ResultView
              analysis={directResult}
              originalImagePreview={directPreviewUrl}
              onReset={handleResetDirect}
              onOpenInKnowledgeBase={handleOpenDiseaseInKB}
            />
          ) : (
            <>
              {currentPage === 'dashboard' && (
                <Dashboard
                  onImageSelected={handleDashboardImageSelected}
                  onSelectExample={handleSelectExample}
                  examples={examples}
                  isLoading={isGlobalLoading}
                />
              )}

              {currentPage === 'analyze' && (
                <AnalyzePlant
                  selectedModel={selectedModel}
                  modelName={currentModelName}
                  onAnalysisComplete={(res, previewUrl) => {
                    setDirectResult(res);
                    setDirectPreviewUrl(previewUrl);
                    setDirectAnalysisStep('result');
                  }}
                />
              )}

              {currentPage === 'knowledge' && (
                <KnowledgeBase
                  initialDiseaseId={selectedDiseaseForKB}
                  onClearInitialDisease={() => setSelectedDiseaseForKB(null)}
                />
              )}

              {currentPage === 'diseases' && (
                <CommonDiseases onOpenDiseaseInKB={handleOpenDiseaseInKB} />
              )}

              {currentPage === 'treatment' && (
                <TreatmentGuide onOpenDiseaseInKB={handleOpenDiseaseInKB} />
              )}

              {currentPage === 'prevention' && <TipsPrevention />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
