import React, { useEffect, useState } from "react";
import { Check, Menu, RotateCcw, X } from "lucide-react";
import { fetchModels } from "./api";
import StepConfigure from "./components/StepConfigure";
import StepResults from "./components/StepResults";
import StepTrain from "./components/StepTrain";
import StepUpload from "./components/StepUpload";

const NAV_ITEMS = [
  { id: 1, label: "Datasets", hint: "Upload or pick a dataset" },
  { id: 2, label: "Columns & EDA", hint: "Load a dataset first to configure columns" },
  { id: 3, label: "Model Studio", hint: "Select output and feature columns first" },
  { id: 4, label: "Evaluation", hint: "Train a model or run AutoML first" },
];

export default function App() {
  const [step, setStep] = useState(1);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [modelCatalog, setModelCatalog] = useState({ classification: [], regression: [] });
  const [datasetSession, setDatasetSession] = useState(null);
  const [config, setConfig] = useState({
    targetColumns: [],
    featureColumns: [],
    columnTypes: {},
    problemType: "classification",
    problemTypeLocked: false,
    testSize: 0.2,
    numImputer: "median",
    catImputer: "most_frequent",
    scaler: "standard",
  });
  const [automlResult, setAutomlResult] = useState(null);
  const [customResult, setCustomResult] = useState(null);
  const [activeViewMode, setActiveViewMode] = useState("automl");

  useEffect(() => {
    fetchModels()
      .then(setModelCatalog)
      .catch(() => {});
  }, []);

  const handleDatasetLoaded = (data) => {
    setDatasetSession(data);
    const cols = data.train_info.columns.map((c) => c.name);
    const targets = data.suggested_target || (cols.length ? [cols[cols.length - 1]] : []);
    const features = cols.filter((c) => !targets.includes(c));
    setConfig({
      targetColumns: targets,
      featureColumns: features,
      columnTypes: {},
      problemType: data.suggested_problem_type || "classification",
      problemTypeLocked: false,
      testSize: 0.2,
      numImputer: "median",
      catImputer: "most_frequent",
      scaler: "standard",
    });
    setAutomlResult(null);
    setCustomResult(null);
  };

  const canReachStep = (s) => {
    if (s === 1) return true;
    if (s === 2) return Boolean(datasetSession);
    if (s === 3) return Boolean(datasetSession && config.targetColumns.length > 0 && config.featureColumns.length > 0);
    if (s === 4) return Boolean(automlResult || customResult);
    return false;
  };

  const goToStep = (s) => {
    if (!canReachStep(s)) return;
    setStep(s);
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#f5f6f8] text-neutral-900 flex flex-col">
      {/* Adaptive Single-Row Navbar with Improved UX */}
      <header className="sticky top-0 z-30 bg-white border-b border-neutral-300 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
        <div className="w-full max-w-[1680px] mx-auto px-4 sm:px-6 lg:px-8 h-14 flex items-center justify-between gap-4">
          {/* Left: Brand + Inline Navigation */}
          <div className="flex items-center h-full min-w-0">
            <button
              type="button"
              onClick={() => goToStep(1)}
              className="flex items-center gap-2.5 shrink-0 focus:outline-none group"
            >
              <svg
                width="20"
                height="20"
                viewBox="0 0 20 20"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
                aria-hidden="true"
                className="shrink-0"
              >
                <rect x="2" y="11" width="3.5" height="7" fill="#111827" />
                <rect x="8.25" y="6" width="3.5" height="12" fill="#0369A1" />
                <rect x="14.5" y="2" width="3.5" height="16" fill="#111827" />
              </svg>
              <span className="text-[15px] font-semibold tracking-tight text-neutral-900 group-hover:text-sky-800 transition-colors">
                AutoML
              </span>
            </button>

            <div className="hidden md:block h-5 w-px bg-neutral-300 mx-5 shrink-0" />

            <nav className="hidden md:flex items-center h-full gap-1">
              {NAV_ITEMS.map((item) => {
                const enabled = canReachStep(item.id);
                const active = step === item.id;
                const completed = step > item.id && enabled;
                return (
                  <button
                    key={item.id}
                    type="button"
                    disabled={!enabled}
                    onClick={() => goToStep(item.id)}
                    title={enabled ? item.label : item.hint}
                    className={`relative h-full inline-flex items-center gap-2 px-3.5 text-[13px] whitespace-nowrap transition-colors ${
                      active
                        ? "text-neutral-900 font-semibold bg-neutral-50/80"
                        : enabled
                        ? "text-neutral-600 hover:text-neutral-900 hover:bg-neutral-50 font-medium"
                        : "text-neutral-400 cursor-not-allowed font-medium"
                    }`}
                  >
                    <span
                      className={`w-4 h-4 rounded-[2px] text-[10px] font-mono font-semibold flex items-center justify-center border ${
                        active
                          ? "bg-neutral-900 text-white border-neutral-900"
                          : completed
                          ? "bg-emerald-50 text-emerald-700 border-emerald-300"
                          : enabled
                          ? "bg-white text-neutral-600 border-neutral-300"
                          : "bg-neutral-100 text-neutral-400 border-neutral-200"
                      }`}
                    >
                      {completed ? <Check className="w-2.5 h-2.5" /> : item.id}
                    </span>
                    <span>{item.label}</span>
                    {active && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-sky-700" />
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          {/* Right: Dataset Context & Mobile Menu Toggle */}
          <div className="flex items-center gap-2.5 shrink-0">
            {datasetSession ? (
              <div className="flex items-center gap-2">
                <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 bg-neutral-50 border border-neutral-300 rounded-[3px] text-xs">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-600 shrink-0" />
                  <span className="font-medium text-neutral-900 max-w-[140px] truncate" title={datasetSession.train_filename}>
                    {datasetSession.train_filename}
                  </span>
                  <span className="hidden lg:inline text-neutral-300">|</span>
                  <span className="hidden lg:inline font-mono text-neutral-600">
                    {datasetSession.train_info.rows}×{datasetSession.train_info.columns_count}
                  </span>
                  {config.targetColumns.length > 0 && (
                    <>
                      <span className="hidden xl:inline text-neutral-300">|</span>
                      <span className="hidden xl:inline font-mono text-sky-800 font-medium">
                        {config.targetColumns.join(", ")}
                      </span>
                    </>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => goToStep(1)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[3px] border border-neutral-300 bg-white text-xs font-medium text-neutral-700 hover:border-neutral-900 hover:text-neutral-900 transition-colors"
                  title="Switch or upload a new dataset"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span className="hidden sm:inline">Switch</span>
                </button>
              </div>
            ) : (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[3px] bg-neutral-100 border border-neutral-200 text-xs text-neutral-600">
                <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
                Step 1: Load Data
              </span>
            )}

            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              className="md:hidden p-1.5 rounded-[3px] border border-neutral-300 text-neutral-700 hover:bg-neutral-50"
              aria-label="Toggle navigation menu"
            >
              {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile Adaptive Dropdown Nav */}
        {mobileMenuOpen && (
          <div className="md:hidden border-t border-neutral-200 bg-white px-4 py-2 space-y-1">
            {NAV_ITEMS.map((item) => {
              const enabled = canReachStep(item.id);
              const active = step === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  disabled={!enabled}
                  onClick={() => goToStep(item.id)}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-[3px] text-xs font-medium ${
                    active
                      ? "bg-neutral-900 text-white"
                      : enabled
                      ? "text-neutral-700 hover:bg-neutral-100"
                      : "text-neutral-400 cursor-not-allowed"
                  }`}
                >
                  <span>
                    {item.id}. {item.label}
                  </span>
                  {!enabled && <span className="text-[10px] text-neutral-400">Locked</span>}
                </button>
              );
            })}
          </div>
        )}
      </header>

      {/* Main Fluid Workspace */}
      <main className="flex-1 w-full max-w-[1680px] mx-auto px-4 sm:px-6 lg:px-8 py-5">
        {step === 1 && (
          <StepUpload
            datasetSession={datasetSession}
            onDatasetLoaded={handleDatasetLoaded}
            onContinue={() => goToStep(2)}
          />
        )}

        {step === 2 && datasetSession && (
          <StepConfigure
            datasetSession={datasetSession}
            config={config}
            setConfig={setConfig}
            onContinue={() => goToStep(3)}
          />
        )}

        {step === 3 && datasetSession && (
          <StepTrain
            datasetSession={datasetSession}
            config={config}
            modelCatalog={modelCatalog}
            onAutoMLComplete={(res) => {
              setAutomlResult(res);
              setActiveViewMode("automl");
              setStep(4);
            }}
            onCustomTrainComplete={(res) => {
              setCustomResult(res);
              setActiveViewMode("custom");
              setStep(4);
            }}
          />
        )}

        {step === 4 && (
          <div className="space-y-5">
            {automlResult && customResult && (
              <div className="inline-flex border border-neutral-300 bg-white rounded-[3px] overflow-hidden shadow-[0_1px_2px_rgba(0,0,0,0.04)]">
                <button
                  type="button"
                  onClick={() => setActiveViewMode("automl")}
                  className={`px-3.5 py-1.5 text-xs font-medium border-r border-neutral-300 ${
                    activeViewMode === "automl" ? "bg-neutral-900 text-white" : "text-neutral-700 hover:bg-neutral-50"
                  }`}
                >
                  AutoML Benchmark
                </button>
                <button
                  type="button"
                  onClick={() => setActiveViewMode("custom")}
                  className={`px-3.5 py-1.5 text-xs font-medium ${
                    activeViewMode === "custom" ? "bg-neutral-900 text-white" : "text-neutral-700 hover:bg-neutral-50"
                  }`}
                >
                  Custom Run ({customResult.model_name})
                </button>
              </div>
            )}
            <StepResults
              datasetSession={datasetSession}
              config={config}
              automlResult={automlResult}
              customResult={customResult}
              activeViewMode={activeViewMode}
              onBackToTrain={() => goToStep(3)}
            />
          </div>
        )}
      </main>
    </div>
  );
}
