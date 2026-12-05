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
    <div className="min-h-screen bg-[#f8f5f0] text-[#2c1e14] flex flex-col">
      {/* Warm Off-White Navbar with Espresso & Amber Accents */}
      <header className="sticky top-0 z-30 bg-[#fcfbf8] border-b border-stone-300 shadow-[0_1px_2px_rgba(62,39,35,0.05)]">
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
                <rect x="2" y="11" width="3.5" height="7" fill="#4a3423" />
                <rect x="8.25" y="6" width="3.5" height="12" fill="#b45309" />
                <rect x="14.5" y="2" width="3.5" height="16" fill="#4a3423" />
              </svg>
              <span className="text-[15px] font-semibold tracking-tight text-[#2c1e14] group-hover:text-amber-800 transition-colors">
                AutoML
              </span>
            </button>

            <div className="hidden md:block h-5 w-px bg-stone-300 mx-5 shrink-0" />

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
                        ? "text-[#2c1e14] font-semibold bg-[#f3ede2]/75"
                        : enabled
                        ? "text-stone-600 hover:text-[#2c1e14] hover:bg-[#f3ede2]/50 font-medium"
                        : "text-stone-400 cursor-not-allowed font-medium"
                    }`}
                  >
                    <span
                      className={`w-4 h-4 rounded-[2px] text-[10px] font-mono font-semibold flex items-center justify-center border ${
                        active
                          ? "bg-[#4a3423] text-amber-50 border-[#4a3423]"
                          : completed
                          ? "bg-amber-50 text-amber-800 border-amber-400"
                          : enabled
                          ? "bg-[#fcfbf8] text-stone-700 border-stone-300"
                          : "bg-stone-100 text-stone-400 border-stone-200"
                      }`}
                    >
                      {completed ? <Check className="w-2.5 h-2.5" /> : item.id}
                    </span>
                    <span>{item.label}</span>
                    {active && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-amber-700" />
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
                <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 bg-[#f3ede2] border border-stone-300 rounded-[3px] text-xs">
                  <span className="w-1.5 h-1.5 rounded-full bg-amber-600 shrink-0" />
                  <span className="font-medium text-[#2c1e14] max-w-[140px] truncate" title={datasetSession.train_filename}>
                    {datasetSession.train_filename}
                  </span>
                  <span className="hidden lg:inline text-stone-400">|</span>
                  <span className="hidden lg:inline font-mono text-stone-600">
                    {datasetSession.train_info.rows}×{datasetSession.train_info.columns_count}
                  </span>
                  {config.targetColumns.length > 0 && (
                    <>
                      <span className="hidden xl:inline text-stone-400">|</span>
                      <span className="hidden xl:inline font-mono text-amber-800 font-medium">
                        {config.targetColumns.join(", ")}
                      </span>
                    </>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => goToStep(1)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[3px] border border-stone-300 bg-[#fcfbf8] text-xs font-medium text-stone-700 hover:border-[#4a3423] hover:text-[#2c1e14] transition-colors"
                  title="Switch or upload a new dataset"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span className="hidden sm:inline">Switch</span>
                </button>
              </div>
            ) : (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[3px] bg-amber-50/80 border border-amber-300 text-xs text-amber-900">
                <span className="w-1.5 h-1.5 rounded-full bg-amber-600" />
                Step 1: Load Data
              </span>
            )}

            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              className="md:hidden p-1.5 rounded-[3px] border border-stone-300 text-stone-700 hover:bg-stone-100"
              aria-label="Toggle navigation menu"
            >
              {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile Adaptive Dropdown Nav */}
        {mobileMenuOpen && (
          <div className="md:hidden border-t border-stone-200 bg-[#fcfbf8] px-4 py-2 space-y-1">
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
                      ? "bg-[#4a3423] text-amber-50"
                      : enabled
                      ? "text-stone-700 hover:bg-[#f3ede2]"
                      : "text-stone-400 cursor-not-allowed"
                  }`}
                >
                  <span>
                    {item.id}. {item.label}
                  </span>
                  {!enabled && <span className="text-[10px] text-stone-400">Locked</span>}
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
              <div className="inline-flex border border-stone-300 bg-[#fcfbf8] rounded-[3px] overflow-hidden shadow-[0_1px_2px_rgba(62,39,35,0.05)]">
                <button
                  type="button"
                  onClick={() => setActiveViewMode("automl")}
                  className={`px-3.5 py-1.5 text-xs font-medium border-r border-stone-300 ${
                    activeViewMode === "automl" ? "bg-[#4a3423] text-amber-50" : "text-stone-700 hover:bg-[#f3ede2]"
                  }`}
                >
                  AutoML Benchmark
                </button>
                <button
                  type="button"
                  onClick={() => setActiveViewMode("custom")}
                  className={`px-3.5 py-1.5 text-xs font-medium ${
                    activeViewMode === "custom" ? "bg-[#4a3423] text-amber-50" : "text-stone-700 hover:bg-[#f3ede2]"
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
              onAutoTuneComplete={(summary) => {
                if (activeViewMode === "automl") {
                  setAutomlResult(summary);
                } else if (summary?.leaderboard?.[0]) {
                  setCustomResult({
                    ...summary.leaderboard[0],
                    eval_source: summary.eval_source,
                    has_uploaded_test: summary.has_uploaded_test,
                    has_test_targets: summary.has_test_targets,
                  });
                }
              }}
              onBackToTrain={() => goToStep(3)}
            />
          </div>
        )}
      </main>
    </div>
  );
}
