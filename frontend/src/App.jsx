import React, { useEffect, useState } from "react";
import {
  Activity,
  Check,
  Database,
  SlidersHorizontal,
  Terminal,
} from "lucide-react";
import { fetchModels } from "./api";
import StepConfigure from "./components/StepConfigure";
import StepResults from "./components/StepResults";
import StepTrain from "./components/StepTrain";
import StepUpload from "./components/StepUpload";

const STEPS = [
  { id: 1, code: "01", label: "Data Ingestion", icon: Database },
  { id: 2, code: "02", label: "Schema & Features", icon: SlidersHorizontal },
  { id: 3, code: "03", label: "Model Training", icon: Terminal },
  { id: 4, code: "04", label: "Evaluation & Export", icon: Activity },
];

export default function App() {
  const [step, setStep] = useState(1);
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

  return (
    <div className="min-h-screen bg-white text-neutral-900 flex flex-col">
      {/* Flat Enterprise Top Bar */}
      <header className="sticky top-0 z-30 bg-white border-b border-neutral-200">
        <div className="max-w-[1360px] mx-auto px-5 h-13 py-2.5 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 bg-neutral-900 text-white flex items-center justify-center rounded-[3px] font-mono text-xs font-semibold tracking-tighter">
              ML
            </div>
            <div className="flex items-baseline gap-2.5">
              <h1 className="text-sm font-semibold tracking-tight text-neutral-900">
                AutoML Workbench
              </h1>
              <span className="hidden sm:inline text-xs text-neutral-400">|</span>
              <span className="hidden sm:inline text-xs text-neutral-500">
                Tabular Modeling &amp; Evaluation Console
              </span>
            </div>
          </div>

          {datasetSession && (
            <div className="hidden md:flex items-center gap-3 text-xs font-mono text-neutral-600">
              <div className="flex items-center gap-1.5 px-2.5 py-1 bg-neutral-50 border border-neutral-200 rounded-[3px]">
                <span className="w-1.5 h-1.5 bg-emerald-600 inline-block" />
                <span>
                  {datasetSession.train_filename}
                  {datasetSession.test_filename ? ` + ${datasetSession.test_filename}` : ""}
                </span>
              </div>
              {config.targetColumns.length > 0 && (
                <div className="px-2.5 py-1 bg-neutral-50 border border-neutral-200 rounded-[3px] text-neutral-800">
                  target: <span className="font-semibold text-sky-800">{config.targetColumns.join(", ")}</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Sharp Underlined Navigation Tabs */}
        <nav className="border-t border-neutral-200 bg-neutral-50/70">
          <div className="max-w-[1360px] mx-auto px-5 flex items-center gap-1 overflow-x-auto">
            {STEPS.map((st) => {
              const Icon = st.icon;
              const enabled = canReachStep(st.id);
              const active = step === st.id;
              const done = step > st.id && enabled;
              return (
                <button
                  key={st.id}
                  type="button"
                  disabled={!enabled}
                  onClick={() => enabled && setStep(st.id)}
                  className={`inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium whitespace-nowrap border-b-2 transition-colors ${
                    active
                      ? "border-neutral-900 text-neutral-900 bg-white font-semibold"
                      : done
                      ? "border-transparent text-emerald-800 hover:text-neutral-900 hover:bg-white/60"
                      : enabled
                      ? "border-transparent text-neutral-600 hover:text-neutral-900 hover:bg-white/60"
                      : "border-transparent text-neutral-400 cursor-not-allowed"
                  }`}
                >
                  <span className="font-mono text-[11px] text-neutral-400">
                    {done ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : st.code}
                  </span>
                  <Icon className="w-3.5 h-3.5" />
                  <span>{st.label}</span>
                </button>
              );
            })}
          </div>
        </nav>
      </header>

      {/* Main Workspace */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-5 py-6">
        {step === 1 && (
          <StepUpload
            datasetSession={datasetSession}
            onDatasetLoaded={handleDatasetLoaded}
            onContinue={() => setStep(2)}
          />
        )}

        {step === 2 && datasetSession && (
          <StepConfigure
            datasetSession={datasetSession}
            config={config}
            setConfig={setConfig}
            onContinue={() => setStep(3)}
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
              <div className="inline-flex border border-neutral-300 bg-neutral-50 rounded-[3px] overflow-hidden">
                <button
                  type="button"
                  onClick={() => setActiveViewMode("automl")}
                  className={`px-3.5 py-1.5 text-xs font-medium border-r border-neutral-300 ${
                    activeViewMode === "automl" ? "bg-neutral-900 text-white" : "text-neutral-700 hover:bg-white"
                  }`}
                >
                  AutoML Benchmark
                </button>
                <button
                  type="button"
                  onClick={() => setActiveViewMode("custom")}
                  className={`px-3.5 py-1.5 text-xs font-medium ${
                    activeViewMode === "custom" ? "bg-neutral-900 text-white" : "text-neutral-700 hover:bg-white"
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
              onBackToTrain={() => setStep(3)}
            />
          </div>
        )}
      </main>
    </div>
  );
}
