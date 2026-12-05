import React, { useEffect, useState } from "react";
import { fetchModels } from "./api";
import StepConfigure from "./components/StepConfigure";
import StepResults from "./components/StepResults";
import StepTrain from "./components/StepTrain";
import StepUpload from "./components/StepUpload";

const NAV_ITEMS = [
  { id: 1, label: "Datasets" },
  { id: 2, label: "Features" },
  { id: 3, label: "Models" },
  { id: 4, label: "Results" },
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
      {/* Clean 3-Zone SaaS Header */}
      <header className="sticky top-0 z-30 bg-white border-b border-neutral-200">
        <div className="max-w-[1360px] mx-auto px-6 h-16 grid grid-cols-3 items-center">
          {/* Left: Brand */}
          <div className="flex items-center justify-start">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="text-[15px] font-semibold tracking-tight text-neutral-900 hover:text-sky-800 transition-colors focus:outline-none"
            >
              AutoML
            </button>
          </div>

          {/* Center: Plain Text Nav Links */}
          <nav className="flex items-center justify-center gap-7">
            {NAV_ITEMS.map((item) => {
              const enabled = canReachStep(item.id);
              const active = step === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  disabled={!enabled}
                  onClick={() => enabled && setStep(item.id)}
                  className={`text-[13px] whitespace-nowrap transition-colors focus:outline-none ${
                    active
                      ? "text-neutral-900 font-semibold"
                      : enabled
                      ? "text-neutral-500 hover:text-neutral-900 font-medium"
                      : "text-neutral-300 cursor-not-allowed font-medium"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Right: Dataset Switcher Button */}
          <div className="flex items-center justify-end">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="px-3.5 py-1.5 rounded-[3px] border border-neutral-300 bg-white text-xs font-medium text-neutral-800 hover:border-neutral-900 hover:bg-neutral-50 transition-colors max-w-[200px] truncate"
              title={datasetSession ? `Active: ${datasetSession.train_filename}` : "Upload a dataset"}
            >
              {datasetSession ? `Switch Dataset (${datasetSession.train_filename})` : "Upload Dataset"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-6">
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
