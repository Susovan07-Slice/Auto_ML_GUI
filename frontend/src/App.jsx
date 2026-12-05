import React, { useEffect, useState } from "react";
import { RotateCcw } from "lucide-react";
import { fetchModels } from "./api";
import StepConfigure from "./components/StepConfigure";
import StepResults from "./components/StepResults";
import StepTrain from "./components/StepTrain";
import StepUpload from "./components/StepUpload";

const NAV_ITEMS = [
  { id: 1, label: "Datasets" },
  { id: 2, label: "Columns & EDA" },
  { id: 3, label: "Model Studio" },
  { id: 4, label: "Evaluation" },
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
      {/* Unified Single-Row Enterprise Navbar */}
      <header className="sticky top-0 z-30 bg-white border-b border-neutral-200">
        <div className="max-w-[1360px] mx-auto px-5 h-14 flex items-center justify-between gap-6">
          {/* Left: Brand + Inline Navigation */}
          <div className="flex items-center h-full min-w-0">
            <button
              type="button"
              onClick={() => setStep(1)}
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

            <div className="hidden sm:block h-5 w-px bg-neutral-200 mx-5 shrink-0" />

            <nav className="flex items-center h-full gap-1 sm:gap-2 overflow-x-auto">
              {NAV_ITEMS.map((item) => {
                const enabled = canReachStep(item.id);
                const active = step === item.id;
                const completed = step > item.id && enabled;
                return (
                  <button
                    key={item.id}
                    type="button"
                    disabled={!enabled}
                    onClick={() => enabled && setStep(item.id)}
                    className={`relative h-full inline-flex items-center gap-1.5 px-3 text-[13px] whitespace-nowrap transition-colors ${
                      active
                        ? "text-neutral-900 font-semibold"
                        : enabled
                        ? "text-neutral-500 hover:text-neutral-900 font-medium"
                        : "text-neutral-300 cursor-not-allowed font-medium"
                    }`}
                  >
                    {completed && (
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-600 shrink-0" />
                    )}
                    <span>{item.label}</span>
                    {active && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-neutral-900" />
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          {/* Right: Clean Session Context */}
          <div className="hidden md:flex items-center gap-3 shrink-0 text-xs">
            {datasetSession ? (
              <>
                <div className="flex items-center gap-2 text-neutral-600">
                  <span className="font-medium text-neutral-900 max-w-[160px] truncate" title={datasetSession.train_filename}>
                    {datasetSession.train_filename}
                    {datasetSession.test_filename ? ` + ${datasetSession.test_filename}` : ""}
                  </span>
                  <span className="text-neutral-300">·</span>
                  <span className="text-neutral-500 tabular-nums">
                    {datasetSession.train_info.rows} rows
                  </span>
                  {config.targetColumns.length > 0 && (
                    <>
                      <span className="text-neutral-300">·</span>
                      <span className="text-neutral-500">
                        Target:{" "}
                        <span className="font-medium text-sky-800">
                          {config.targetColumns.join(", ")}
                        </span>
                      </span>
                    </>
                  )}
                </div>
                {step > 1 && (
                  <button
                    type="button"
                    onClick={() => setStep(1)}
                    className="inline-flex items-center gap-1 text-xs font-medium text-neutral-500 hover:text-neutral-900 pl-2 border-l border-neutral-200 transition-colors"
                    title="Change or upload new dataset"
                  >
                    <RotateCcw className="w-3 h-3" />
                    Switch Data
                  </button>
                )}
              </>
            ) : (
              <span className="text-neutral-400">No dataset loaded</span>
            )}
          </div>
        </div>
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
