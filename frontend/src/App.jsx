import React, { useEffect, useState } from "react";
import {
  BarChart3,
  BrainCircuit,
  Check,
  Database,
  SlidersHorizontal,
  Trophy,
} from "lucide-react";
import { fetchModels } from "./api";
import StepConfigure from "./components/StepConfigure";
import StepResults from "./components/StepResults";
import StepTrain from "./components/StepTrain";
import StepUpload from "./components/StepUpload";

const STEPS = [
  { id: 1, label: "Upload Dataset(s)", icon: Database },
  { id: 2, label: "Output & Features", icon: SlidersHorizontal },
  { id: 3, label: "Model Studio", icon: BrainCircuit },
  { id: 4, label: "Results & Visuals", icon: Trophy },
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
    <div className="min-h-screen bg-white text-slate-900 flex flex-col">
      {/* Crisp White Top Bar */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-indigo-600 text-white flex items-center justify-center shadow-sm">
              <BarChart3 className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900 leading-none">
                AutoML Studio
              </h1>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Custom Parameters · Best Model Finder · Visual Analytics
              </p>
            </div>
          </div>

          {datasetSession && (
            <div className="hidden md:flex items-center gap-2 text-xs">
              <span className="px-2.5 py-1 rounded-full bg-slate-100 text-slate-700 font-medium border border-slate-200">
                {datasetSession.train_filename}
                {datasetSession.test_filename ? ` + ${datasetSession.test_filename}` : ""}
              </span>
              {config.targetColumns.length > 0 && (
                <span className="px-2.5 py-1 rounded-full bg-indigo-50 text-indigo-700 font-medium border border-indigo-200">
                  Target: {config.targetColumns.join(", ")}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Stepper Bar */}
        <div className="border-t border-slate-100 bg-slate-50/60">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2.5 flex items-center gap-2 overflow-x-auto">
            {STEPS.map((st, idx) => {
              const Icon = st.icon;
              const enabled = canReachStep(st.id);
              const active = step === st.id;
              const done = step > st.id && enabled;
              return (
                <React.Fragment key={st.id}>
                  <button
                    type="button"
                    disabled={!enabled}
                    onClick={() => enabled && setStep(st.id)}
                    className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap transition-all ${
                      active
                        ? "bg-white text-indigo-700 border border-indigo-200 shadow-sm"
                        : done
                        ? "text-emerald-700 bg-emerald-50/60 border border-emerald-200/70 hover:bg-emerald-50"
                        : enabled
                        ? "text-slate-600 hover:bg-white hover:text-slate-900 border border-transparent"
                        : "text-slate-400 cursor-not-allowed border border-transparent"
                    }`}
                  >
                    <span
                      className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-bold ${
                        active
                          ? "bg-indigo-600 text-white"
                          : done
                          ? "bg-emerald-600 text-white"
                          : "bg-slate-200 text-slate-600"
                      }`}
                    >
                      {done ? <Check className="w-3 h-3" /> : st.id}
                    </span>
                    <Icon className="w-3.5 h-3.5" />
                    <span>{st.label}</span>
                  </button>
                  {idx < STEPS.length - 1 && <div className="w-4 h-px bg-slate-200 shrink-0" />}
                </React.Fragment>
              );
            })}
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-7">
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
          <div className="space-y-4">
            {automlResult && customResult && (
              <div className="inline-flex p-1 rounded-xl bg-slate-100 border border-slate-200">
                <button
                  type="button"
                  onClick={() => setActiveViewMode("automl")}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold ${
                    activeViewMode === "automl" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"
                  }`}
                >
                  AutoML Leaderboard Results
                </button>
                <button
                  type="button"
                  onClick={() => setActiveViewMode("custom")}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold ${
                    activeViewMode === "custom" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"
                  }`}
                >
                  Custom Model Result ({customResult.model_name})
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

