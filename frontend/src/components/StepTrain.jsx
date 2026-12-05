import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckSquare,
  Cpu,
  Grid,
  Loader2,
  Play,
  RotateCcw,
  Sliders,
  Square,
  Trophy,
  Zap,
} from "lucide-react";
import { getJobStatus, startAutoML, trainCustomModel } from "../api";

function buildDefaultParams(modelMeta) {
  const out = {};
  if (!modelMeta) return out;
  for (const p of modelMeta.params || []) {
    out[p.name] = p.default;
  }
  return out;
}

function parseGridText(rawText, paramMeta) {
  const tokens = rawText
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s !== "");
  if (tokens.length === 0) return [];
  return tokens.map((tok) => {
    if (tok.toLowerCase() === "none" || tok.toLowerCase() === "null") return null;
    if (tok.toLowerCase() === "true") return true;
    if (tok.toLowerCase() === "false") return false;
    if (paramMeta?.type === "int" || paramMeta?.type === "int_nullable") {
      const n = parseInt(tok, 10);
      return Number.isNaN(n) ? tok : n;
    }
    if (paramMeta?.type === "float") {
      const f = parseFloat(tok);
      return Number.isNaN(f) ? tok : f;
    }
    if (paramMeta?.type === "select" && typeof paramMeta.default === "number") {
      const n = Number(tok);
      return Number.isNaN(n) ? tok : n;
    }
    return tok;
  });
}

export default function StepTrain({
  datasetSession,
  config,
  modelCatalog,
  onAutoMLComplete,
  onCustomTrainComplete,
}) {
  const [modeTab, setModeTab] = useState("automl"); // "automl" | "custom"
  const availableModels = useMemo(
    () => (config.problemType === "classification" ? modelCatalog.classification : modelCatalog.regression) || [],
    [config.problemType, modelCatalog]
  );

  // AutoML State
  const [selectedAutoModels, setSelectedAutoModels] = useState([]);
  const [searchMode, setSearchMode] = useState("fast");
  const [cvFolds, setCvFolds] = useState(5);
  const [autoScoring, setAutoScoring] = useState("");
  const [includeEnsemble, setIncludeEnsemble] = useState(true);
  const [autoRefineTop, setAutoRefineTop] = useState(true);
  const [refineTopK, setRefineTopK] = useState(3);
  const [minGoodScore, setMinGoodScore] = useState(0.6);
  const [maxTuneRounds, setMaxTuneRounds] = useState(3);
  const [autoRunning, setAutoRunning] = useState(false);
  const [jobState, setJobState] = useState(null);
  const [autoError, setAutoError] = useState("");
  const pollRef = useRef(null);

  // Custom Model State
  const [customModelId, setCustomModelId] = useState("");
  const [tuningMode, setTuningMode] = useState("single"); // "single" | "grid"
  const [customParams, setCustomParams] = useState({});
  const [gridInputs, setGridInputs] = useState({});
  const [rawJsonMode, setRawJsonMode] = useState(false);
  const [rawJsonText, setRawJsonText] = useState("{}");
  const [customRunning, setCustomRunning] = useState(false);
  const [customError, setCustomError] = useState("");

  useEffect(() => {
    if (availableModels.length === 0) return;
    setSelectedAutoModels(availableModels.map((m) => m.id));
    setAutoScoring(config.problemType === "classification" ? "accuracy" : "r2");
    setMinGoodScore(config.problemType === "classification" ? 0.6 : 0.2);
    const first = availableModels[0];
    setCustomModelId(first.id);
    setCustomParams(buildDefaultParams(first));
    const initGrid = {};
    Object.entries(first.grid_default || {}).forEach(([k, v]) => {
      initGrid[k] = Array.isArray(v)
        ? v.map((x) => (x === null ? "None" : Array.isArray(x) ? `(${x.join(", ")})` : String(x))).join(", ")
        : String(v);
    });
    setGridInputs(initGrid);
    setRawJsonText(JSON.stringify(first.grid_default || {}, null, 2));
  }, [config.problemType, availableModels]);

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const selectedModelMeta = useMemo(
    () => availableModels.find((m) => m.id === customModelId) || availableModels[0],
    [availableModels, customModelId]
  );

  const selectCustomModel = (model) => {
    setCustomModelId(model.id);
    setCustomParams(buildDefaultParams(model));
    const initGrid = {};
    Object.entries(model.grid_default || {}).forEach(([k, v]) => {
      initGrid[k] = Array.isArray(v)
        ? v.map((x) => (x === null ? "None" : Array.isArray(x) ? `(${x.join(", ")})` : String(x))).join(", ")
        : String(v);
    });
    setGridInputs(initGrid);
    setRawJsonText(JSON.stringify(model.grid_default || {}, null, 2));
    setCustomError("");
  };

  const toggleAutoModel = (id) => {
    setSelectedAutoModels((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleRunAutoML = async () => {
    if (selectedAutoModels.length === 0) {
      setAutoError("Please select at least one model to benchmark.");
      return;
    }
    setAutoError("");
    setAutoRunning(true);
    setJobState({
      status: "running",
      completed: 0,
      total: selectedAutoModels.length,
      current_model: "Starting...",
      partial_results: [],
    });

    try {
      const { job_id } = await startAutoML({
        dataset_id: datasetSession.dataset_id,
        feature_columns: config.featureColumns,
        target_columns: config.targetColumns,
        problem_type: config.problemType,
        column_types: config.columnTypes,
        num_imputer: config.numImputer,
        cat_imputer: config.catImputer,
        scaler: config.scaler,
        test_size: config.testSize,
        model_ids: selectedAutoModels,
        search_mode: searchMode,
        cv_folds: cvFolds,
        scoring: autoScoring || null,
        include_ensemble: includeEnsemble,
        auto_refine_top: autoRefineTop,
        refine_top_k: refineTopK,
        min_good_score: minGoodScore,
        max_tune_rounds: maxTuneRounds,
      });

      pollRef.current = setInterval(async () => {
        try {
          const status = await getJobStatus(job_id);
          setJobState(status);
          if (status.status === "completed") {
            clearInterval(pollRef.current);
            setAutoRunning(false);
            onAutoMLComplete(status.result);
          } else if (status.status === "failed") {
            clearInterval(pollRef.current);
            setAutoRunning(false);
            setAutoError(status.error || "AutoML job failed.");
          }
        } catch (err) {
          clearInterval(pollRef.current);
          setAutoRunning(false);
          setAutoError(err.message);
        }
      }, 700);
    } catch (err) {
      setAutoRunning(false);
      setAutoError(err.message);
    }
  };

  const handleRunCustom = async () => {
    if (!selectedModelMeta) return;
    setCustomError("");
    setCustomRunning(true);

    try {
      let paramGridPayload = {};
      if (tuningMode === "grid") {
        if (rawJsonMode) {
          paramGridPayload = JSON.parse(rawJsonText);
        } else {
          for (const p of selectedModelMeta.params || []) {
            const raw = gridInputs[p.name];
            if (raw && raw.trim() !== "") {
              if (p.type === "select_tuple") {
                const matches = raw.match(/\([^)]+\)/g);
                paramGridPayload[p.name] = matches ? matches : [raw.trim()];
              } else {
                const parsed = parseGridText(raw, p);
                if (parsed.length > 0) paramGridPayload[p.name] = parsed;
              }
            }
          }
          Object.entries(selectedModelMeta.grid_default || {}).forEach(([k, v]) => {
            if (!(k in paramGridPayload) && ["probability", "verbose", "eval_metric"].includes(k)) {
              paramGridPayload[k] = v;
            }
          });
        }
      }

      const result = await trainCustomModel({
        dataset_id: datasetSession.dataset_id,
        feature_columns: config.featureColumns,
        target_columns: config.targetColumns,
        problem_type: config.problemType,
        column_types: config.columnTypes,
        num_imputer: config.numImputer,
        cat_imputer: config.catImputer,
        scaler: config.scaler,
        test_size: config.testSize,
        model_id: selectedModelMeta.id,
        tuning_mode: tuningMode,
        params: customParams,
        param_grid: paramGridPayload,
        cv_folds: cvFolds,
        scoring: autoScoring || null,
      });

      onCustomTrainComplete(result);
    } catch (err) {
      setCustomError(err.message);
    } finally {
      setCustomRunning(false);
    }
  };

  const groupedModels = useMemo(() => {
    const groups = {};
    for (const m of availableModels) {
      if (!groups[m.category]) groups[m.category] = [];
      groups[m.category].push(m);
    }
    return groups;
  }, [availableModels]);

  return (
    <div className="space-y-5">
      {/* Mode Switcher + Context */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 border-b border-stone-200">
        <div className="inline-flex border border-stone-300 rounded-[3px] overflow-hidden bg-[#f3ede2] self-start">
          <button
            type="button"
            onClick={() => setModeTab("automl")}
            className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold border-r border-stone-300 transition-colors ${
              modeTab === "automl"
                ? "bg-[#4a3423] text-white"
                : "text-stone-700 hover:bg-[#fcfbf8]"
            }`}
          >
            <Trophy className="w-3.5 h-3.5" />
            AutoML: Find Best Model
          </button>
          <button
            type="button"
            onClick={() => setModeTab("custom")}
            className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold transition-colors ${
              modeTab === "custom"
                ? "bg-[#4a3423] text-white"
                : "text-stone-700 hover:bg-[#fcfbf8]"
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            Custom Model &amp; Parameters
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-stone-600">
          <span className="px-2 py-1 bg-[#f3ede2] border border-stone-200 rounded-[2px] capitalize">
            {config.problemType}
          </span>
          <span className="px-2 py-1 bg-[#f3ede2] border border-stone-200 rounded-[2px]">
            target: <strong className="text-amber-800">{config.targetColumns.join(", ")}</strong>
          </span>
          <span className="px-2 py-1 bg-[#f3ede2] border border-stone-200 rounded-[2px]">
            features: <strong>{config.featureColumns.length}</strong>
          </span>
          <span className="px-2 py-1 bg-[#f3ede2] border border-stone-200 rounded-[2px]">
            scaler: <strong>{config.scaler}</strong>
          </span>
        </div>
      </div>

      {/* ==================== TAB A: AUTOML BEST MODEL FINDER ==================== */}
      {modeTab === "automl" && (
        <div className="space-y-5">
          <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-stone-200">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#2c1e14]">
                  AutoML Benchmark ({availableModels.length} {config.problemType} estimators)
                </h2>
                <p className="text-xs text-stone-500 mt-0.5">
                  Tunes, cross-validates, and ranks candidate models on your dataset.
                </p>
              </div>
              <button
                type="button"
                disabled={autoRunning || selectedAutoModels.length === 0}
                onClick={handleRunAutoML}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-[3px] bg-amber-700 text-white text-xs font-semibold hover:bg-amber-800 disabled:opacity-45 transition-colors shrink-0"
              >
                {autoRunning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                {autoRunning ? "Benchmarking..." : "Run AutoML Benchmark"}
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div>
                <label className="block text-xs font-semibold text-stone-700 mb-1.5">Search Mode</label>
                <div className="grid grid-cols-2 border border-stone-300 rounded-[3px] overflow-hidden bg-[#f3ede2]">
                  <button
                    type="button"
                    onClick={() => setSearchMode("fast")}
                    className={`py-1.5 px-2 text-xs font-semibold flex items-center justify-center gap-1 border-r border-stone-300 ${
                      searchMode === "fast" ? "bg-[#4a3423] text-white" : "text-stone-700 hover:bg-[#fcfbf8]"
                    }`}
                  >
                    <Zap className="w-3 h-3" /> Fast
                  </button>
                  <button
                    type="button"
                    onClick={() => setSearchMode("tuned")}
                    className={`py-1.5 px-2 text-xs font-semibold flex items-center justify-center gap-1 ${
                      searchMode === "tuned" ? "bg-[#4a3423] text-white" : "text-stone-700 hover:bg-[#fcfbf8]"
                    }`}
                  >
                    <Grid className="w-3 h-3" /> Full Grid
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-stone-700 mb-1.5">CV Folds</label>
                <select
                  value={cvFolds}
                  onChange={(e) => setCvFolds(Number(e.target.value))}
                  className="w-full px-3 py-1.5 rounded-[3px] border border-stone-300 text-xs bg-[#fcfbf8] text-stone-700"
                >
                  <option value={3}>3-Fold CV</option>
                  <option value={5}>5-Fold CV</option>
                  <option value={10}>10-Fold CV</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-stone-700 mb-1.5">Primary Metric</label>
                <select
                  value={autoScoring}
                  onChange={(e) => setAutoScoring(e.target.value)}
                  className="w-full px-3 py-1.5 rounded-[3px] border border-stone-300 text-xs bg-[#fcfbf8] text-stone-700"
                >
                  {config.problemType === "classification" ? (
                    <>
                      <option value="accuracy">Accuracy</option>
                      <option value="f1_weighted">F1 Score (Weighted)</option>
                      <option value="roc_auc_ovr_weighted">ROC-AUC (Weighted)</option>
                    </>
                  ) : (
                    <>
                      <option value="r2">R² Score</option>
                      <option value="neg_root_mean_squared_error">RMSE (Lowest)</option>
                      <option value="neg_mean_absolute_error">MAE (Lowest)</option>
                    </>
                  )}
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-stone-700 mb-1.5">Voting Ensemble</label>
                <button
                  type="button"
                  onClick={() => setIncludeEnsemble((v) => !v)}
                  className={`w-full py-1.5 px-3 rounded-[3px] border text-xs font-semibold flex items-center justify-between ${
                    includeEnsemble
                      ? "bg-amber-50 border-amber-700 text-amber-900"
                      : "bg-[#fcfbf8] border-stone-300 text-stone-600"
                  }`}
                >
                  <span>Top-3 Ensemble</span>
                  <span className="font-mono">{includeEnsemble ? "ON" : "OFF"}</span>
                </button>
              </div>
            </div>

            {/* Stage 2: Iterative Auto-Tune Top Good Models */}
            <div className="p-3.5 rounded-[3px] bg-[#f3ede2]/75 border border-stone-300 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
              <div className="flex items-start sm:items-center gap-3">
                <button
                  type="button"
                  onClick={() => setAutoRefineTop((v) => !v)}
                  className={`px-3 py-1.5 rounded-[3px] border text-xs font-semibold shrink-0 transition-colors ${
                    autoRefineTop
                      ? "bg-[#4a3423] text-amber-50 border-[#4a3423]"
                      : "bg-[#fcfbf8] text-stone-700 border-stone-300"
                  }`}
                >
                  Auto-Tune Top Models: {autoRefineTop ? "ON" : "OFF"}
                </button>
                <div className="text-xs text-stone-700">
                  <strong className="text-[#2c1e14]">Stage 2 Iterative Refinement:</strong> When models achieve good initial results, automatically zoom in around winning parameters across multiple rounds to find the optimal parameter set.
                </div>
              </div>

              {autoRefineTop && (
                <div className="flex flex-wrap items-center gap-3 shrink-0 text-xs">
                  <label className="inline-flex items-center gap-1.5 text-stone-700 font-medium">
                    Top
                    <select
                      value={refineTopK}
                      onChange={(e) => setRefineTopK(Number(e.target.value))}
                      className="px-2 py-1 rounded-[2px] border border-stone-300 bg-[#fcfbf8] font-mono text-xs"
                    >
                      <option value={1}>1</option>
                      <option value={2}>2</option>
                      <option value={3}>3</option>
                      <option value={5}>5</option>
                    </select>
                    models
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-stone-700 font-medium">
                    Min score
                    <input
                      type="number"
                      step="0.05"
                      min="-1"
                      max="1"
                      value={minGoodScore}
                      onChange={(e) => setMinGoodScore(parseFloat(e.target.value) || 0)}
                      className="w-16 px-2 py-1 rounded-[2px] border border-stone-300 bg-[#fcfbf8] font-mono text-xs"
                    />
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-stone-700 font-medium">
                    Rounds
                    <select
                      value={maxTuneRounds}
                      onChange={(e) => setMaxTuneRounds(Number(e.target.value))}
                      className="px-2 py-1 rounded-[2px] border border-stone-300 bg-[#fcfbf8] font-mono text-xs"
                    >
                      <option value={2}>2</option>
                      <option value={3}>3</option>
                    </select>
                  </label>
                </div>
              )}
            </div>

            <div className="pt-3 border-t border-stone-200">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-semibold text-stone-700">
                  Candidate Models ({selectedAutoModels.length}/{availableModels.length})
                </span>
                <div className="flex gap-2 text-xs">
                  <button
                    type="button"
                    onClick={() => setSelectedAutoModels(availableModels.map((m) => m.id))}
                    className="text-amber-800 hover:underline font-medium"
                  >
                    Select All
                  </button>
                  <span className="text-stone-300">|</span>
                  <button
                    type="button"
                    onClick={() => setSelectedAutoModels([])}
                    className="text-stone-500 hover:underline font-medium"
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                {availableModels.map((m) => {
                  const checked = selectedAutoModels.includes(m.id);
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => toggleAutoModel(m.id)}
                      className={`text-left p-2.5 rounded-[3px] border transition-colors flex items-start gap-2.5 ${
                        checked
                          ? "bg-[#f3ede2] border-stone-400"
                          : "bg-[#fcfbf8] border-stone-200 opacity-60 hover:opacity-100"
                      }`}
                    >
                      <span className="mt-0.5 text-amber-700">
                        {checked ? <CheckSquare className="w-4 h-4" /> : <Square className="w-4 h-4 text-stone-300" />}
                      </span>
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-[#2c1e14] truncate">{m.name}</div>
                        <div className="text-[11px] text-stone-500 font-mono">{m.category}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {autoError && (
              <div className="px-3.5 py-2.5 rounded-[3px] bg-rose-50 border border-rose-300 text-xs text-rose-800 font-medium">
                {autoError}
              </div>
            )}
          </div>

          {/* Live Execution Progress */}
          {autoRunning && jobState && (
            <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <Loader2 className="w-4 h-4 animate-spin text-amber-700" />
                  <div>
                    <div className="text-xs font-semibold text-[#2c1e14] font-mono">
                      Evaluating: {jobState.current_model}
                    </div>
                    <div className="text-xs text-stone-500 font-mono">
                      {jobState.completed} / {jobState.total} models complete
                    </div>
                  </div>
                </div>
                <span className="text-xs font-mono font-semibold text-amber-800">
                  {Math.round((jobState.completed / Math.max(jobState.total, 1)) * 100)}%
                </span>
              </div>
              <div className="w-full h-2 bg-[#ece4d7] rounded-[2px] overflow-hidden">
                <div
                  className="h-full bg-amber-700 transition-all duration-300"
                  style={{ width: `${Math.round((jobState.completed / Math.max(jobState.total, 1)) * 100)}%` }}
                />
              </div>

              {jobState.partial_results?.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-2">
                  {jobState.partial_results.map((r) => (
                    <div
                      key={r.model_id}
                      className="flex items-center justify-between px-3 py-1.5 rounded-[3px] bg-[#f3ede2] border border-stone-200 text-xs"
                    >
                      <span className="font-medium text-stone-700 truncate mr-2">{r.model_name}</span>
                      <span className="font-mono font-semibold text-amber-800">{r.primary_score}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ==================== TAB B: CUSTOM MODEL & PARAMETERS ==================== */}
      {modeTab === "custom" && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-4 space-y-4 max-h-[680px] overflow-y-auto">
            <div className="flex items-center gap-2 pb-2 border-b border-stone-200">
              <Cpu className="w-4 h-4 text-stone-700" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#2c1e14]">
                Estimator Catalog
              </h3>
            </div>
            {Object.entries(groupedModels).map(([cat, models]) => (
              <div key={cat} className="space-y-1">
                <div className="text-[10px] font-mono font-semibold uppercase tracking-wider text-stone-400 px-1 pt-1">
                  {cat}
                </div>
                {models.map((m) => {
                  const active = m.id === selectedModelMeta?.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => selectCustomModel(m)}
                      className={`w-full text-left px-3 py-2 rounded-[3px] border transition-colors ${
                        active
                          ? "bg-[#4a3423] text-white border-[#4a3423]"
                          : "bg-[#fcfbf8] text-stone-700 border-stone-200 hover:border-stone-400 hover:bg-[#f3ede2]"
                      }`}
                    >
                      <div className="text-xs font-semibold">{m.name}</div>
                      <div className={`text-[11px] mt-0.5 line-clamp-1 ${active ? "text-stone-300" : "text-stone-500"}`}>
                        {m.description}
                      </div>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>

          {selectedModelMeta && (
            <div className="lg:col-span-2 bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5 space-y-5">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-stone-200">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-sm font-semibold text-[#2c1e14]">{selectedModelMeta.name}</h2>
                    <span className="px-2 py-0.5 rounded-[2px] text-[10px] font-mono bg-[#ece4d7] text-stone-700 border border-stone-200">
                      {selectedModelMeta.category}
                    </span>
                  </div>
                  <p className="text-xs text-stone-500 mt-0.5">{selectedModelMeta.description}</p>
                </div>

                <div className="inline-flex border border-stone-300 rounded-[3px] overflow-hidden bg-[#f3ede2] self-start">
                  <button
                    type="button"
                    onClick={() => setTuningMode("single")}
                    className={`px-3 py-1.5 text-xs font-semibold border-r border-stone-300 ${
                      tuningMode === "single" ? "bg-[#4a3423] text-white" : "text-stone-700 hover:bg-[#fcfbf8]"
                    }`}
                  >
                    Single Parameter Set
                  </button>
                  <button
                    type="button"
                    onClick={() => setTuningMode("grid")}
                    className={`px-3 py-1.5 text-xs font-semibold ${
                      tuningMode === "grid" ? "bg-[#4a3423] text-white" : "text-stone-700 hover:bg-[#fcfbf8]"
                    }`}
                  >
                    Custom GridSearchCV
                  </button>
                </div>
              </div>

              {tuningMode === "single" ? (
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-stone-700">
                      Hyperparameters ({selectedModelMeta.params.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => setCustomParams(buildDefaultParams(selectedModelMeta))}
                      className="inline-flex items-center gap-1 text-xs text-stone-600 hover:text-[#2c1e14] font-medium"
                    >
                      <RotateCcw className="w-3 h-3" /> Reset Defaults
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                    {selectedModelMeta.params.map((p) => {
                      const val = customParams[p.name] ?? p.default;
                      return (
                        <div key={p.name} className="p-3.5 rounded-[3px] bg-[#f3ede2] border border-stone-200 space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <label className="text-xs font-semibold text-stone-700">{p.label}</label>
                            <span className="text-[11px] font-mono text-amber-800 bg-[#fcfbf8] border border-stone-200 px-1.5 py-0.5 rounded-[2px]">
                              {val === null ? "None" : String(val)}
                            </span>
                          </div>
                          <p className="text-[11px] text-stone-500">{p.description}</p>

                          {(p.type === "select" || p.type === "select_tuple") && (
                            <select
                              value={String(val)}
                              onChange={(e) => {
                                const raw = e.target.value;
                                const parsed = typeof p.default === "number" ? Number(raw) : raw;
                                setCustomParams((prev) => ({ ...prev, [p.name]: parsed }));
                              }}
                              className="w-full px-2.5 py-1.5 rounded-[3px] border border-stone-300 bg-[#fcfbf8] text-xs text-stone-700"
                            >
                              {p.options.map((opt) => (
                                <option key={String(opt)} value={String(opt)}>
                                  {String(opt)}
                                </option>
                              ))}
                            </select>
                          )}

                          {p.type === "bool" && (
                            <button
                              type="button"
                              onClick={() => setCustomParams((prev) => ({ ...prev, [p.name]: !val }))}
                              className={`w-full py-1.5 px-3 rounded-[3px] border text-xs font-semibold ${
                                val
                                  ? "bg-[#4a3423] text-white border-[#4a3423]"
                                  : "bg-[#fcfbf8] text-stone-700 border-stone-300"
                              }`}
                            >
                              {val ? "True" : "False"}
                            </button>
                          )}

                          {(p.type === "int" || p.type === "float") && (
                            <div className="flex items-center gap-2.5">
                              <input
                                type="range"
                                min={p.min}
                                max={p.max}
                                step={p.step}
                                value={Number(val)}
                                onChange={(e) =>
                                  setCustomParams((prev) => ({
                                    ...prev,
                                    [p.name]: p.type === "int" ? parseInt(e.target.value, 10) : parseFloat(e.target.value),
                                  }))
                                }
                                className="flex-1"
                              />
                              <input
                                type="number"
                                min={p.min}
                                max={p.max}
                                step={p.step}
                                value={Number(val)}
                                onChange={(e) =>
                                  setCustomParams((prev) => ({
                                    ...prev,
                                    [p.name]:
                                      p.type === "int"
                                        ? parseInt(e.target.value, 10) || p.min
                                        : parseFloat(e.target.value) || p.min,
                                  }))
                                }
                                className="w-20 px-2 py-1 rounded-[3px] border border-stone-300 bg-[#fcfbf8] text-xs font-mono"
                              />
                            </div>
                          )}

                          {p.type === "int_nullable" && (
                            <div className="space-y-2">
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => setCustomParams((prev) => ({ ...prev, [p.name]: null }))}
                                  className={`px-2 py-1 rounded-[2px] text-[11px] font-semibold border ${
                                    val === null
                                      ? "bg-[#4a3423] text-white border-[#4a3423]"
                                      : "bg-[#fcfbf8] text-stone-600 border-stone-300"
                                  }`}
                                >
                                  None (Unlimited)
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setCustomParams((prev) => ({ ...prev, [p.name]: val ?? 10 }))}
                                  className={`px-2 py-1 rounded-[2px] text-[11px] font-semibold border ${
                                    val !== null
                                      ? "bg-[#4a3423] text-white border-[#4a3423]"
                                      : "bg-[#fcfbf8] text-stone-600 border-stone-300"
                                  }`}
                                >
                                  Set Depth
                                </button>
                              </div>
                              {val !== null && (
                                <input
                                  type="number"
                                  min={p.min}
                                  max={p.max}
                                  value={Number(val)}
                                  onChange={(e) =>
                                    setCustomParams((prev) => ({
                                      ...prev,
                                      [p.name]: parseInt(e.target.value, 10) || 1,
                                    }))
                                  }
                                  className="w-full px-2.5 py-1 rounded-[3px] border border-stone-300 bg-[#fcfbf8] text-xs font-mono"
                                />
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs text-stone-600">
                      Enter comma-separated values per parameter for <strong className="text-[#2c1e14]">GridSearchCV</strong>, or edit raw JSON.
                    </span>
                    <button
                      type="button"
                      onClick={() => setRawJsonMode((v) => !v)}
                      className="px-3 py-1 rounded-[3px] border border-stone-300 text-xs font-semibold text-stone-700 hover:bg-[#f3ede2]"
                    >
                      {rawJsonMode ? "Form Inputs" : "Raw JSON Grid"}
                    </button>
                  </div>

                  {rawJsonMode ? (
                    <textarea
                      rows={10}
                      value={rawJsonText}
                      onChange={(e) => setRawJsonText(e.target.value)}
                      className="w-full p-3 rounded-[3px] border border-stone-300 font-mono text-xs bg-[#f3ede2] focus:bg-[#fcfbf8] focus:outline-none focus:border-[#4a3423]"
                    />
                  ) : (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                      {selectedModelMeta.params.map((p) => (
                        <div key={p.name} className="p-3.5 rounded-[3px] bg-[#f3ede2] border border-stone-200 space-y-1.5">
                          <label className="block text-xs font-semibold text-stone-700">{p.label}</label>
                          <input
                            type="text"
                            value={gridInputs[p.name] ?? ""}
                            placeholder={`e.g. ${p.default === null ? "None" : p.default}`}
                            onChange={(e) =>
                              setGridInputs((prev) => ({ ...prev, [p.name]: e.target.value }))
                            }
                            className="w-full px-2.5 py-1.5 rounded-[3px] border border-stone-300 bg-[#fcfbf8] text-xs font-mono focus:outline-none focus:border-[#4a3423]"
                          />
                          <p className="text-[10px] text-stone-500">
                            {p.options ? `Options: ${p.options.join(", ")}` : p.description}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="flex items-center gap-3 pt-1">
                    <label className="text-xs font-semibold text-stone-700">CV Folds:</label>
                    <select
                      value={cvFolds}
                      onChange={(e) => setCvFolds(Number(e.target.value))}
                      className="px-3 py-1.5 rounded-[3px] border border-stone-300 text-xs bg-[#fcfbf8]"
                    >
                      <option value={3}>3-Fold</option>
                      <option value={5}>5-Fold</option>
                      <option value={10}>10-Fold</option>
                    </select>
                  </div>
                </div>
              )}

              {customError && (
                <div className="px-3.5 py-2.5 rounded-[3px] bg-rose-50 border border-rose-300 text-xs text-rose-800 font-medium">
                  {customError}
                </div>
              )}

              <div className="pt-3 border-t border-stone-200 flex justify-end">
                <button
                  type="button"
                  disabled={customRunning}
                  onClick={handleRunCustom}
                  className="inline-flex items-center gap-2 px-5 py-2 rounded-[3px] bg-amber-700 text-white text-xs font-semibold hover:bg-amber-800 disabled:opacity-45 transition-colors"
                >
                  {customRunning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                  {tuningMode === "grid" ? "Run Custom GridSearchCV" : "Train with Custom Parameters"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
