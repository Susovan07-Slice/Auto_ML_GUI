import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckSquare,
  Cpu,
  Grid,
  Loader2,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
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

  // ---------------- AutoML State ----------------
  const [selectedAutoModels, setSelectedAutoModels] = useState([]);
  const [searchMode, setSearchMode] = useState("fast");
  const [cvFolds, setCvFolds] = useState(5);
  const [autoScoring, setAutoScoring] = useState("");
  const [includeEnsemble, setIncludeEnsemble] = useState(true);
  const [autoRunning, setAutoRunning] = useState(false);
  const [jobState, setJobState] = useState(null);
  const [autoError, setAutoError] = useState("");
  const pollRef = useRef(null);

  // ---------------- Custom Model State ----------------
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
    const first = availableModels[0];
    setCustomModelId(first.id);
    setCustomParams(buildDefaultParams(first));
    const initGrid = {};
    Object.entries(first.grid_default || {}).forEach(([k, v]) => {
      initGrid[k] = Array.isArray(v) ? v.map((x) => (x === null ? "None" : Array.isArray(x) ? `(${x.join(", ")})` : String(x))).join(", ") : String(v);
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
    setJobState({ status: "running", completed: 0, total: selectedAutoModels.length, current_model: "Starting...", partial_results: [] });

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
                // Split by '), (' or match parenthesized tuples
                const matches = raw.match(/\([^)]+\)/g);
                paramGridPayload[p.name] = matches ? matches : [raw.trim()];
              } else {
                const parsed = parseGridText(raw, p);
                if (parsed.length > 0) paramGridPayload[p.name] = parsed;
              }
            }
          }
          // Preserve hidden fixed keys like probability=True or verbose=-1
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
    <div className="space-y-6">
      {/* Studio Mode Tabs */}
      <div className="bg-white border border-slate-200 rounded-2xl p-2 shadow-soft flex flex-col sm:flex-row gap-2">
        <button
          type="button"
          onClick={() => setModeTab("automl")}
          className={`flex-1 flex items-center justify-center gap-2.5 py-3 px-4 rounded-xl text-sm font-semibold transition-all ${
            modeTab === "automl"
              ? "bg-indigo-600 text-white shadow-sm"
              : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
          }`}
        >
          <Trophy className="w-4 h-4" />
          AutoML: Find Best Model
        </button>
        <button
          type="button"
          onClick={() => setModeTab("custom")}
          className={`flex-1 flex items-center justify-center gap-2.5 py-3 px-4 rounded-xl text-sm font-semibold transition-all ${
            modeTab === "custom"
              ? "bg-indigo-600 text-white shadow-sm"
              : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
          }`}
        >
          <Sliders className="w-4 h-4" />
          Custom Model &amp; My Own Parameters
        </button>
      </div>

      {/* Context bar */}
      <div className="flex flex-wrap items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-50 border border-slate-200 text-xs text-slate-600">
        <span className="font-semibold text-slate-800 capitalize">{config.problemType}</span>
        <span>·</span>
        <span>
          Output: <strong className="text-indigo-700">{config.targetColumns.join(", ")}</strong>
        </span>
        <span>·</span>
        <span>
          Features: <strong>{config.featureColumns.length}</strong> selected
        </span>
        <span>·</span>
        <span>
          Scaler: <strong className="capitalize">{config.scaler}</strong>
        </span>
      </div>

      {/* ==================== TAB A: AUTOML BEST MODEL FINDER ==================== */}
      {modeTab === "automl" && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  AutoML Best Model Benchmark ({availableModels.length} {config.problemType} models)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Automatically tunes, cross-validates, and ranks models to find the top performer for your dataset.
                </p>
              </div>
              <button
                type="button"
                disabled={autoRunning || selectedAutoModels.length === 0}
                onClick={handleRunAutoML}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-50 transition-colors shadow-sm shrink-0"
              >
                {autoRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                {autoRunning ? "Benchmarking..." : "Find Best Model"}
              </button>
            </div>

            {/* Settings Row */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">Search Mode</label>
                <div className="grid grid-cols-2 gap-1.5 p-1 bg-slate-100 rounded-xl">
                  <button
                    type="button"
                    onClick={() => setSearchMode("fast")}
                    className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1 ${
                      searchMode === "fast" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"
                    }`}
                  >
                    <Zap className="w-3 h-3 text-amber-500" /> Fast
                  </button>
                  <button
                    type="button"
                    onClick={() => setSearchMode("tuned")}
                    className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1 ${
                      searchMode === "tuned" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"
                    }`}
                  >
                    <Grid className="w-3 h-3 text-indigo-600" /> Full Grid
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">CV Folds</label>
                <select
                  value={cvFolds}
                  onChange={(e) => setCvFolds(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs bg-white text-slate-800"
                >
                  <option value={3}>3-Fold Cross-Validation</option>
                  <option value={5}>5-Fold Cross-Validation</option>
                  <option value={10}>10-Fold Cross-Validation</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">Optimize Metric</label>
                <select
                  value={autoScoring}
                  onChange={(e) => setAutoScoring(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs bg-white text-slate-800"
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
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">Voting Ensemble</label>
                <button
                  type="button"
                  onClick={() => setIncludeEnsemble((v) => !v)}
                  className={`w-full py-2 px-3 rounded-xl border text-xs font-semibold flex items-center justify-between ${
                    includeEnsemble
                      ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                      : "bg-white border-slate-200 text-slate-600"
                  }`}
                >
                  <span>Build Top-3 Ensemble</span>
                  <span>{includeEnsemble ? "ON" : "OFF"}</span>
                </button>
              </div>
            </div>

            {/* Model selection checklist */}
            <div className="pt-3 border-t border-slate-100">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-semibold text-slate-700">
                  Models Included ({selectedAutoModels.length}/{availableModels.length})
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedAutoModels(availableModels.map((m) => m.id))}
                    className="text-xs text-indigo-600 hover:underline font-medium"
                  >
                    Select All
                  </button>
                  <span className="text-slate-300">|</span>
                  <button
                    type="button"
                    onClick={() => setSelectedAutoModels([])}
                    className="text-xs text-slate-500 hover:underline font-medium"
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                {availableModels.map((m) => {
                  const checked = selectedAutoModels.includes(m.id);
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => toggleAutoModel(m.id)}
                      className={`text-left p-3 rounded-xl border transition-all flex items-start gap-2.5 ${
                        checked
                          ? "bg-indigo-50/40 border-indigo-200"
                          : "bg-white border-slate-200 opacity-65 hover:opacity-100"
                      }`}
                    >
                      <span className="mt-0.5 text-indigo-600">
                        {checked ? <CheckSquare className="w-4 h-4" /> : <Square className="w-4 h-4 text-slate-300" />}
                      </span>
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-900 truncate">{m.name}</div>
                        <div className="text-[11px] text-slate-500">{m.category}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {autoError && (
              <div className="px-4 py-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-700 font-medium">
                {autoError}
              </div>
            )}
          </div>

          {/* Live progress card while running */}
          {autoRunning && jobState && (
            <div className="bg-white border border-indigo-200 rounded-2xl p-6 shadow-card space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <Loader2 className="w-5 h-5 animate-spin text-indigo-600" />
                  <div>
                    <div className="text-sm font-semibold text-slate-900">
                      Evaluating: {jobState.current_model}
                    </div>
                    <div className="text-xs text-slate-500">
                      Completed {jobState.completed} of {jobState.total} models
                    </div>
                  </div>
                </div>
                <span className="text-sm font-mono font-bold text-indigo-600">
                  {Math.round((jobState.completed / Math.max(jobState.total, 1)) * 100)}%
                </span>
              </div>
              <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-indigo-600 rounded-full transition-all duration-300"
                  style={{ width: `${Math.round((jobState.completed / Math.max(jobState.total, 1)) * 100)}%` }}
                />
              </div>

              {jobState.partial_results?.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-2">
                  {jobState.partial_results.map((r) => (
                    <div
                      key={r.model_id}
                      className="flex items-center justify-between px-3 py-2 rounded-lg bg-slate-50 border border-slate-200 text-xs"
                    >
                      <span className="font-medium text-slate-700 truncate mr-2">{r.model_name}</span>
                      <span className="font-mono font-semibold text-indigo-700">{r.primary_score}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ==================== TAB B: CUSTOM MODEL & OWN PARAMETERS ==================== */}
      {modeTab === "custom" && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Model Selector Sidebar */}
          <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-soft space-y-4 max-h-[680px] overflow-y-auto">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-indigo-600" />
              <h3 className="text-sm font-semibold text-slate-900">Choose a Model</h3>
            </div>
            {Object.entries(groupedModels).map(([cat, models]) => (
              <div key={cat} className="space-y-1.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 px-1">
                  {cat}
                </div>
                {models.map((m) => {
                  const active = m.id === selectedModelMeta?.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => selectCustomModel(m)}
                      className={`w-full text-left px-3 py-2.5 rounded-xl border transition-all ${
                        active
                          ? "bg-indigo-600 text-white border-indigo-600 shadow-sm"
                          : "bg-white text-slate-800 border-slate-200 hover:border-indigo-300 hover:bg-slate-50"
                      }`}
                    >
                      <div className="text-xs font-semibold">{m.name}</div>
                      <div className={`text-[11px] mt-0.5 line-clamp-1 ${active ? "text-indigo-100" : "text-slate-500"}`}>
                        {m.description}
                      </div>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>

          {/* Parameter Configuration Panel */}
          {selectedModelMeta && (
            <div className="lg:col-span-2 bg-white border border-slate-200 rounded-2xl p-6 shadow-soft space-y-5">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-100">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-semibold text-slate-900">{selectedModelMeta.name}</h2>
                    <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-600">
                      {selectedModelMeta.category}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-0.5">{selectedModelMeta.description}</p>
                </div>

                <div className="inline-flex p-1 rounded-xl bg-slate-100 border border-slate-200 self-start">
                  <button
                    type="button"
                    onClick={() => setTuningMode("single")}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                      tuningMode === "single" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"
                    }`}
                  >
                    Single Param Set
                  </button>
                  <button
                    type="button"
                    onClick={() => setTuningMode("grid")}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                      tuningMode === "grid" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"
                    }`}
                  >
                    Custom GridSearchCV
                  </button>
                </div>
              </div>

              {tuningMode === "single" ? (
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-700">
                      Hyperparameters ({selectedModelMeta.params.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => setCustomParams(buildDefaultParams(selectedModelMeta))}
                      className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-indigo-600 font-medium"
                    >
                      <RotateCcw className="w-3 h-3" /> Reset Defaults
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    {selectedModelMeta.params.map((p) => {
                      const val = customParams[p.name] ?? p.default;
                      return (
                        <div key={p.name} className="p-4 rounded-xl bg-slate-50/70 border border-slate-200 space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <label className="text-xs font-semibold text-slate-800">{p.label}</label>
                            <span className="text-[11px] font-mono text-indigo-700 bg-indigo-50 px-2 py-0.5 rounded">
                              {val === null ? "None" : String(val)}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-500">{p.description}</p>

                          {(p.type === "select" || p.type === "select_tuple") && (
                            <select
                              value={String(val)}
                              onChange={(e) => {
                                const raw = e.target.value;
                                const parsed = typeof p.default === "number" ? Number(raw) : raw;
                                setCustomParams((prev) => ({ ...prev, [p.name]: parsed }));
                              }}
                              className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-xs text-slate-800"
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
                              className={`w-full py-2 px-3 rounded-lg border text-xs font-semibold ${
                                val
                                  ? "bg-indigo-600 text-white border-indigo-600"
                                  : "bg-white text-slate-700 border-slate-200"
                              }`}
                            >
                              {val ? "True (Enabled)" : "False (Disabled)"}
                            </button>
                          )}

                          {(p.type === "int" || p.type === "float") && (
                            <div className="flex items-center gap-3">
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
                                className="flex-1 accent-indigo-600"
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
                                    [p.name]: p.type === "int" ? parseInt(e.target.value, 10) || p.min : parseFloat(e.target.value) || p.min,
                                  }))
                                }
                                className="w-20 px-2 py-1 rounded-lg border border-slate-200 bg-white text-xs font-mono"
                              />
                            </div>
                          )}

                          {p.type === "int_nullable" && (
                            <div className="space-y-2">
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => setCustomParams((prev) => ({ ...prev, [p.name]: null }))}
                                  className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${
                                    val === null
                                      ? "bg-indigo-600 text-white border-indigo-600"
                                      : "bg-white text-slate-600 border-slate-200"
                                  }`}
                                >
                                  Unlimited (None)
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setCustomParams((prev) => ({ ...prev, [p.name]: val ?? 10 }))}
                                  className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${
                                    val !== null
                                      ? "bg-indigo-600 text-white border-indigo-600"
                                      : "bg-white text-slate-600 border-slate-200"
                                  }`}
                                >
                                  Custom Depth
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
                                  className="w-full px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-mono"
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
                    <span className="text-xs text-slate-600">
                      Enter comma-separated values per parameter for <strong className="text-slate-900">GridSearchCV</strong>, or edit raw JSON.
                    </span>
                    <button
                      type="button"
                      onClick={() => setRawJsonMode((v) => !v)}
                      className="px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                    >
                      {rawJsonMode ? "Switch to Form Inputs" : "Edit Raw JSON Grid"}
                    </button>
                  </div>

                  {rawJsonMode ? (
                    <textarea
                      rows={10}
                      value={rawJsonText}
                      onChange={(e) => setRawJsonText(e.target.value)}
                      className="w-full p-3.5 rounded-xl border border-slate-200 font-mono text-xs bg-slate-50 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                    />
                  ) : (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                      {selectedModelMeta.params.map((p) => (
                        <div key={p.name} className="p-3.5 rounded-xl bg-slate-50/70 border border-slate-200 space-y-1.5">
                          <label className="block text-xs font-semibold text-slate-800">{p.label}</label>
                          <input
                            type="text"
                            value={gridInputs[p.name] ?? ""}
                            placeholder={`e.g. ${p.default === null ? "None" : p.default}`}
                            onChange={(e) =>
                              setGridInputs((prev) => ({ ...prev, [p.name]: e.target.value }))
                            }
                            className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-xs font-mono focus:outline-none focus:border-indigo-500"
                          />
                          <p className="text-[10px] text-slate-500">
                            {p.options ? `Options: ${p.options.join(", ")}` : p.description}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="flex items-center gap-3 pt-1">
                    <label className="text-xs font-semibold text-slate-700">CV Folds:</label>
                    <select
                      value={cvFolds}
                      onChange={(e) => setCvFolds(Number(e.target.value))}
                      className="px-3 py-1.5 rounded-lg border border-slate-200 text-xs bg-white"
                    >
                      <option value={3}>3-Fold</option>
                      <option value={5}>5-Fold</option>
                      <option value={10}>10-Fold</option>
                    </select>
                  </div>
                </div>
              )}

              {customError && (
                <div className="px-4 py-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-700 font-medium">
                  {customError}
                </div>
              )}

              <div className="pt-3 border-t border-slate-100 flex justify-end">
                <button
                  type="button"
                  disabled={customRunning}
                  onClick={handleRunCustom}
                  className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-50 transition-colors shadow-sm"
                >
                  {customRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                  {tuningMode === "grid" ? "Run Custom GridSearchCV" : "Train with My Parameters"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

