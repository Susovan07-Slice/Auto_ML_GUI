import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Award,
  Check,
  CheckCircle2,
  Copy,
  Download,
  FileSpreadsheet,
  Loader2,
  Play,
  Sliders,
  Terminal,
  Trophy,
} from "lucide-react";
import {
  getDownloadModelUrl,
  getDownloadPredictionsUrl,
  getJobStatus,
  predictSingleRow,
  startDeepAutoTune,
} from "../api";
import {
  ConfusionMatrixCard,
  HorizontalBarCard,
  MiniHistogramCard,
  PcaDecisionBoundaryCard,
  RegressionScatterCard,
  RocCurveCard,
} from "./Charts";

function MetricCard({ label, value, highlight = false }) {
  return (
    <div
      className={`rounded-[4px] border p-3.5 shadow-[0_1px_2px_rgba(0,0,0,0.04)] ${
        highlight
          ? "bg-amber-50/80 border-amber-500"
          : "bg-[#fcfbf8] border-stone-300"
      }`}
    >
      <div className="text-[10px] font-semibold uppercase tracking-wider text-stone-500">{label}</div>
      <div className={`text-lg font-bold font-mono mt-1 ${highlight ? "text-amber-800" : "text-[#2c1e14]"}`}>
        {value === null || value === undefined ? "—" : value}
      </div>
    </div>
  );
}

export default function StepResults({
  datasetSession,
  config,
  automlResult,
  customResult,
  activeViewMode,
  onAutoTuneComplete,
  onBackToTrain,
}) {
  const isAutoML = activeViewMode === "automl" && automlResult;
  const [selectedModelId, setSelectedModelId] = useState(null);

  // Deep Auto-Tune state
  const [tuneTopK, setTuneTopK] = useState(3);
  const [tuneMinScore, setTuneMinScore] = useState(config.problemType === "classification" ? 0.6 : 0.2);
  const [tuneRounds, setTuneRounds] = useState(3);
  const [tuneRunning, setTuneRunning] = useState(false);
  const [tuneJob, setTuneJob] = useState(null);
  const [tuneError, setTuneError] = useState("");
  const [copiedParams, setCopiedParams] = useState(false);
  const pollRef = useRef(null);

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  useEffect(() => {
    setTuneMinScore(config.problemType === "classification" ? 0.6 : 0.2);
  }, [config.problemType]);

  useEffect(() => {
    if (isAutoML && automlResult?.best_model_id) {
      setSelectedModelId(automlResult.best_model_id);
    }
  }, [isAutoML, automlResult?.best_model_id]);

  const activeModel = useMemo(() => {
    if (isAutoML) {
      return (
        automlResult.leaderboard.find((m) => m.model_id === selectedModelId) ||
        automlResult.leaderboard[0]
      );
    }
    return customResult;
  }, [isAutoML, automlResult, selectedModelId, customResult]);

  // Live Predictor state
  const [predInputs, setPredInputs] = useState({});
  const [predLoading, setPredLoading] = useState(false);
  const [predOutput, setPredOutput] = useState(null);
  const [predError, setPredError] = useState("");

  useEffect(() => {
    const firstRow = datasetSession?.train_info?.preview?.[0] || {};
    const init = {};
    for (const col of config.featureColumns) {
      init[col] = firstRow[col] !== null && firstRow[col] !== undefined ? String(firstRow[col]) : "";
    }
    setPredInputs(init);
    setPredOutput(null);
    setPredError("");
  }, [activeModel?.run_id, config.featureColumns.join(",")]);

  if (!activeModel) {
    return (
      <div className="bg-[#fcfbf8] border border-stone-200 rounded-[4px] p-10 text-center text-xs text-stone-500">
        No training results yet. Run AutoML or Custom Training first.
      </div>
    );
  }

  const problemType = activeModel.problem_type || config.problemType;
  const m = activeModel.metrics || {};
  const evalSourceLabel =
    (isAutoML ? automlResult.eval_source : activeModel.eval_source) === "uploaded_test_dataset"
      ? "Evaluated on Uploaded Test Dataset"
      : (isAutoML ? automlResult.eval_source : activeModel.eval_source) ===
        "train_validation_split_plus_unlabeled_test_inference"
      ? "Evaluated on Validation Split (Predictions CSV includes Unlabeled Test Dataset)"
      : "Evaluated on Holdout Test Split";

  const handleRunDeepAutoTune = async () => {
    if (!datasetSession?.dataset_id) return;
    setTuneError("");
    setTuneRunning(true);

    const candidates = isAutoML
      ? automlResult.leaderboard
          .filter((r) => r.model_id !== "VotingEnsemble")
          .map((r) => ({
            model_id: r.model_id,
            primary_score: r.primary_score,
            cv_score: r.metrics?.cv_score,
            best_params: r.best_params,
          }))
      : [
          {
            model_id: activeModel.model_id,
            primary_score: activeModel.primary_score,
            cv_score: activeModel.metrics?.cv_score,
            best_params: activeModel.best_params,
          },
        ];

    setTuneJob({
      status: "running",
      completed: 0,
      total: isAutoML ? Math.min(tuneTopK, candidates.length) : 1,
      current_model: "Initializing iterative auto-tuning...",
    });

    try {
      const { job_id } = await startDeepAutoTune({
        dataset_id: datasetSession.dataset_id,
        feature_columns: config.featureColumns,
        target_columns: config.targetColumns,
        problem_type: problemType,
        column_types: config.columnTypes,
        num_imputer: config.numImputer,
        cat_imputer: config.catImputer,
        scaler: config.scaler,
        test_size: config.testSize,
        candidate_models: candidates,
        top_k: isAutoML ? tuneTopK : 1,
        min_good_score: tuneMinScore,
        max_rounds: tuneRounds,
        cv_folds: 5,
        include_ensemble: Boolean(isAutoML),
      });

      pollRef.current = setInterval(async () => {
        try {
          const st = await getJobStatus(job_id);
          setTuneJob(st);
          if (st.status === "completed") {
            clearInterval(pollRef.current);
            setTuneRunning(false);
            if (onAutoTuneComplete) onAutoTuneComplete(st.result);
            if (st.result?.best_model_id) setSelectedModelId(st.result.best_model_id);
          } else if (st.status === "failed") {
            clearInterval(pollRef.current);
            setTuneRunning(false);
            setTuneError(st.error || "Auto-tuning failed.");
          }
        } catch (err) {
          clearInterval(pollRef.current);
          setTuneRunning(false);
          setTuneError(err.message);
        }
      }, 700);
    } catch (err) {
      setTuneRunning(false);
      setTuneError(err.message);
    }
  };

  const handleCopyParams = () => {
    const json = JSON.stringify(activeModel.best_params || {}, null, 2);
    navigator.clipboard?.writeText(json);
    setCopiedParams(true);
    setTimeout(() => setCopiedParams(false), 1800);
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    if (!activeModel.run_id) return;
    setPredLoading(true);
    setPredError("");
    try {
      const formatted = {};
      for (const col of config.featureColumns) {
        const raw = predInputs[col];
        const colMeta = datasetSession?.train_info?.columns?.find((c) => c.name === col);
        const effType = config.columnTypes[col] || colMeta?.inferred_type;
        if (raw === "" || raw === undefined) {
          formatted[col] = null;
        } else if (effType === "numerical") {
          const num = Number(raw);
          formatted[col] = Number.isNaN(num) ? raw : num;
        } else {
          formatted[col] = raw;
        }
      }
      const res = await predictSingleRow(activeModel.run_id, formatted);
      setPredOutput(res);
    } catch (err) {
      setPredError(err.message);
    } finally {
      setPredLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Header Summary Bar */}
      <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div
              className={`w-10 h-10 rounded-[3px] flex items-center justify-center shrink-0 border ${
                isAutoML
                  ? "bg-amber-50 text-amber-700 border-amber-300"
                  : "bg-[#ece4d7] text-stone-700 border-stone-200"
              }`}
            >
              {isAutoML ? <Trophy className="w-5 h-5" /> : <Award className="w-5 h-5" />}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="px-2 py-0.5 rounded-[2px] text-[10px] font-mono font-semibold uppercase bg-amber-50 text-amber-800 border border-amber-300">
                  {isAutoML
                    ? activeModel.model_id === automlResult.best_model_id
                      ? "#1 Best Model"
                      : `Rank #${activeModel.rank}`
                    : "Custom Run"}
                </span>
                <span className="text-xs text-stone-500">{evalSourceLabel}</span>
              </div>
              <h2 className="text-lg font-bold text-[#2c1e14] mt-1">{activeModel.model_name}</h2>
              <p className="text-xs text-stone-500 mt-0.5 font-mono">
                target: <strong className="text-stone-700">{config.targetColumns.join(", ")}</strong> ·{" "}
                {config.featureColumns.length} features · {activeModel.train_time_sec}s
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {activeModel.run_id && (
              <>
                <a
                  href={getDownloadModelUrl(activeModel.run_id)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-[3px] bg-[#4a3423] text-white text-xs font-semibold hover:bg-[#382618] transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export Model (.joblib)
                </a>
                <a
                  href={getDownloadPredictionsUrl(activeModel.run_id)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-[3px] bg-[#fcfbf8] border border-stone-300 text-stone-700 text-xs font-semibold hover:bg-[#f3ede2] transition-colors"
                >
                  <FileSpreadsheet className="w-3.5 h-3.5" />
                  Predictions (.csv)
                </a>
              </>
            )}
            <button
              type="button"
              onClick={onBackToTrain}
              className="px-3.5 py-2 rounded-[3px] bg-[#ece4d7] border border-stone-200 text-stone-700 text-xs font-semibold hover:bg-stone-200 transition-colors"
            >
              ← Back to Training
            </button>
          </div>
        </div>
      </div>

      {/* Iterative Auto-Tuning Control Bar */}
      {activeModel.model_id !== "VotingEnsemble" || isAutoML ? (
        <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-4 space-y-3">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-[3px] bg-amber-50 border border-amber-300 text-amber-800 flex items-center justify-center shrink-0">
                <Sliders className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#2c1e14]">
                  Iterative Parameter Auto-Tuning
                </h3>
                <p className="text-xs text-stone-600 mt-0.5">
                  {isAutoML
                    ? "Results look good? Automatically tune the top performing models across multiple neighborhood zoom rounds until optimal parameters converge."
                    : `Automatically run multi-round neighborhood search around ${activeModel.model_name} to find its optimal parameter set.`}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 shrink-0 text-xs">
              {isAutoML && (
                <>
                  <label className="inline-flex items-center gap-1.5 text-stone-700 font-medium">
                    Top
                    <select
                      value={tuneTopK}
                      onChange={(e) => setTuneTopK(Number(e.target.value))}
                      className="px-2 py-1 rounded-[2px] border border-stone-300 bg-[#f6f1e8] font-mono text-xs"
                    >
                      <option value={1}>1</option>
                      <option value={2}>2</option>
                      <option value={3}>3</option>
                      <option value={5}>5</option>
                    </select>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-stone-700 font-medium">
                    Min Score
                    <input
                      type="number"
                      step="0.05"
                      min="-1"
                      max="1"
                      value={tuneMinScore}
                      onChange={(e) => setTuneMinScore(parseFloat(e.target.value) || 0)}
                      className="w-16 px-2 py-1 rounded-[2px] border border-stone-300 bg-[#f6f1e8] font-mono text-xs"
                    />
                  </label>
                </>
              )}
              <label className="inline-flex items-center gap-1.5 text-stone-700 font-medium">
                Rounds
                <select
                  value={tuneRounds}
                  onChange={(e) => setTuneRounds(Number(e.target.value))}
                  className="px-2 py-1 rounded-[2px] border border-stone-300 bg-[#f6f1e8] font-mono text-xs"
                >
                  <option value={2}>2</option>
                  <option value={3}>3</option>
                </select>
              </label>
              <button
                type="button"
                disabled={tuneRunning}
                onClick={handleRunDeepAutoTune}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-[3px] bg-amber-700 text-white text-xs font-semibold hover:bg-amber-800 disabled:opacity-50 transition-colors"
              >
                {tuneRunning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                {tuneRunning ? "Auto-Tuning..." : isAutoML ? "Auto-Tune Top Models" : "Auto-Tune Parameters"}
              </button>
            </div>
          </div>

          {tuneRunning && tuneJob && (
            <div className="pt-2 border-t border-stone-200 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-stone-700">
                <span>{tuneJob.current_model}</span>
                <span>
                  {tuneJob.completed} / {tuneJob.total}
                </span>
              </div>
              <div className="w-full h-1.5 bg-[#f3ede2] rounded-[2px] overflow-hidden">
                <div
                  className="h-full bg-amber-700 transition-all duration-300"
                  style={{ width: `${Math.round((tuneJob.completed / Math.max(tuneJob.total, 1)) * 100)}%` }}
                />
              </div>
            </div>
          )}

          {tuneError && (
            <div className="px-3 py-2 rounded-[3px] bg-rose-50 border border-rose-300 text-xs text-rose-800">
              {tuneError}
            </div>
          )}
        </div>
      ) : null}

      {/* AutoML Leaderboard */}
      {isAutoML && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
          <div className="xl:col-span-2 bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5">
            <div className="flex items-center justify-between pb-3 mb-3 border-b border-stone-200">
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#2c1e14]">
                  Benchmark Leaderboard
                </h3>
                <p className="text-xs text-stone-500 mt-0.5">Select any row to inspect detailed metrics and plots</p>
              </div>
              <span className="text-xs font-mono text-stone-500">
                {automlResult.leaderboard.length} models
              </span>
            </div>

            <div className="overflow-x-auto border border-stone-200 rounded-[3px]">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="bg-[#f3ede2] border-b border-stone-200">
                  <tr>
                    <th className="px-3 py-2 font-semibold text-stone-700">Rank</th>
                    <th className="px-3 py-2 font-semibold text-stone-700">Model</th>
                    {problemType === "classification" ? (
                      <>
                        <th className="px-3 py-2 font-semibold text-stone-700">Accuracy</th>
                        <th className="px-3 py-2 font-semibold text-stone-700">F1 (W)</th>
                        <th className="px-3 py-2 font-semibold text-stone-700">ROC-AUC</th>
                      </>
                    ) : (
                      <>
                        <th className="px-3 py-2 font-semibold text-stone-700">R²</th>
                        <th className="px-3 py-2 font-semibold text-stone-700">Adj. R²</th>
                        <th className="px-3 py-2 font-semibold text-stone-700">RMSE</th>
                        <th className="px-3 py-2 font-semibold text-stone-700">MAE</th>
                      </>
                    )}
                    <th className="px-3 py-2 font-semibold text-stone-700">CV Score</th>
                    <th className="px-3 py-2 font-semibold text-stone-700">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-200/80">
                  {automlResult.leaderboard.map((row) => {
                    const isSelected = row.model_id === activeModel.model_id;
                    const isBest = row.rank === 1;
                    return (
                      <tr
                        key={row.model_id}
                        onClick={() => setSelectedModelId(row.model_id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? "bg-amber-50/80" : "hover:bg-[#f3ede2]"
                        }`}
                      >
                        <td className="px-3 py-2 font-mono font-semibold">
                          {isBest ? (
                            <span className="px-1.5 py-0.5 rounded-[2px] bg-amber-100 text-amber-900 text-[10px]">
                              #1 BEST
                            </span>
                          ) : (
                            `#${row.rank}`
                          )}
                        </td>
                        <td className="px-3 py-2 font-semibold text-[#2c1e14]">{row.model_name}</td>
                        {problemType === "classification" ? (
                          <>
                            <td className="px-3 py-2 font-mono font-semibold text-amber-800">{row.metrics.accuracy}</td>
                            <td className="px-3 py-2 font-mono text-stone-700">{row.metrics.f1_weighted}</td>
                            <td className="px-3 py-2 font-mono text-stone-700">{row.metrics.roc_auc ?? "—"}</td>
                          </>
                        ) : (
                          <>
                            <td className="px-3 py-2 font-mono font-semibold text-amber-800">{row.metrics.r2}</td>
                            <td className="px-3 py-2 font-mono text-stone-700">{row.metrics.adjusted_r2 ?? "—"}</td>
                            <td className="px-3 py-2 font-mono text-stone-700">{row.metrics.rmse}</td>
                            <td className="px-3 py-2 font-mono text-stone-700">{row.metrics.mae}</td>
                          </>
                        )}
                        <td className="px-3 py-2 font-mono text-stone-600">{row.metrics.cv_score ?? "—"}</td>
                        <td className="px-3 py-2 font-mono text-stone-500">{row.train_time_sec}s</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <HorizontalBarCard
            title="Score Comparison"
            subtitle={problemType === "classification" ? "Test Accuracy by model" : "Test R² Score by model"}
            items={automlResult.leaderboard.map((r) => ({
              label: r.model_id === "VotingEnsemble" ? "Voting Ensemble" : r.model_name,
              value: Math.max(0, Number(r.primary_score) || 0),
            }))}
            labelKey="label"
            valueKey="value"
            valueFormatter={(v) => v.toFixed(4)}
            color="#5c3d28"
          />
        </div>
      )}

      {/* Metrics KPI Row */}
      {problemType === "classification" ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <MetricCard label="Accuracy" value={m.accuracy} highlight />
          <MetricCard label="F1 (Weighted)" value={m.f1_weighted} />
          <MetricCard label="Precision" value={m.precision_weighted} />
          <MetricCard label="Recall" value={m.recall_weighted} />
          <MetricCard label="ROC-AUC" value={m.roc_auc} />
          <MetricCard label="CV Score" value={m.cv_score} />
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <MetricCard label="R² Score" value={m.r2} highlight />
          <MetricCard label="Adjusted R²" value={m.adjusted_r2} />
          <MetricCard label="RMSE" value={m.rmse} />
          <MetricCard label="MAE" value={m.mae} />
          <MetricCard label="MAPE (%)" value={m.mape !== null ? `${m.mape}%` : "—"} />
          <MetricCard label="CV Score" value={m.cv_score} />
        </div>
      )}

      {/* Hyperparameters + GridSearch / Auto-Tune Convergence */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-4">
          <div className="flex items-center justify-between gap-2 mb-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-700">
              Selected / Optimal Hyperparameters
            </h3>
            {Object.keys(activeModel.best_params || {}).length > 0 && (
              <button
                type="button"
                onClick={handleCopyParams}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-[2px] border border-stone-300 bg-[#f6f1e8] text-[11px] font-medium text-stone-700 hover:border-[#4a3423]"
              >
                {copiedParams ? <Check className="w-3 h-3 text-amber-700" /> : <Copy className="w-3 h-3" />}
                {copiedParams ? "Copied JSON" : "Copy JSON"}
              </button>
            )}
          </div>
          {Object.keys(activeModel.best_params || {}).length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(activeModel.best_params).map(([k, v]) => (
                <div
                  key={k}
                  className="px-2.5 py-1 rounded-[2px] bg-[#f3ede2] border border-stone-200 text-xs font-mono"
                >
                  <span className="text-stone-500">{k}:</span>{" "}
                  <span className="font-semibold text-amber-800">{String(v)}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-stone-500">Default estimator hyperparameters used.</p>
          )}
        </div>

        {activeModel.tuning_report && (
          <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-700">
                Parameter Auto-Tuning Convergence
              </h3>
              <div className="flex items-center gap-2 text-[11px] font-mono">
                <span className="px-2 py-0.5 rounded-[2px] bg-amber-50 border border-amber-300 text-amber-900 font-semibold">
                  {activeModel.tuning_report.initial_test_score} → {activeModel.tuning_report.final_test_score} (
                  {activeModel.tuning_report.test_delta >= 0 ? "+" : ""}
                  {activeModel.tuning_report.test_delta})
                </span>
                <span className="px-2 py-0.5 rounded-[2px] bg-[#f3ede2] border border-stone-300 text-stone-700">
                  {activeModel.tuning_report.rounds_run} rounds ·{" "}
                  {activeModel.tuning_report.converged ? "Converged" : "Complete"}
                </span>
              </div>
            </div>

            <div className="max-h-48 overflow-y-auto border border-stone-200 rounded-[3px]">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="bg-[#f3ede2] border-b border-stone-200">
                  <tr>
                    <th className="px-3 py-1.5 font-semibold text-stone-700">Stage</th>
                    <th className="px-3 py-1.5 font-semibold text-stone-700">CV</th>
                    <th className="px-3 py-1.5 font-semibold text-stone-700">Tested</th>
                    <th className="px-3 py-1.5 font-semibold text-stone-700">Best Round Parameters</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-200/80">
                  {activeModel.tuning_report.round_history.map((rh) => (
                    <tr key={rh.round}>
                      <td className="px-3 py-1.5 font-medium text-[#2c1e14] whitespace-nowrap">
                        R{rh.round}: {rh.stage}
                      </td>
                      <td className="px-3 py-1.5 font-mono font-semibold text-amber-800">{rh.cv_score}</td>
                      <td className="px-3 py-1.5 font-mono text-stone-600">{rh.combinations_tested}</td>
                      <td className="px-3 py-1.5 font-mono text-[11px] text-stone-600">
                        {Object.entries(rh.best_params || {})
                          .map(([k, v]) => `${k}=${v}`)
                          .join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {activeModel.grid_results?.length > 0 && (
          <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-700 mb-3">
              Top GridSearchCV Combinations
            </h3>
            <div className="max-h-44 overflow-y-auto border border-stone-200 rounded-[3px]">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="bg-[#f3ede2] border-b border-stone-200">
                  <tr>
                    <th className="px-3 py-1.5 font-semibold text-stone-600">Mean CV</th>
                    <th className="px-3 py-1.5 font-semibold text-stone-600">Std</th>
                    <th className="px-3 py-1.5 font-semibold text-stone-600">Parameters</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-200/80">
                  {activeModel.grid_results.map((g, idx) => (
                    <tr key={idx}>
                      <td className="px-3 py-1.5 font-mono font-semibold text-amber-800">{g.mean_score}</td>
                      <td className="px-3 py-1.5 font-mono text-stone-500">±{g.std_score}</td>
                      <td className="px-3 py-1.5 font-mono text-[11px] text-stone-600">
                        {Object.entries(g.params)
                          .map(([k, v]) => `${k}=${v}`)
                          .join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Visualizations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {problemType === "classification" ? (
          <>
            <ConfusionMatrixCard confusionMatrix={activeModel.confusion_matrix} />
            <RocCurveCard rocCurve={activeModel.roc_curve} />
            <PcaDecisionBoundaryCard boundary={activeModel.pca_boundary} />
            <HorizontalBarCard
              title="Feature Importance"
              subtitle="Normalized feature weights"
              items={activeModel.feature_importance}
              labelKey="feature"
              valueKey="importance"
              valueFormatter={(v) => `${(v * 100).toFixed(1)}%`}
              color="#b45309"
            />
          </>
        ) : (
          <>
            <RegressionScatterCard points={activeModel.actual_vs_predicted} />
            <MiniHistogramCard
              title="Residual Error Distribution (Actual - Predicted)"
              bins={activeModel.residual_histogram}
              barColor="#b45309"
            />
            <HorizontalBarCard
              title="Feature Importance"
              subtitle="Normalized feature weights"
              items={activeModel.feature_importance}
              labelKey="feature"
              valueKey="importance"
              valueFormatter={(v) => `${(v * 100).toFixed(1)}%`}
              color="#b45309"
            />
          </>
        )}
      </div>

      {/* Classification Report */}
      {problemType === "classification" && activeModel.classification_report?.length > 0 && (
        <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-700 mb-3">
            Classification Report
          </h3>
          <div className="overflow-x-auto border border-stone-200 rounded-[3px]">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-[#f3ede2] border-b border-stone-200">
                <tr>
                  <th className="px-3 py-2 font-semibold text-stone-700">Class / Average</th>
                  <th className="px-3 py-2 font-semibold text-stone-700">Precision</th>
                  <th className="px-3 py-2 font-semibold text-stone-700">Recall</th>
                  <th className="px-3 py-2 font-semibold text-stone-700">F1 Score</th>
                  <th className="px-3 py-2 font-semibold text-stone-700">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-200/80">
                {activeModel.classification_report.map((r) => (
                  <tr key={r.label} className="hover:bg-[#f3ede2]">
                    <td className="px-3 py-2 font-semibold text-stone-700">{r.label}</td>
                    <td className="px-3 py-2 font-mono text-stone-700">{r.precision}</td>
                    <td className="px-3 py-2 font-mono text-stone-700">{r.recall}</td>
                    <td className="px-3 py-2 font-mono text-amber-800 font-semibold">{r.f1_score}</td>
                    <td className="px-3 py-2 font-mono text-stone-500">{r.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Single-Row Inference Console */}
      {activeModel.run_id && (
        <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5 space-y-4">
          <div className="flex items-center gap-2 pb-2 border-b border-stone-200">
            <Terminal className="w-4 h-4 text-stone-700" />
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#2c1e14]">
                Live Inference Console
              </h3>
              <p className="text-xs text-stone-500">
                Run single-row prediction using {activeModel.model_name}.
              </p>
            </div>
          </div>

          <form onSubmit={handlePredict} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
              {config.featureColumns.map((col) => (
                <div key={col}>
                  <label className="block text-[11px] font-semibold font-mono text-stone-700 mb-1 truncate" title={col}>
                    {col}
                  </label>
                  <input
                    type="text"
                    value={predInputs[col] ?? ""}
                    onChange={(e) => setPredInputs((prev) => ({ ...prev, [col]: e.target.value }))}
                    className="w-full px-2.5 py-1.5 rounded-[3px] border border-stone-300 text-xs font-mono focus:outline-none focus:border-[#4a3423]"
                  />
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <button
                type="submit"
                disabled={predLoading}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-[3px] bg-[#4a3423] text-white text-xs font-semibold hover:bg-[#382618] transition-colors"
              >
                {predLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                Run Prediction
              </button>

              {predOutput && (
                <div className="flex flex-wrap items-center gap-3 px-3.5 py-2 rounded-[3px] bg-amber-50 border border-amber-300">
                  <CheckCircle2 className="w-4 h-4 text-amber-700" />
                  <span className="text-xs text-amber-950 font-mono">
                    output:{" "}
                    <strong className="text-sm">
                      {Array.isArray(predOutput.prediction)
                        ? predOutput.prediction.join(", ")
                        : String(predOutput.prediction)}
                    </strong>
                  </span>
                  {predOutput.probabilities && (
                    <span className="text-[11px] text-amber-800 font-mono">
                      ({predOutput.probabilities.slice(0, 3).map((p) => `${p.label}: ${(p.probability * 100).toFixed(1)}%`).join(" · ")})
                    </span>
                  )}
                </div>
              )}

              {predError && <span className="text-xs text-rose-700 font-medium">{predError}</span>}
            </div>
          </form>
        </div>
      )}

      {/* Test Predictions Table */}
      {activeModel.predictions_preview?.length > 0 && (
        <div className="bg-[#fcfbf8] border border-stone-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-700 mb-3">
            Evaluation Predictions Preview (First {activeModel.predictions_preview.length} rows)
          </h3>
          <div className="overflow-x-auto border border-stone-200 rounded-[3px] max-h-80">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-[#f3ede2] border-b border-stone-200 sticky top-0">
                <tr>
                  {Object.keys(activeModel.predictions_preview[0]).map((k) => (
                    <th key={k} className="px-3 py-2 font-semibold text-stone-700 whitespace-nowrap">
                      {k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-200/80">
                {activeModel.predictions_preview.map((row, i) => (
                  <tr key={i} className="hover:bg-[#f3ede2]">
                    {Object.entries(row).map(([k, v]) => (
                      <td
                        key={k}
                        className={`px-3 py-1.5 whitespace-nowrap font-mono ${
                          k === "predicted"
                            ? "font-semibold text-amber-800"
                            : k === "actual"
                            ? "font-semibold text-[#2c1e14]"
                            : "text-stone-600"
                        }`}
                      >
                        {v === null || v === undefined ? "—" : String(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
