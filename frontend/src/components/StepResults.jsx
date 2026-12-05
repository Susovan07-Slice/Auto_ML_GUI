import React, { useEffect, useMemo, useState } from "react";
import {
  Award,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Loader2,
  Play,
  Sparkles,
  Trophy,
} from "lucide-react";
import {
  getDownloadModelUrl,
  getDownloadPredictionsUrl,
  predictSingleRow,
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
      className={`rounded-xl border p-4 ${
        highlight
          ? "bg-indigo-50/60 border-indigo-200"
          : "bg-white border-slate-200 shadow-soft"
      }`}
    >
      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{label}</div>
      <div className={`text-xl font-bold font-mono mt-1 ${highlight ? "text-indigo-700" : "text-slate-900"}`}>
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
  activeViewMode, // "automl" | "custom"
  onBackToTrain,
}) {
  const isAutoML = activeViewMode === "automl" && automlResult;
  const [selectedModelId, setSelectedModelId] = useState(null);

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
      <div className="bg-white border border-slate-200 rounded-2xl p-10 text-center text-sm text-slate-500">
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
      ? "Evaluated on Validation Split (Predictions CSV includes your Unlabeled Test Dataset)"
      : "Evaluated on Holdout Test Split";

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
    <div className="space-y-6">
      {/* Top Spotlight Banner */}
      <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-card">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-start gap-4">
            <div
              className={`w-12 h-12 rounded-2xl flex items-center justify-center shrink-0 ${
                isAutoML ? "bg-emerald-50 text-emerald-600 border border-emerald-200" : "bg-indigo-50 text-indigo-600 border border-indigo-200"
              }`}
            >
              {isAutoML ? <Trophy className="w-6 h-6" /> : <Award className="w-6 h-6" />}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                  {isAutoML
                    ? activeModel.model_id === automlResult.best_model_id
                      ? "#1 Best Model Found"
                      : `Rank #${activeModel.rank} Selected`
                    : "Custom Trained Model"}
                </span>
                <span className="text-xs text-slate-500">{evalSourceLabel}</span>
              </div>
              <h2 className="text-xl font-bold text-slate-900 mt-1">{activeModel.model_name}</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Target: <strong className="text-slate-700">{config.targetColumns.join(", ")}</strong> ·{" "}
                {config.featureColumns.length} features · Train time:{" "}
                <span className="font-mono">{activeModel.train_time_sec}s</span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {activeModel.run_id && (
              <>
                <a
                  href={getDownloadModelUrl(activeModel.run_id)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700 transition-colors shadow-sm"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Model (.joblib)
                </a>
                <a
                  href={getDownloadPredictionsUrl(activeModel.run_id)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white border border-slate-200 text-slate-700 text-xs font-semibold hover:bg-slate-50 transition-colors"
                >
                  <FileSpreadsheet className="w-3.5 h-3.5" />
                  Predictions (.csv)
                </a>
              </>
            )}
            <button
              type="button"
              onClick={onBackToTrain}
              className="px-4 py-2 rounded-xl bg-slate-100 text-slate-700 text-xs font-semibold hover:bg-slate-200 transition-colors"
            >
              ← Tune / Try Another
            </button>
          </div>
        </div>
      </div>

      {/* AutoML Leaderboard & Comparison Chart */}
      {isAutoML && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
          <div className="xl:col-span-2 bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-base font-semibold text-slate-900">AutoML Leaderboard</h3>
                <p className="text-xs text-slate-500">Click any row to inspect its detailed metrics and charts below</p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {automlResult.leaderboard.length} models ranked
              </span>
            </div>

            <div className="overflow-x-auto border border-slate-200 rounded-xl">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold text-slate-600">Rank</th>
                    <th className="px-3 py-2.5 font-semibold text-slate-600">Model</th>
                    {problemType === "classification" ? (
                      <>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">Accuracy</th>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">F1 (W)</th>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">ROC-AUC</th>
                      </>
                    ) : (
                      <>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">R²</th>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">Adj. R²</th>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">RMSE</th>
                        <th className="px-3 py-2.5 font-semibold text-slate-600">MAE</th>
                      </>
                    )}
                    <th className="px-3 py-2.5 font-semibold text-slate-600">CV Score</th>
                    <th className="px-3 py-2.5 font-semibold text-slate-600">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {automlResult.leaderboard.map((row) => {
                    const isSelected = row.model_id === activeModel.model_id;
                    const isBest = row.rank === 1;
                    return (
                      <tr
                        key={row.model_id}
                        onClick={() => setSelectedModelId(row.model_id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? "bg-indigo-50/70" : "hover:bg-slate-50"
                        }`}
                      >
                        <td className="px-3 py-2.5 font-mono font-semibold">
                          {isBest ? (
                            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 text-[11px]">
                              #1 Best
                            </span>
                          ) : (
                            `#${row.rank}`
                          )}
                        </td>
                        <td className="px-3 py-2.5 font-semibold text-slate-900">{row.model_name}</td>
                        {problemType === "classification" ? (
                          <>
                            <td className="px-3 py-2.5 font-mono font-semibold text-indigo-700">{row.metrics.accuracy}</td>
                            <td className="px-3 py-2.5 font-mono text-slate-700">{row.metrics.f1_weighted}</td>
                            <td className="px-3 py-2.5 font-mono text-slate-700">{row.metrics.roc_auc ?? "—"}</td>
                          </>
                        ) : (
                          <>
                            <td className="px-3 py-2.5 font-mono font-semibold text-indigo-700">{row.metrics.r2}</td>
                            <td className="px-3 py-2.5 font-mono text-slate-700">{row.metrics.adjusted_r2 ?? "—"}</td>
                            <td className="px-3 py-2.5 font-mono text-slate-700">{row.metrics.rmse}</td>
                            <td className="px-3 py-2.5 font-mono text-slate-700">{row.metrics.mae}</td>
                          </>
                        )}
                        <td className="px-3 py-2.5 font-mono text-slate-600">{row.metrics.cv_score ?? "—"}</td>
                        <td className="px-3 py-2.5 font-mono text-slate-500">{row.train_time_sec}s</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <HorizontalBarCard
            title="Model Score Comparison"
            subtitle={problemType === "classification" ? "Test Accuracy by model" : "Test R² Score by model"}
            items={automlResult.leaderboard.map((r) => ({
              label: r.model_id === "VotingEnsemble" ? "Voting Ensemble" : r.model_name,
              value: Math.max(0, Number(r.primary_score) || 0),
            }))}
            labelKey="label"
            valueKey="value"
            valueFormatter={(v) => v.toFixed(4)}
            color="#10b981"
          />
        </div>
      )}

      {/* Metrics KPI Row */}
      {problemType === "classification" ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3.5">
          <MetricCard label="Accuracy" value={m.accuracy} highlight />
          <MetricCard label="F1 (Weighted)" value={m.f1_weighted} />
          <MetricCard label="Precision" value={m.precision_weighted} />
          <MetricCard label="Recall" value={m.recall_weighted} />
          <MetricCard label="ROC-AUC" value={m.roc_auc} />
          <MetricCard label="CV Score" value={m.cv_score} />
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3.5">
          <MetricCard label="R² Score" value={m.r2} highlight />
          <MetricCard label="Adjusted R²" value={m.adjusted_r2} />
          <MetricCard label="RMSE" value={m.rmse} />
          <MetricCard label="MAE" value={m.mae} />
          <MetricCard label="MAPE (%)" value={m.mape !== null ? `${m.mape}%` : "—"} />
          <MetricCard label="CV Score" value={m.cv_score} />
        </div>
      )}

      {/* Hyperparameters + GridSearch Results */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-soft">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Selected / Best Hyperparameters</h3>
          {Object.keys(activeModel.best_params || {}).length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {Object.entries(activeModel.best_params).map(([k, v]) => (
                <div
                  key={k}
                  className="px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200 text-xs font-mono"
                >
                  <span className="text-slate-500">{k}:</span>{" "}
                  <span className="font-semibold text-indigo-700">{String(v)}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Default estimator hyperparameters used.</p>
          )}
        </div>

        {activeModel.grid_results?.length > 0 && (
          <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-soft">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              Top GridSearchCV Parameter Combinations
            </h3>
            <div className="max-h-44 overflow-y-auto border border-slate-200 rounded-xl">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2 font-semibold text-slate-600">Mean CV</th>
                    <th className="px-3 py-2 font-semibold text-slate-600">Std</th>
                    <th className="px-3 py-2 font-semibold text-slate-600">Parameters</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeModel.grid_results.map((g, idx) => (
                    <tr key={idx}>
                      <td className="px-3 py-2 font-mono font-semibold text-indigo-700">{g.mean_score}</td>
                      <td className="px-3 py-2 font-mono text-slate-500">±{g.std_score}</td>
                      <td className="px-3 py-2 font-mono text-[11px] text-slate-600">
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

      {/* Visualizations Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {problemType === "classification" ? (
          <>
            <ConfusionMatrixCard confusionMatrix={activeModel.confusion_matrix} />
            <RocCurveCard rocCurve={activeModel.roc_curve} />
            <PcaDecisionBoundaryCard boundary={activeModel.pca_boundary} />
            <HorizontalBarCard
              title="Feature Importance"
              subtitle="Top contributing features (normalized)"
              items={activeModel.feature_importance}
              labelKey="feature"
              valueKey="importance"
              valueFormatter={(v) => `${(v * 100).toFixed(1)}%`}
              color="#4f46e5"
            />
          </>
        ) : (
          <>
            <RegressionScatterCard points={activeModel.actual_vs_predicted} />
            <MiniHistogramCard
              title="Residual Error Distribution (Actual - Predicted)"
              bins={activeModel.residual_histogram}
              barColor="#0ea5e9"
            />
            <HorizontalBarCard
              title="Feature Importance"
              subtitle="Top contributing features (normalized)"
              items={activeModel.feature_importance}
              labelKey="feature"
              valueKey="importance"
              valueFormatter={(v) => `${(v * 100).toFixed(1)}%`}
              color="#4f46e5"
            />
          </>
        )}
      </div>

      {/* Classification Report Table */}
      {problemType === "classification" && activeModel.classification_report?.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Per-Class Classification Report</h3>
          <div className="overflow-x-auto border border-slate-200 rounded-xl">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-slate-50 border-b border-slate-200">
                <tr>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Class / Average</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Precision</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Recall</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">F1 Score</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activeModel.classification_report.map((r) => (
                  <tr key={r.label} className="hover:bg-slate-50/70">
                    <td className="px-3 py-2 font-semibold text-slate-800">{r.label}</td>
                    <td className="px-3 py-2 font-mono text-slate-700">{r.precision}</td>
                    <td className="px-3 py-2 font-mono text-slate-700">{r.recall}</td>
                    <td className="px-3 py-2 font-mono text-indigo-700 font-semibold">{r.f1_score}</td>
                    <td className="px-3 py-2 font-mono text-slate-500">{r.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Live Single-Row Prediction Playground */}
      {activeModel.run_id && (
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft space-y-4">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-indigo-600" />
            <div>
              <h3 className="text-base font-semibold text-slate-900">Live Prediction Playground</h3>
              <p className="text-xs text-slate-500">
                Test {activeModel.model_name} with custom feature values in real time.
              </p>
            </div>
          </div>

          <form onSubmit={handlePredict} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
              {config.featureColumns.map((col) => (
                <div key={col}>
                  <label className="block text-[11px] font-semibold text-slate-700 mb-1 truncate" title={col}>
                    {col}
                  </label>
                  <input
                    type="text"
                    value={predInputs[col] ?? ""}
                    onChange={(e) => setPredInputs((prev) => ({ ...prev, [col]: e.target.value }))}
                    className="w-full px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-mono focus:outline-none focus:border-indigo-500"
                  />
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <button
                type="submit"
                disabled={predLoading}
                className="inline-flex items-center gap-2 px-5 py-2 rounded-xl bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800 transition-colors"
              >
                {predLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                Predict {config.targetColumns.join(", ")}
              </button>

              {predOutput && (
                <div className="flex flex-wrap items-center gap-3 px-4 py-2 rounded-xl bg-emerald-50 border border-emerald-200">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  <span className="text-xs text-emerald-900">
                    Predicted Output:{" "}
                    <strong className="font-mono text-sm">
                      {Array.isArray(predOutput.prediction)
                        ? predOutput.prediction.join(", ")
                        : String(predOutput.prediction)}
                    </strong>
                  </span>
                  {predOutput.probabilities && (
                    <span className="text-[11px] text-emerald-700 font-mono">
                      ({predOutput.probabilities.slice(0, 3).map((p) => `${p.label}: ${(p.probability * 100).toFixed(1)}%`).join(" · ")})
                    </span>
                  )}
                </div>
              )}

              {predError && <span className="text-xs text-rose-600 font-medium">{predError}</span>}
            </div>
          </form>
        </div>
      )}

      {/* Test Predictions Preview */}
      {activeModel.predictions_preview?.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">
            Test Set Predictions Preview (First {activeModel.predictions_preview.length} rows)
          </h3>
          <div className="overflow-x-auto border border-slate-200 rounded-xl max-h-80">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-slate-50 border-b border-slate-200 sticky top-0">
                <tr>
                  {Object.keys(activeModel.predictions_preview[0]).map((k) => (
                    <th key={k} className="px-3 py-2 font-semibold text-slate-700 whitespace-nowrap">
                      {k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activeModel.predictions_preview.map((row, i) => (
                  <tr key={i} className="hover:bg-slate-50/70">
                    {Object.entries(row).map(([k, v]) => (
                      <td
                        key={k}
                        className={`px-3 py-2 whitespace-nowrap font-mono ${
                          k === "predicted"
                            ? "font-semibold text-indigo-700"
                            : k === "actual"
                            ? "font-semibold text-slate-800"
                            : "text-slate-600"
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

