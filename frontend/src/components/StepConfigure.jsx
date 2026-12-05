import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckSquare,
  Crosshair,
  Loader2,
  Search,
  SlidersHorizontal,
  Square,
} from "lucide-react";
import { runEDA } from "../api";
import { CorrelationHeatmap, HorizontalBarCard, MiniHistogramCard } from "./Charts";

export default function StepConfigure({
  datasetSession,
  config,
  setConfig,
  onContinue,
}) {
  const columns = datasetSession?.train_info?.columns || [];
  const [search, setSearch] = useState("");
  const [edaData, setEdaData] = useState(null);
  const [edaLoading, setEdaLoading] = useState(false);

  const toggleTarget = (colName) => {
    setConfig((prev) => {
      const exists = prev.targetColumns.includes(colName);
      let nextTargets;
      if (exists) {
        nextTargets = prev.targetColumns.filter((c) => c !== colName);
      } else {
        nextTargets = [...prev.targetColumns, colName];
      }
      // Remove any target column from featureColumns; restore removed target back to features
      const nextFeatures = columns
        .map((c) => c.name)
        .filter((name) => {
          if (nextTargets.includes(name)) return false;
          if (prev.featureColumns.includes(name)) return true;
          return exists && name === colName;
        });
      return {
        ...prev,
        targetColumns: nextTargets,
        featureColumns: nextFeatures,
      };
    });
  };

  const toggleFeature = (colName) => {
    if (config.targetColumns.includes(colName)) return;
    setConfig((prev) => {
      const exists = prev.featureColumns.includes(colName);
      return {
        ...prev,
        featureColumns: exists
          ? prev.featureColumns.filter((c) => c !== colName)
          : [...prev.featureColumns, colName],
      };
    });
  };

  const setColumnType = (colName, typeVal) => {
    setConfig((prev) => ({
      ...prev,
      columnTypes: { ...prev.columnTypes, [colName]: typeVal },
    }));
  };

  const selectAllFeatures = () => {
    const all = columns
      .map((c) => c.name)
      .filter((n) => !config.targetColumns.includes(n));
    setConfig((prev) => ({ ...prev, featureColumns: all }));
  };

  const clearFeatures = () => {
    setConfig((prev) => ({ ...prev, featureColumns: [] }));
  };

  const selectNumericOnly = () => {
    const nums = columns
      .filter((c) => {
        if (config.targetColumns.includes(c.name)) return false;
        const effective = config.columnTypes[c.name] || c.inferred_type;
        return effective === "numerical";
      })
      .map((c) => c.name);
    setConfig((prev) => ({ ...prev, featureColumns: nums }));
  };

  // Run EDA & problem-type detection whenever target/features change
  useEffect(() => {
    if (!datasetSession?.dataset_id) return;
    let active = true;
    setEdaLoading(true);
    runEDA({
      dataset_id: datasetSession.dataset_id,
      target_columns: config.targetColumns,
      feature_columns: config.featureColumns,
      column_types: config.columnTypes,
    })
      .then((res) => {
        if (!active) return;
        setEdaData(res);
        if (!config.problemTypeLocked && res.detected_problem_type) {
          setConfig((prev) => ({ ...prev, problemType: res.detected_problem_type }));
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setEdaLoading(false);
      });
    return () => {
      active = false;
    };
  }, [
    datasetSession?.dataset_id,
    config.targetColumns.join(","),
    config.featureColumns.join(","),
    JSON.stringify(config.columnTypes),
  ]);

  const filteredColumns = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return columns;
    return columns.filter((c) => c.name.toLowerCase().includes(q));
  }, [columns, search]);

  const dualStatus = edaData?.dual_status;
  const canProceed =
    config.targetColumns.length >= 1 &&
    config.featureColumns.length >= 1 &&
    !(dualStatus?.missing_features_in_test?.length > 0);

  return (
    <div className="space-y-6">
      {/* Output Column(s) Selection */}
      <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
          <div className="flex items-start gap-3">
            <div className="w-9 h-9 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center shrink-0 mt-0.5">
              <Crosshair className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                2A. Specify Output (Target) Column(s)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Click the column(s) you want the model to predict. Usually 1 column; multi-output is supported too.
              </p>
            </div>
          </div>
          <div className="text-xs font-medium text-slate-600 bg-slate-100 px-3 py-1.5 rounded-lg">
            Selected Output:{" "}
            <span className="font-semibold text-indigo-700">
              {config.targetColumns.length ? config.targetColumns.join(", ") : "None"}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {columns.map((col) => {
            const isTarget = config.targetColumns.includes(col.name);
            return (
              <button
                key={col.name}
                type="button"
                onClick={() => toggleTarget(col.name)}
                className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-xl text-xs font-medium border transition-all ${
                  isTarget
                    ? "bg-indigo-600 text-white border-indigo-600 shadow-sm"
                    : "bg-white text-slate-700 border-slate-200 hover:border-indigo-300 hover:bg-indigo-50/40"
                }`}
              >
                <span>{col.name}</span>
                <span
                  className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                    isTarget ? "bg-indigo-500 text-white" : "bg-slate-100 text-slate-500"
                  }`}
                >
                  {col.inferred_type === "numerical" ? "num" : "cat"}
                </span>
              </button>
            );
          })}
        </div>

        {dualStatus && (
          <div className="mt-4 space-y-2">
            {dualStatus.missing_features_in_test?.length > 0 && (
              <div className="flex items-center gap-2 px-3.5 py-2.5 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-700">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                These selected feature columns are missing in your uploaded Test dataset:{" "}
                <span className="font-semibold">{dualStatus.missing_features_in_test.join(", ")}</span>. Uncheck them below to proceed.
              </div>
            )}
            {!dualStatus.has_targets_in_test && config.targetColumns.length > 0 && (
              <div className="flex items-center gap-2 px-3.5 py-2.5 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-800">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                Your Test dataset does not contain the target column ({config.targetColumns.join(", ")}). Metrics will be evaluated using a validation split of the Train dataset, and predictions will be generated for your Test dataset!
              </div>
            )}
          </div>
        )}
      </div>

      {/* Feature Columns Selection + Preprocessing */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Feature Table (2 cols) */}
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">2B. Specify Feature Columns</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                {config.featureColumns.length} of {Math.max(0, columns.length - config.targetColumns.length)} candidate features selected. Exclude IDs or leakage columns.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={selectAllFeatures}
                className="px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Select All
              </button>
              <button
                type="button"
                onClick={selectNumericOnly}
                className="px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Numeric Only
              </button>
              <button
                type="button"
                onClick={clearFeatures}
                className="px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                Clear
              </button>
            </div>
          </div>

          <div className="relative mb-3">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter columns by name..."
              className="w-full pl-8 pr-3 py-2 text-xs rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500"
            />
          </div>

          <div className="border border-slate-200 rounded-xl overflow-hidden max-h-[360px] overflow-y-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-slate-50 border-b border-slate-200 sticky top-0 z-10">
                <tr>
                  <th className="px-3 py-2.5 font-semibold text-slate-600 w-10">Use</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Column</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Type Override</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Missing</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Unique</th>
                  <th className="px-3 py-2.5 font-semibold text-slate-600">Samples</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredColumns.map((col) => {
                  const isTarget = config.targetColumns.includes(col.name);
                  const isSelected = config.featureColumns.includes(col.name);
                  const effectiveType = config.columnTypes[col.name] || col.inferred_type;

                  return (
                    <tr
                      key={col.name}
                      className={
                        isTarget
                          ? "bg-indigo-50/40 text-slate-400"
                          : isSelected
                          ? "bg-white hover:bg-slate-50/70"
                          : "bg-slate-50/40 text-slate-400 hover:bg-slate-50"
                      }
                    >
                      <td className="px-3 py-2.5">
                        {isTarget ? (
                          <span className="px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-700 text-[10px] font-semibold">
                            OUT
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => toggleFeature(col.name)}
                            className="text-indigo-600 hover:text-indigo-800"
                          >
                            {isSelected ? <CheckSquare className="w-4 h-4" /> : <Square className="w-4 h-4 text-slate-300" />}
                          </button>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-medium text-slate-800">{col.name}</td>
                      <td className="px-3 py-2.5">
                        {!isTarget && (
                          <select
                            value={effectiveType}
                            onChange={(e) => setColumnType(col.name, e.target.value)}
                            className="px-2 py-1 rounded-lg border border-slate-200 bg-white text-[11px] text-slate-700"
                          >
                            <option value="numerical">Numerical</option>
                            <option value="categorical">Categorical</option>
                          </select>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        {col.missing_count > 0 ? (
                          <span className="text-amber-600 font-medium">
                            {col.missing_count} ({col.missing_pct}%)
                          </span>
                        ) : (
                          <span className="text-slate-400">0</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-slate-600">{col.unique_count}</td>
                      <td className="px-3 py-2.5 text-slate-500 max-w-[160px] truncate">
                        {col.sample_values.join(", ")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Preprocessing & Task Type Panel */}
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-indigo-600" />
              <h2 className="text-base font-semibold text-slate-900">Task &amp; Preprocessing</h2>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Problem Type{" "}
                {edaData?.detected_problem_type && (
                  <span className="text-[11px] font-normal text-indigo-600">
                    (Auto: {edaData.detected_problem_type})
                  </span>
                )}
              </label>
              <div className="grid grid-cols-2 gap-2">
                {["classification", "regression"].map((pt) => (
                  <button
                    key={pt}
                    type="button"
                    onClick={() =>
                      setConfig((prev) => ({
                        ...prev,
                        problemType: pt,
                        problemTypeLocked: true,
                      }))
                    }
                    className={`py-2 px-3 rounded-xl text-xs font-semibold border capitalize transition-all ${
                      config.problemType === pt
                        ? "bg-indigo-600 text-white border-indigo-600 shadow-sm"
                        : "bg-white text-slate-700 border-slate-200 hover:border-indigo-300"
                    }`}
                  >
                    {pt}
                  </button>
                ))}
              </div>
            </div>

            {(datasetSession?.mode === "single" || !dualStatus?.has_targets_in_test) && (
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="font-semibold text-slate-700">Test Split Ratio</span>
                  <span className="font-mono text-indigo-600 font-semibold">
                    {Math.round(config.testSize * 100)}% test / {Math.round((1 - config.testSize) * 100)}% train
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.4}
                  step={0.05}
                  value={config.testSize}
                  onChange={(e) => setConfig((prev) => ({ ...prev, testSize: parseFloat(e.target.value) }))}
                  className="w-full accent-indigo-600"
                />
              </div>
            )}

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Numerical Missing Imputer
              </label>
              <select
                value={config.numImputer}
                onChange={(e) => setConfig((prev) => ({ ...prev, numImputer: e.target.value }))}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs bg-white text-slate-800"
              >
                <option value="median">Median (Robust to outliers)</option>
                <option value="mean">Mean</option>
                <option value="most_frequent">Most Frequent</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Categorical Missing Imputer
              </label>
              <select
                value={config.catImputer}
                onChange={(e) => setConfig((prev) => ({ ...prev, catImputer: e.target.value }))}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs bg-white text-slate-800"
              >
                <option value="most_frequent">Most Frequent (Mode)</option>
                <option value="constant">Fill with &quot;missing&quot;</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Feature Scaling
              </label>
              <select
                value={config.scaler}
                onChange={(e) => setConfig((prev) => ({ ...prev, scaler: e.target.value }))}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs bg-white text-slate-800"
              >
                <option value="standard">StandardScaler (Zero mean, unit variance)</option>
                <option value="minmax">MinMaxScaler (0 to 1)</option>
                <option value="none">None (Raw values)</option>
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={!canProceed}
            onClick={onContinue}
            className="mt-6 w-full py-2.5 px-4 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-45 disabled:cursor-not-allowed transition-colors shadow-sm"
          >
            Continue to Model Studio →
          </button>
        </div>
      </div>

      {/* Live Exploratory Data Analysis */}
      <div className="bg-slate-50/70 border border-slate-200 rounded-2xl p-6 space-y-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-indigo-600" />
            <h3 className="text-base font-semibold text-slate-900">Exploratory Data Visualization</h3>
          </div>
          {edaLoading && (
            <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
              <Loader2 className="w-3.5 h-3.5 animate-spin" /> Updating charts...
            </span>
          )}
        </div>

        {edaData?.eda && (
          <div className="space-y-5">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <HorizontalBarCard
                title={`Target Distribution (${config.targetColumns[0] || "Target"})`}
                subtitle="Class balance / target spread in training set"
                items={edaData.eda.target_distribution}
                labelKey="label"
                valueKey="count"
                color="#4f46e5"
              />
              {edaData.eda.missing_summary?.length > 0 ? (
                <HorizontalBarCard
                  title="Missing Values by Column"
                  subtitle="Columns containing null values (automatically imputed)"
                  items={edaData.eda.missing_summary}
                  labelKey="column"
                  valueKey="missing"
                  valueFormatter={(v) => `${v} rows`}
                  color="#f59e0b"
                />
              ) : (
                <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft flex items-center justify-center text-xs text-emerald-700 font-medium">
                  No missing values detected across any columns in the training dataset.
                </div>
              )}
            </div>

            {Object.keys(edaData.eda.histograms || {}).length > 0 && (
              <div>
                <h4 className="text-xs font-semibold text-slate-700 uppercase tracking-wider mb-3">
                  Numerical Feature Distributions
                </h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                  {Object.entries(edaData.eda.histograms).map(([col, bins]) => (
                    <MiniHistogramCard key={col} title={col} bins={bins} />
                  ))}
                </div>
              </div>
            )}

            {edaData.eda.correlation && <CorrelationHeatmap correlation={edaData.eda.correlation} />}
          </div>
        )}
      </div>
    </div>
  );
}

