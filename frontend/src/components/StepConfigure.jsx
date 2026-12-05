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
      const nextTargets = exists
        ? prev.targetColumns.filter((c) => c !== colName)
        : [...prev.targetColumns, colName];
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
    <div className="space-y-5">
      {/* Output Column(s) Selector */}
      <div className="bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 mb-3 border-b border-neutral-100">
          <div className="flex items-center gap-2.5">
            <Crosshair className="w-4 h-4 text-neutral-700" />
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Output (Target) Column(s)
              </h2>
              <p className="text-xs text-neutral-500 mt-0.5">
                Select the target column(s) to predict. Single or multiple output columns are supported.
              </p>
            </div>
          </div>
          <div className="text-xs font-mono text-neutral-600 bg-neutral-50 border border-neutral-200 px-2.5 py-1 rounded-[3px]">
            output:{" "}
            <span className="font-semibold text-sky-800">
              {config.targetColumns.length ? config.targetColumns.join(", ") : "none"}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {columns.map((col) => {
            const isTarget = config.targetColumns.includes(col.name);
            return (
              <button
                key={col.name}
                type="button"
                onClick={() => toggleTarget(col.name)}
                className={`inline-flex items-center gap-2 px-2.5 py-1 rounded-[3px] text-xs font-medium border transition-colors ${
                  isTarget
                    ? "bg-neutral-900 text-white border-neutral-900"
                    : "bg-white text-neutral-700 border-neutral-300 hover:border-neutral-600"
                }`}
              >
                <span>{col.name}</span>
                <span
                  className={`text-[10px] px-1 rounded-[2px] font-mono ${
                    isTarget ? "bg-neutral-700 text-neutral-200" : "bg-neutral-100 text-neutral-500"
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
              <div className="flex items-center gap-2 px-3 py-2 rounded-[3px] bg-rose-50 border border-rose-300 text-xs text-rose-800">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                Selected feature columns missing in Test dataset:{" "}
                <span className="font-semibold font-mono">{dualStatus.missing_features_in_test.join(", ")}</span>. Uncheck them below.
              </div>
            )}
            {!dualStatus.has_targets_in_test && config.targetColumns.length > 0 && (
              <div className="flex items-center gap-2 px-3 py-2 rounded-[3px] bg-amber-50 border border-amber-300 text-xs text-amber-900">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                Test dataset has no target column ({config.targetColumns.join(", ")}). Metrics will use a validation split of the Train dataset, and predictions will be generated for the Test dataset.
              </div>
            )}
          </div>
        )}
      </div>

      {/* Feature Selection & Preprocessing */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 mb-3 border-b border-neutral-100">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Feature Columns
              </h2>
              <p className="text-xs text-neutral-500 mt-0.5">
                {config.featureColumns.length} of {Math.max(0, columns.length - config.targetColumns.length)} candidate features active.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={selectAllFeatures}
                className="px-2.5 py-1 rounded-[3px] border border-neutral-300 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
              >
                Select All
              </button>
              <button
                type="button"
                onClick={selectNumericOnly}
                className="px-2.5 py-1 rounded-[3px] border border-neutral-300 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
              >
                Numeric Only
              </button>
              <button
                type="button"
                onClick={clearFeatures}
                className="px-2.5 py-1 rounded-[3px] border border-neutral-300 text-xs font-medium text-neutral-600 hover:bg-neutral-50"
              >
                Clear
              </button>
            </div>
          </div>

          <div className="relative mb-3">
            <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter columns..."
              className="w-full pl-8 pr-3 py-1.5 text-xs rounded-[3px] border border-neutral-300 focus:outline-none focus:border-neutral-900"
            />
          </div>

          <div className="border border-neutral-200 rounded-[3px] overflow-hidden max-h-[360px] overflow-y-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-neutral-50 border-b border-neutral-200 sticky top-0 z-10">
                <tr>
                  <th className="px-3 py-2 font-semibold text-neutral-700 w-10">Use</th>
                  <th className="px-3 py-2 font-semibold text-neutral-700">Column</th>
                  <th className="px-3 py-2 font-semibold text-neutral-700">Type</th>
                  <th className="px-3 py-2 font-semibold text-neutral-700">Missing</th>
                  <th className="px-3 py-2 font-semibold text-neutral-700">Unique</th>
                  <th className="px-3 py-2 font-semibold text-neutral-700">Samples</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100">
                {filteredColumns.map((col) => {
                  const isTarget = config.targetColumns.includes(col.name);
                  const isSelected = config.featureColumns.includes(col.name);
                  const effectiveType = config.columnTypes[col.name] || col.inferred_type;

                  return (
                    <tr
                      key={col.name}
                      className={
                        isTarget
                          ? "bg-neutral-50 text-neutral-400"
                          : isSelected
                          ? "bg-white hover:bg-neutral-50"
                          : "bg-neutral-50/50 text-neutral-400 hover:bg-neutral-50"
                      }
                    >
                      <td className="px-3 py-2">
                        {isTarget ? (
                          <span className="px-1.5 py-0.5 rounded-[2px] bg-neutral-900 text-white text-[10px] font-mono font-semibold">
                            OUT
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => toggleFeature(col.name)}
                            className="text-sky-700 hover:text-sky-900"
                          >
                            {isSelected ? (
                              <CheckSquare className="w-4 h-4" />
                            ) : (
                              <Square className="w-4 h-4 text-neutral-300" />
                            )}
                          </button>
                        )}
                      </td>
                      <td className="px-3 py-2 font-medium text-neutral-800 font-mono">{col.name}</td>
                      <td className="px-3 py-2">
                        {!isTarget && (
                          <select
                            value={effectiveType}
                            onChange={(e) => setColumnType(col.name, e.target.value)}
                            className="px-2 py-0.5 rounded-[2px] border border-neutral-300 bg-white text-[11px] text-neutral-800"
                          >
                            <option value="numerical">Numerical</option>
                            <option value="categorical">Categorical</option>
                          </select>
                        )}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {col.missing_count > 0 ? (
                          <span className="text-amber-700 font-medium">
                            {col.missing_count} ({col.missing_pct}%)
                          </span>
                        ) : (
                          <span className="text-neutral-400">0</span>
                        )}
                      </td>
                      <td className="px-3 py-2 font-mono text-neutral-600">{col.unique_count}</td>
                      <td className="px-3 py-2 text-neutral-500 font-mono max-w-[160px] truncate">
                        {col.sample_values.join(", ")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Preprocessing Configuration */}
        <div className="bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5 flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center gap-2 pb-3 border-b border-neutral-100">
              <SlidersHorizontal className="w-4 h-4 text-neutral-700" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Pipeline Settings
              </h2>
            </div>

            <div>
              <label className="block text-xs font-semibold text-neutral-700 mb-1.5">
                Problem Type{" "}
                {edaData?.detected_problem_type && (
                  <span className="text-[11px] font-mono font-normal text-sky-700">
                    (auto: {edaData.detected_problem_type})
                  </span>
                )}
              </label>
              <div className="grid grid-cols-2 border border-neutral-300 rounded-[3px] overflow-hidden">
                {["classification", "regression"].map((pt, idx) => (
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
                    className={`py-2 px-3 text-xs font-semibold capitalize transition-colors ${
                      idx === 0 ? "border-r border-neutral-300" : ""
                    } ${
                      config.problemType === pt
                        ? "bg-neutral-900 text-white"
                        : "bg-white text-neutral-700 hover:bg-neutral-50"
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
                  <span className="font-semibold text-neutral-700">Test Split Ratio</span>
                  <span className="font-mono text-sky-800 font-semibold">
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
                  className="w-full"
                />
              </div>
            )}

            <div>
              <label className="block text-xs font-semibold text-neutral-700 mb-1">
                Numerical Imputer
              </label>
              <select
                value={config.numImputer}
                onChange={(e) => setConfig((prev) => ({ ...prev, numImputer: e.target.value }))}
                className="w-full px-3 py-2 rounded-[3px] border border-neutral-300 text-xs bg-white text-neutral-800"
              >
                <option value="median">Median</option>
                <option value="mean">Mean</option>
                <option value="most_frequent">Most Frequent</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-neutral-700 mb-1">
                Categorical Imputer
              </label>
              <select
                value={config.catImputer}
                onChange={(e) => setConfig((prev) => ({ ...prev, catImputer: e.target.value }))}
                className="w-full px-3 py-2 rounded-[3px] border border-neutral-300 text-xs bg-white text-neutral-800"
              >
                <option value="most_frequent">Most Frequent</option>
                <option value="constant">Fill with &quot;missing&quot;</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-neutral-700 mb-1">
                Feature Scaling
              </label>
              <select
                value={config.scaler}
                onChange={(e) => setConfig((prev) => ({ ...prev, scaler: e.target.value }))}
                className="w-full px-3 py-2 rounded-[3px] border border-neutral-300 text-xs bg-white text-neutral-800"
              >
                <option value="standard">StandardScaler (Z-score)</option>
                <option value="minmax">MinMaxScaler (0 to 1)</option>
                <option value="none">None (Raw)</option>
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={!canProceed}
            onClick={onContinue}
            className="mt-6 w-full py-2.5 px-4 rounded-[3px] bg-sky-700 text-white text-xs font-semibold hover:bg-sky-800 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            Continue to Model Training →
          </button>
        </div>
      </div>

      {/* Exploratory Data Analysis */}
      <div className="bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-neutral-700" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-900">
              Exploratory Data Analysis
            </h3>
          </div>
          {edaLoading && (
            <span className="inline-flex items-center gap-1.5 text-xs text-neutral-500 font-mono">
              <Loader2 className="w-3.5 h-3.5 animate-spin" /> updating...
            </span>
          )}
        </div>

        {edaData?.eda && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <HorizontalBarCard
                title={`Target Distribution (${config.targetColumns[0] || "Target"})`}
                subtitle="Class balance / target spread in training set"
                items={edaData.eda.target_distribution}
                labelKey="label"
                valueKey="count"
                color="#0369a1"
              />
              {edaData.eda.missing_summary?.length > 0 ? (
                <HorizontalBarCard
                  title="Missing Values by Column"
                  subtitle="Columns containing null entries"
                  items={edaData.eda.missing_summary}
                  labelKey="column"
                  valueKey="missing"
                  valueFormatter={(v) => `${v} rows`}
                  color="#b45309"
                />
              ) : (
                <div className="bg-white border border-neutral-200 rounded-[4px] p-5 flex items-center justify-center text-xs text-emerald-800 font-mono">
                  0 missing values detected across all columns.
                </div>
              )}
            </div>

            {Object.keys(edaData.eda.histograms || {}).length > 0 && (
              <div>
                <h4 className="text-[11px] font-semibold text-neutral-600 uppercase tracking-wider mb-2.5">
                  Numerical Distributions
                </h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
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
