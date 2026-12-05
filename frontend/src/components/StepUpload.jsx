import React, { useRef, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Files,
  FileUp,
  Layers,
  Loader2,
  Sliders,
  Table2,
  Trophy,
  X,
} from "lucide-react";
import { loadSampleDataset, uploadDatasets } from "../api";

const SAMPLES = [
  { id: "iris", label: "Iris Flowers", tag: "Classification · 3 classes", rows: 150, cols: 5 },
  { id: "titanic", label: "Titanic Survival", tag: "Mixed + Missing Values", rows: 420, cols: 7 },
  { id: "breast_cancer", label: "Breast Cancer", tag: "Binary · 30 features", rows: 569, cols: 31 },
  { id: "wine", label: "Wine Cultivars", tag: "Multiclass · 13 features", rows: 178, cols: 14 },
  { id: "diabetes", label: "Diabetes Progression", tag: "Regression · R² & Adj. R²", rows: 442, cols: 11 },
];

function DropZone({ title, subtitle, file, onSelectFile, onClear }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) onSelectFile(dropped);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      className={`relative cursor-pointer rounded-[4px] border-2 border-dashed p-5 transition-colors ${
        dragging
          ? "border-sky-700 bg-sky-50/60"
          : file
          ? "border-emerald-600 bg-emerald-50/30"
          : "border-neutral-300 bg-neutral-50/60 hover:border-neutral-500 hover:bg-neutral-50"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".csv,.txt,.xlsx,.xls,.json,.html,.htm"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onSelectFile(f);
          e.target.value = "";
        }}
      />
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-start gap-3.5">
          <div
            className={`w-10 h-10 rounded-[3px] flex items-center justify-center shrink-0 border ${
              file
                ? "bg-emerald-100 text-emerald-800 border-emerald-300"
                : "bg-white text-neutral-700 border-neutral-300"
            }`}
          >
            {file ? <CheckCircle2 className="w-5 h-5" /> : <FileUp className="w-5 h-5" />}
          </div>
          <div>
            <div className="text-sm font-semibold text-neutral-900">{title}</div>
            <div className="text-xs text-neutral-600 mt-0.5">{subtitle}</div>
            {file ? (
              <div className="mt-2.5 inline-flex items-center gap-2 px-2.5 py-1 rounded-[3px] bg-white border border-emerald-400 text-xs font-mono text-emerald-900">
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-700" />
                <span className="truncate max-w-[220px]">{file.name}</span>
                <span className="text-neutral-500">({(file.size / 1024).toFixed(1)} KB)</span>
              </div>
            ) : (
              <div className="mt-2.5 text-xs text-sky-800 font-semibold">
                Click to browse or drag &amp; drop (.csv, .xlsx, .json, .txt)
              </div>
            )}
          </div>
        </div>
        {file && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onClear();
            }}
            className="p-1.5 rounded-[3px] text-neutral-500 hover:text-neutral-900 hover:bg-neutral-200/70"
            title="Remove file"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>
    </div>
  );
}

export default function StepUpload({ datasetSession, onDatasetLoaded, onContinue }) {
  const [uploadMode, setUploadMode] = useState("single"); // "single" | "dual"
  const [trainFile, setTrainFile] = useState(null);
  const [testFile, setTestFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [previewTab, setPreviewTab] = useState("train");

  const handleUpload = async () => {
    if (!trainFile) {
      setError("Please select a primary dataset file.");
      return;
    }
    if (uploadMode === "dual" && !testFile) {
      setError("In Two-Dataset mode, please select both Train and Test dataset files.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const data = await uploadDatasets(trainFile, uploadMode === "dual" ? testFile : null);
      onDatasetLoaded(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadSample = async (sampleId) => {
    setError("");
    setLoading(true);
    try {
      const data = await loadSampleDataset(sampleId, uploadMode === "dual");
      onDatasetLoaded(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const activePreview =
    previewTab === "test" && datasetSession?.test_info
      ? datasetSession.test_info
      : datasetSession?.train_info;

  return (
    <div className="space-y-5">
      {/* Adaptive 12-Column Primary Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* Left 8 Cols: Upload Box + Preview / Pipeline Guide */}
        <div className="xl:col-span-8 space-y-5">
          <div className="bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] overflow-hidden">
            <div className="bg-neutral-50 border-b border-neutral-200 px-5 py-3.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-900">
                  Dataset Ingestion
                </h2>
                <p className="text-xs text-neutral-600 mt-0.5">
                  Provide a single dataset (automatic train/test split) or separate Train and Test files.
                </p>
              </div>
              <div className="inline-flex border border-neutral-300 rounded-[3px] overflow-hidden self-start bg-white">
                <button
                  type="button"
                  onClick={() => setUploadMode("single")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold border-r border-neutral-300 transition-colors ${
                    uploadMode === "single"
                      ? "bg-neutral-900 text-white"
                      : "text-neutral-700 hover:bg-neutral-100"
                  }`}
                >
                  <Database className="w-3.5 h-3.5" />
                  Single Dataset
                </button>
                <button
                  type="button"
                  onClick={() => setUploadMode("dual")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-colors ${
                    uploadMode === "dual"
                      ? "bg-neutral-900 text-white"
                      : "text-neutral-700 hover:bg-neutral-100"
                  }`}
                >
                  <Files className="w-3.5 h-3.5" />
                  Two Datasets (Train + Test)
                </button>
              </div>
            </div>

            <div className="p-5 space-y-4">
              <div className={`grid gap-4 ${uploadMode === "dual" ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"}`}>
                <DropZone
                  title={uploadMode === "dual" ? "Training Dataset" : "Primary Dataset"}
                  subtitle={
                    uploadMode === "dual"
                      ? "Used for model fitting and cross-validation"
                      : "Split into train and evaluation sets in the next step"
                  }
                  file={trainFile}
                  onSelectFile={setTrainFile}
                  onClear={() => setTrainFile(null)}
                />
                {uploadMode === "dual" && (
                  <DropZone
                    title="Test / Evaluation Dataset"
                    subtitle="Evaluates metrics if target exists, or outputs batch predictions"
                    file={testFile}
                    onSelectFile={setTestFile}
                    onClear={() => setTestFile(null)}
                  />
                )}
              </div>

              {error && (
                <div className="px-3.5 py-2.5 rounded-[3px] bg-rose-50 border border-rose-300 text-xs text-rose-800 font-medium">
                  {error}
                </div>
              )}

              <div className="pt-3 border-t border-neutral-200 flex flex-wrap items-center justify-between gap-4">
                <div className="text-xs text-neutral-500 font-mono">
                  Supported: .csv · .xlsx · .xls · .json · .txt · .html
                </div>
                <button
                  type="button"
                  disabled={loading || !trainFile || (uploadMode === "dual" && !testFile)}
                  onClick={handleUpload}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-[3px] bg-neutral-900 text-white text-xs font-semibold hover:bg-neutral-800 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
                >
                  {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileUp className="w-3.5 h-3.5" />}
                  Load Dataset{uploadMode === "dual" ? "s" : ""}
                </button>
              </div>
            </div>
          </div>

          {/* Dataset Preview when loaded, or Pipeline Capabilities Overview before loading */}
          {datasetSession ? (
            <div className="bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] overflow-hidden">
              <div className="bg-neutral-50 border-b border-neutral-200 px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 rounded-[3px] bg-white border border-neutral-300 text-neutral-700 flex items-center justify-center">
                    <Table2 className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-sm font-semibold text-neutral-900 font-mono">
                        {datasetSession.train_filename}
                      </h3>
                      <span className="px-2 py-0.5 rounded-[2px] text-[10px] font-mono font-semibold bg-emerald-50 text-emerald-800 border border-emerald-300">
                        {datasetSession.mode === "dual" ? "2 DATASETS" : "1 DATASET"}
                      </span>
                    </div>
                    <p className="text-xs text-neutral-600 mt-0.5 font-mono">
                      {datasetSession.train_info.rows} rows × {datasetSession.train_info.columns_count} cols ·{" "}
                      {datasetSession.train_info.total_missing} missing
                      {datasetSession.test_info &&
                        ` · test: ${datasetSession.test_info.rows}×${datasetSession.test_info.columns_count}`}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  {datasetSession.test_info && (
                    <div className="inline-flex border border-neutral-300 rounded-[3px] overflow-hidden text-xs bg-white">
                      <button
                        type="button"
                        onClick={() => setPreviewTab("train")}
                        className={`px-2.5 py-1 font-medium border-r border-neutral-300 ${
                          previewTab === "train" ? "bg-neutral-900 text-white" : "text-neutral-600"
                        }`}
                      >
                        Train
                      </button>
                      <button
                        type="button"
                        onClick={() => setPreviewTab("test")}
                        className={`px-2.5 py-1 font-medium ${
                          previewTab === "test" ? "bg-neutral-900 text-white" : "text-neutral-600"
                        }`}
                      >
                        Test
                      </button>
                    </div>
                  )}
                  <button
                    type="button"
                    onClick={onContinue}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-[3px] bg-sky-700 text-white text-xs font-semibold hover:bg-sky-800 transition-colors"
                  >
                    Configure Output &amp; Features
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <div className="p-4">
                <div className="overflow-x-auto border border-neutral-300 rounded-[3px]">
                  <table className="w-full text-xs text-left border-collapse">
                    <thead className="bg-neutral-100 border-b border-neutral-300">
                      <tr>
                        {activePreview?.columns.map((c) => (
                          <th
                            key={c.name}
                            className="px-3 py-2 font-semibold text-neutral-800 whitespace-nowrap border-r border-neutral-200 last:border-r-0"
                          >
                            <div>{c.name}</div>
                            <div className="text-[10px] font-normal text-neutral-500 font-mono">{c.inferred_type}</div>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-neutral-200 font-mono">
                      {activePreview?.preview.slice(0, 8).map((row, idx) => (
                        <tr key={idx} className="hover:bg-neutral-50">
                          {activePreview.columns.map((c) => (
                            <td
                              key={c.name}
                              className="px-3 py-1.5 text-neutral-700 whitespace-nowrap max-w-[180px] truncate border-r border-neutral-100 last:border-r-0"
                            >
                              {row[c.name] === null || row[c.name] === undefined ? (
                                <span className="text-rose-600 italic">null</span>
                              ) : (
                                String(row[c.name])
                              )}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : (
            <div className="bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] overflow-hidden">
              <div className="bg-neutral-50 border-b border-neutral-200 px-5 py-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-800">
                  Workbench Capabilities
                </h3>
              </div>
              <div className="p-5 grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="p-3.5 rounded-[3px] border border-neutral-200 bg-neutral-50/70">
                  <div className="flex items-center gap-2 text-xs font-semibold text-neutral-900 mb-1.5">
                    <Layers className="w-4 h-4 text-sky-700" />
                    Explicit Schema Control
                  </div>
                  <p className="text-xs text-neutral-600 leading-relaxed">
                    Specify exact output target column(s), select feature subsets, override numeric/categorical types, and inspect live EDA distributions.
                  </p>
                </div>
                <div className="p-3.5 rounded-[3px] border border-neutral-200 bg-neutral-50/70">
                  <div className="flex items-center gap-2 text-xs font-semibold text-neutral-900 mb-1.5">
                    <Trophy className="w-4 h-4 text-emerald-700" />
                    AutoML Best Model Finder
                  </div>
                  <p className="text-xs text-neutral-600 leading-relaxed">
                    Benchmarks 15 classification or 13 regression estimators with cross-validation, hyperparameter grids, and Top-3 Voting Ensembles.
                  </p>
                </div>
                <div className="p-3.5 rounded-[3px] border border-neutral-200 bg-neutral-50/70">
                  <div className="flex items-center gap-2 text-xs font-semibold text-neutral-900 mb-1.5">
                    <Sliders className="w-4 h-4 text-neutral-800" />
                    Custom Parameter Studio
                  </div>
                  <p className="text-xs text-neutral-600 leading-relaxed">
                    Configure exact model parameters or custom GridSearchCV grids, inspect PCA decision boundaries &amp; Adjusted R², and export `.joblib`.
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right 4 Cols: Reference Benchmark Datasets */}
        <div className="xl:col-span-4 bg-white border border-neutral-300 rounded-[4px] shadow-[0_1px_3px_rgba(0,0,0,0.05)] overflow-hidden">
          <div className="bg-neutral-50 border-b border-neutral-200 px-5 py-3.5 flex items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Sample Datasets
              </h3>
              <p className="text-[11px] text-neutral-500 mt-0.5">
                Quick-load in {uploadMode === "dual" ? "80/20 Train + Test" : "Single"} mode
              </p>
            </div>
            <span className="px-2 py-0.5 rounded-[2px] bg-white border border-neutral-300 text-[10px] font-mono text-neutral-600">
              5 READY
            </span>
          </div>
          <div className="divide-y divide-neutral-200">
            {SAMPLES.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={loading}
                onClick={() => handleLoadSample(s.id)}
                className="w-full text-left px-5 py-3.5 hover:bg-neutral-50 transition-colors flex items-center justify-between gap-3 group"
              >
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-neutral-900 group-hover:text-sky-800">
                    {s.label}
                  </div>
                  <div className="text-[11px] text-neutral-500 mt-0.5">{s.tag}</div>
                </div>
                <div className="text-right shrink-0">
                  <div className="text-[11px] font-mono font-medium text-neutral-700">
                    {s.rows}×{s.cols}
                  </div>
                  <div className="text-[10px] font-semibold text-sky-700 group-hover:underline mt-0.5">
                    Load →
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
