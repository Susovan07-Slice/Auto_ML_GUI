import React, { useRef, useState } from "react";
import {
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Files,
  FileUp,
  Layers,
  Loader2,
  Sparkles,
  Table2,
  X,
} from "lucide-react";
import { loadSampleDataset, uploadDatasets } from "../api";

const SAMPLES = [
  { id: "iris", label: "Iris Flowers", tag: "Classification · 3 classes", rows: 150 },
  { id: "titanic", label: "Titanic Survival", tag: "Mixed + Missing Values", rows: 420 },
  { id: "breast_cancer", label: "Breast Cancer", tag: "Binary · 30 features", rows: 569 },
  { id: "wine", label: "Wine Cultivars", tag: "Multiclass · 13 features", rows: 178 },
  { id: "diabetes", label: "Diabetes Progression", tag: "Regression · 10 features", rows: 442 },
];

function DropZone({ title, subtitle, file, onSelectFile, onClear, accent = "indigo" }) {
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
      className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-6 transition-all bg-white ${
        dragging
          ? "border-indigo-500 bg-indigo-50/40"
          : file
          ? "border-emerald-300 bg-emerald-50/20"
          : "border-slate-200 hover:border-indigo-300 hover:bg-slate-50/60"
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
            className={`w-11 h-11 rounded-xl flex items-center justify-center shrink-0 ${
              file ? "bg-emerald-100 text-emerald-700" : "bg-indigo-50 text-indigo-600"
            }`}
          >
            {file ? <CheckCircle2 className="w-5 h-5" /> : <FileUp className="w-5 h-5" />}
          </div>
          <div>
            <div className="text-sm font-semibold text-slate-900">{title}</div>
            <div className="text-xs text-slate-500 mt-0.5">{subtitle}</div>
            {file ? (
              <div className="mt-2 inline-flex items-center gap-2 px-2.5 py-1 rounded-lg bg-white border border-emerald-200 text-xs font-medium text-emerald-800 shadow-sm">
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-600" />
                <span className="truncate max-w-[220px]">{file.name}</span>
                <span className="text-slate-400">({(file.size / 1024).toFixed(1)} KB)</span>
              </div>
            ) : (
              <div className="mt-2 text-xs text-indigo-600 font-medium">
                Click to browse or drag & drop (.csv, .xlsx, .json, .txt)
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
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100"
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
    <div className="space-y-6">
      {/* Mode selector + upload card */}
      <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">1. Upload Your Dataset(s)</h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Provide a single dataset (auto-split) or separate Train &amp; Test datasets.
            </p>
          </div>
          <div className="inline-flex p-1 rounded-xl bg-slate-100 border border-slate-200 self-start">
            <button
              type="button"
              onClick={() => setUploadMode("single")}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition-all ${
                uploadMode === "single"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              Single Dataset
            </button>
            <button
              type="button"
              onClick={() => setUploadMode("dual")}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition-all ${
                uploadMode === "dual"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Files className="w-3.5 h-3.5" />
              Two Datasets (Train + Test)
            </button>
          </div>
        </div>

        <div className={`grid gap-4 mt-5 ${uploadMode === "dual" ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"}`}>
          <DropZone
            title={uploadMode === "dual" ? "Training Dataset" : "Primary Dataset"}
            subtitle={
              uploadMode === "dual"
                ? "Used to train models and run cross-validation"
                : "Automatically split into train & test sets in the next step"
            }
            file={trainFile}
            onSelectFile={setTrainFile}
            onClear={() => setTrainFile(null)}
          />
          {uploadMode === "dual" && (
            <DropZone
              title="Test / Evaluation Dataset"
              subtitle="Evaluates model metrics (if target column exists) or generates predictions"
              file={testFile}
              onSelectFile={setTestFile}
              onClear={() => setTestFile(null)}
            />
          )}
        </div>

        {error && (
          <div className="mt-4 px-4 py-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-700 font-medium">
            {error}
          </div>
        )}

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4">
          <div className="text-xs text-slate-500">
            Supports <span className="font-mono text-slate-700">.csv</span>,{" "}
            <span className="font-mono text-slate-700">.xlsx</span>,{" "}
            <span className="font-mono text-slate-700">.xls</span>,{" "}
            <span className="font-mono text-slate-700">.json</span>,{" "}
            <span className="font-mono text-slate-700">.txt</span>
          </div>
          <button
            type="button"
            disabled={loading || !trainFile || (uploadMode === "dual" && !testFile)}
            onClick={handleUpload}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-45 disabled:cursor-not-allowed transition-colors shadow-sm"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <FileUp className="w-4 h-4" />}
            Load Dataset{uploadMode === "dual" ? "s" : ""}
          </button>
        </div>
      </div>

      {/* Quick sample datasets */}
      <div className="bg-slate-50/80 border border-slate-200 rounded-2xl p-5">
        <div className="flex items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">Quick-Load Sample Datasets</h3>
          </div>
          <span className="text-xs text-slate-500">
            Loads as {uploadMode === "dual" ? "80/20 Train + Test pair" : "Single dataset"}
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
          {SAMPLES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={loading}
              onClick={() => handleLoadSample(s.id)}
              className="text-left p-3.5 rounded-xl bg-white border border-slate-200 hover:border-indigo-400 hover:shadow-sm transition-all group"
            >
              <div className="text-xs font-semibold text-slate-900 group-hover:text-indigo-700">{s.label}</div>
              <div className="text-[11px] text-slate-500 mt-0.5">{s.tag}</div>
              <div className="text-[10px] font-mono text-slate-400 mt-1.5">{s.rows} rows</div>
            </button>
          ))}
        </div>
      </div>

      {/* Dataset preview once loaded */}
      {datasetSession && (
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-soft">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center">
                <Table2 className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-base font-semibold text-slate-900">
                    Loaded: {datasetSession.train_filename}
                  </h3>
                  <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                    {datasetSession.mode === "dual" ? "2 Datasets" : "1 Dataset"}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-0.5">
                  {datasetSession.train_info.rows} rows × {datasetSession.train_info.columns_count} columns ·{" "}
                  {datasetSession.train_info.total_missing} missing cells
                  {datasetSession.test_info &&
                    ` · Test: ${datasetSession.test_info.rows} rows × ${datasetSession.test_info.columns_count} cols`}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {datasetSession.test_info && (
                <div className="inline-flex p-1 rounded-lg bg-slate-100 border border-slate-200 text-xs">
                  <button
                    type="button"
                    onClick={() => setPreviewTab("train")}
                    className={`px-2.5 py-1 rounded-md font-medium ${
                      previewTab === "train" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"
                    }`}
                  >
                    Train Preview
                  </button>
                  <button
                    type="button"
                    onClick={() => setPreviewTab("test")}
                    className={`px-2.5 py-1 rounded-md font-medium ${
                      previewTab === "test" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"
                    }`}
                  >
                    Test Preview
                  </button>
                </div>
              )}
              <button
                type="button"
                onClick={onContinue}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800 transition-colors"
              >
                <Layers className="w-3.5 h-3.5" />
                Select Output &amp; Features →
              </button>
            </div>
          </div>

          <div className="overflow-x-auto border border-slate-200 rounded-xl">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-slate-50 border-b border-slate-200">
                <tr>
                  {activePreview?.columns.map((c) => (
                    <th key={c.name} className="px-3 py-2.5 font-semibold text-slate-700 whitespace-nowrap">
                      <div>{c.name}</div>
                      <div className="text-[10px] font-normal text-slate-400 font-mono">{c.inferred_type}</div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activePreview?.preview.slice(0, 8).map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-50/70">
                    {activePreview.columns.map((c) => (
                      <td key={c.name} className="px-3 py-2 text-slate-600 whitespace-nowrap max-w-[180px] truncate">
                        {row[c.name] === null || row[c.name] === undefined ? (
                          <span className="text-rose-400 italic">null</span>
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
      )}
    </div>
  );
}

