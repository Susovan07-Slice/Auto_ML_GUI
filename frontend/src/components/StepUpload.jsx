import React, { useRef, useState } from "react";
import {
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Files,
  FileUp,
  Loader2,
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
      className={`relative cursor-pointer rounded-[4px] border border-dashed p-5 transition-colors bg-white ${
        dragging
          ? "border-sky-700 bg-sky-50/40"
          : file
          ? "border-emerald-600 bg-emerald-50/20"
          : "border-neutral-300 hover:border-neutral-500 hover:bg-neutral-50/60"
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
        <div className="flex items-start gap-3">
          <div
            className={`w-9 h-9 rounded-[3px] flex items-center justify-center shrink-0 border ${
              file
                ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                : "bg-neutral-50 text-neutral-700 border-neutral-200"
            }`}
          >
            {file ? <CheckCircle2 className="w-4 h-4" /> : <FileUp className="w-4 h-4" />}
          </div>
          <div>
            <div className="text-sm font-semibold text-neutral-900">{title}</div>
            <div className="text-xs text-neutral-500 mt-0.5">{subtitle}</div>
            {file ? (
              <div className="mt-2 inline-flex items-center gap-2 px-2.5 py-1 rounded-[3px] bg-white border border-emerald-300 text-xs font-mono text-emerald-800">
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-700" />
                <span className="truncate max-w-[220px]">{file.name}</span>
                <span className="text-neutral-400">({(file.size / 1024).toFixed(1)} KB)</span>
              </div>
            ) : (
              <div className="mt-2 text-xs text-sky-800 font-medium">
                Select file or drag and drop (.csv, .xlsx, .json, .txt)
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
            className="p-1 rounded-[3px] text-neutral-400 hover:text-neutral-800 hover:bg-neutral-100"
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
      {/* Main Upload Panel */}
      <div className="bg-white border border-neutral-200 rounded-[4px] p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-neutral-200">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-neutral-900">
              Dataset Ingestion
            </h2>
            <p className="text-xs text-neutral-500 mt-0.5">
              Provide a single dataset (automatic split) or separate Train and Test datasets.
            </p>
          </div>
          <div className="inline-flex border border-neutral-300 rounded-[3px] overflow-hidden self-start bg-neutral-50">
            <button
              type="button"
              onClick={() => setUploadMode("single")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border-r border-neutral-300 transition-colors ${
                uploadMode === "single"
                  ? "bg-neutral-900 text-white"
                  : "text-neutral-700 hover:bg-white"
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              Single Dataset
            </button>
            <button
              type="button"
              onClick={() => setUploadMode("dual")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium transition-colors ${
                uploadMode === "dual"
                  ? "bg-neutral-900 text-white"
                  : "text-neutral-700 hover:bg-white"
              }`}
            >
              <Files className="w-3.5 h-3.5" />
              Two Datasets (Train + Test)
            </button>
          </div>
        </div>

        <div className={`grid gap-4 mt-4 ${uploadMode === "dual" ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"}`}>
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
          <div className="mt-4 px-3.5 py-2.5 rounded-[3px] bg-rose-50 border border-rose-300 text-xs text-rose-800 font-medium">
            {error}
          </div>
        )}

        <div className="mt-4 pt-4 border-t border-neutral-100 flex flex-wrap items-center justify-between gap-4">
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

      {/* Reference Sample Datasets */}
      <div className="bg-neutral-50 border border-neutral-200 rounded-[4px] p-4">
        <div className="flex items-center justify-between gap-2 mb-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-800">
            Reference Benchmark Datasets
          </h3>
          <span className="text-[11px] font-mono text-neutral-500">
            Mode: {uploadMode === "dual" ? "80/20 Train + Test split" : "Single dataset"}
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
          {SAMPLES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={loading}
              onClick={() => handleLoadSample(s.id)}
              className="text-left p-3 rounded-[3px] bg-white border border-neutral-200 hover:border-neutral-900 transition-colors group"
            >
              <div className="text-xs font-semibold text-neutral-900 group-hover:text-sky-800">{s.label}</div>
              <div className="text-[11px] text-neutral-500 mt-0.5">{s.tag}</div>
              <div className="text-[10px] font-mono text-neutral-400 mt-1.5">{s.rows} rows</div>
            </button>
          ))}
        </div>
      </div>

      {/* Dataset Preview Table */}
      {datasetSession && (
        <div className="bg-white border border-neutral-200 rounded-[4px] p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 mb-4 border-b border-neutral-200">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-[3px] bg-neutral-100 border border-neutral-200 text-neutral-700 flex items-center justify-center">
                <Table2 className="w-4 h-4" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-neutral-900 font-mono">
                    {datasetSession.train_filename}
                  </h3>
                  <span className="px-2 py-0.5 rounded-[2px] text-[10px] font-mono font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200">
                    {datasetSession.mode === "dual" ? "2 DATASETS" : "1 DATASET"}
                  </span>
                </div>
                <p className="text-xs text-neutral-500 mt-0.5 font-mono">
                  {datasetSession.train_info.rows} rows × {datasetSession.train_info.columns_count} cols ·{" "}
                  {datasetSession.train_info.total_missing} missing cells
                  {datasetSession.test_info &&
                    ` · test: ${datasetSession.test_info.rows} rows × ${datasetSession.test_info.columns_count} cols`}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              {datasetSession.test_info && (
                <div className="inline-flex border border-neutral-300 rounded-[3px] overflow-hidden text-xs bg-neutral-50">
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
                className="px-4 py-2 rounded-[3px] bg-sky-700 text-white text-xs font-semibold hover:bg-sky-800 transition-colors"
              >
                Configure Output &amp; Features →
              </button>
            </div>
          </div>

          <div className="overflow-x-auto border border-neutral-200 rounded-[3px]">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-neutral-50 border-b border-neutral-200">
                <tr>
                  {activePreview?.columns.map((c) => (
                    <th key={c.name} className="px-3 py-2 font-semibold text-neutral-800 whitespace-nowrap border-r border-neutral-100 last:border-r-0">
                      <div>{c.name}</div>
                      <div className="text-[10px] font-normal text-neutral-400 font-mono">{c.inferred_type}</div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 font-mono">
                {activePreview?.preview.slice(0, 8).map((row, idx) => (
                  <tr key={idx} className="hover:bg-neutral-50">
                    {activePreview.columns.map((c) => (
                      <td key={c.name} className="px-3 py-1.5 text-neutral-600 whitespace-nowrap max-w-[180px] truncate border-r border-neutral-100 last:border-r-0">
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
      )}
    </div>
  );
}
