import React, { useMemo } from "react";

const PALETTE = [
  "#4f46e5", // indigo-600
  "#0ea5e9", // sky-500
  "#10b981", // emerald-500
  "#f59e0b", // amber-500
  "#ec4899", // pink-500
  "#8b5cf6", // violet-500
  "#14b8a6", // teal-500
  "#f97316", // orange-500
];

export function HorizontalBarCard({ title, subtitle, items, labelKey = "label", valueKey = "value", valueFormatter = (v) => v, color = "#4f46e5" }) {
  if (!items || items.length === 0) return null;
  const maxVal = Math.max(...items.map((d) => Number(d[valueKey]) || 0), 1e-9);

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft">
      <div className="mb-4">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
      </div>
      <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
        {items.map((item, idx) => {
          const val = Number(item[valueKey]) || 0;
          const pct = Math.max(2, Math.min(100, (val / maxVal) * 100));
          return (
            <div key={`${item[labelKey]}-${idx}`} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700 truncate max-w-[68%]" title={String(item[labelKey])}>
                  {item[labelKey]}
                </span>
                <span className="font-mono text-slate-600 tabular-nums">{valueFormatter(val)}</span>
              </div>
              <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full rounded-full transition-all duration-500"
                  style={{ width: `${pct}%`, backgroundColor: color }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function MiniHistogramCard({ title, bins, labelKey = "bin", valueKey = "count", barColor = "#6366f1" }) {
  if (!bins || bins.length === 0) return null;
  const maxCount = Math.max(...bins.map((b) => b[valueKey] || 0), 1);

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-soft">
      <div className="text-xs font-semibold text-slate-800 mb-3 truncate" title={title}>
        {title}
      </div>
      <div className="flex items-end gap-1 h-24 pt-2">
        {bins.map((b, i) => {
          const h = Math.max(4, Math.round(((b[valueKey] || 0) / maxCount) * 100));
          return (
            <div key={i} className="flex-1 flex flex-col items-center group relative h-full justify-end">
              <div
                className="w-full rounded-t transition-all duration-300 hover:opacity-80"
                style={{ height: `${h}%`, backgroundColor: barColor }}
                title={`${b[labelKey]}: ${b[valueKey]}`}
              />
            </div>
          );
        })}
      </div>
      <div className="flex justify-between text-[10px] text-slate-400 mt-1.5 font-mono">
        <span>{bins[0]?.[labelKey]}</span>
        <span>{bins[bins.length - 1]?.[labelKey]}</span>
      </div>
    </div>
  );
}

export function CorrelationHeatmap({ correlation }) {
  if (!correlation || !correlation.columns?.length) return null;
  const { columns, matrix } = correlation;

  const getCellStyle = (val) => {
    const clamped = Math.max(-1, Math.min(1, val));
    if (clamped >= 0) {
      const alpha = clamped * 0.78;
      return {
        backgroundColor: `rgba(79, 70, 229, ${alpha.toFixed(3)})`,
        color: clamped > 0.48 ? "#ffffff" : "#1e293b",
      };
    }
    const alpha = Math.abs(clamped) * 0.72;
    return {
      backgroundColor: `rgba(244, 63, 94, ${alpha.toFixed(3)})`,
      color: Math.abs(clamped) > 0.48 ? "#ffffff" : "#1e293b",
    };
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">Feature Correlation Matrix</h3>
          <p className="text-xs text-slate-500">Pearson correlation across numerical features (-1 to +1)</p>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-rose-400 inline-block" /> Negative
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-indigo-600 inline-block" /> Positive
          </span>
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="border-collapse text-[11px]">
          <thead>
            <tr>
              <th className="p-1.5" />
              {columns.map((c) => (
                <th key={c} className="p-1.5 font-medium text-slate-600 max-w-[78px] truncate" title={c}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {columns.map((rowCol, rIdx) => (
              <tr key={rowCol}>
                <td className="p-1.5 font-medium text-slate-700 text-right max-w-[110px] truncate" title={rowCol}>
                  {rowCol}
                </td>
                {matrix[rIdx].map((val, cIdx) => (
                  <td
                    key={cIdx}
                    className="p-1.5 text-center font-mono border border-white rounded-sm min-w-[44px]"
                    style={getCellStyle(val)}
                    title={`${rowCol} vs ${columns[cIdx]}: ${val}`}
                  >
                    {val.toFixed(2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function ConfusionMatrixCard({ confusionMatrix }) {
  if (!confusionMatrix) return null;
  const { labels, matrix } = confusionMatrix;
  const maxVal = Math.max(...matrix.flat(), 1);
  const total = matrix.flat().reduce((a, b) => a + b, 0) || 1;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft">
      <div className="mb-3">
        <h3 className="text-sm font-semibold text-slate-900">Confusion Matrix</h3>
        <p className="text-xs text-slate-500">Rows = Actual class · Columns = Predicted class</p>
      </div>
      <div className="overflow-x-auto">
        <table className="border-collapse mx-auto text-xs">
          <thead>
            <tr>
              <th className="p-2 text-[11px] text-slate-400 font-normal">Actual \ Pred</th>
              {labels.map((l) => (
                <th key={l} className="p-2 font-semibold text-slate-700 max-w-[90px] truncate" title={l}>
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={labels[rIdx]}>
                <td className="p-2 font-semibold text-slate-700 text-right max-w-[100px] truncate" title={labels[rIdx]}>
                  {labels[rIdx]}
                </td>
                {row.map((count, cIdx) => {
                  const intensity = count / maxVal;
                  const isDiag = rIdx === cIdx;
                  const bg = isDiag
                    ? `rgba(79, 70, 229, ${(0.1 + intensity * 0.78).toFixed(2)})`
                    : count > 0
                    ? `rgba(244, 63, 94, ${(0.08 + intensity * 0.55).toFixed(2)})`
                    : "#f8fafc";
                  const darkText = (isDiag && intensity > 0.52) || (!isDiag && intensity > 0.6);
                  return (
                    <td
                      key={cIdx}
                      className="p-2.5 text-center border border-white rounded-md min-w-[60px]"
                      style={{ backgroundColor: bg, color: darkText ? "#ffffff" : "#0f172a" }}
                    >
                      <div className="font-bold font-mono text-sm">{count}</div>
                      <div className="text-[10px] opacity-80">{((count / total) * 100).toFixed(1)}%</div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function RocCurveCard({ rocCurve }) {
  if (!rocCurve) return null;
  const width = 320;
  const height = 230;
  const pad = 32;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;

  const toPath = (pts) =>
    pts
      .map((p, i) => {
        const x = pad + p.fpr * plotW;
        const y = pad + (1 - p.tpr) * plotH;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft">
      <div className="flex items-center justify-between mb-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">ROC Curve</h3>
          <p className="text-xs text-slate-500">True Positive Rate vs False Positive Rate</p>
        </div>
        <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-indigo-50 text-indigo-700 border border-indigo-200">
          AUC: {rocCurve.auc}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto max-h-60">
        {/* Grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line
              x1={pad}
              y1={pad + (1 - t) * plotH}
              x2={pad + plotW}
              y2={pad + (1 - t) * plotH}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <line
              x1={pad + t * plotW}
              y1={pad}
              x2={pad + t * plotW}
              y2={pad + plotH}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
          </g>
        ))}
        {/* Random baseline */}
        <line
          x1={pad}
          y1={pad + plotH}
          x2={pad + plotW}
          y2={pad}
          stroke="#94a3b8"
          strokeWidth="1.5"
          strokeDasharray="4 4"
        />
        {rocCurve.type === "binary" && rocCurve.points && (
          <path d={toPath(rocCurve.points)} fill="none" stroke="#4f46e5" strokeWidth="2.5" strokeLinecap="round" />
        )}
        {rocCurve.type === "multiclass" &&
          rocCurve.curves?.map((c, idx) => (
            <path
              key={c.label}
              d={toPath(c.points)}
              fill="none"
              stroke={PALETTE[idx % PALETTE.length]}
              strokeWidth="2"
              strokeLinecap="round"
            />
          ))}
        <text x={width / 2} y={height - 6} textAnchor="middle" className="fill-slate-500 text-[10px]">
          False Positive Rate
        </text>
        <text
          x={11}
          y={height / 2}
          textAnchor="middle"
          transform={`rotate(-90, 11, ${height / 2})`}
          className="fill-slate-500 text-[10px]"
        >
          True Positive Rate
        </text>
      </svg>
      {rocCurve.type === "multiclass" && rocCurve.curves?.length > 0 && (
        <div className="flex flex-wrap gap-3 mt-1 justify-center">
          {rocCurve.curves.map((c, idx) => (
            <span key={c.label} className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: PALETTE[idx % PALETTE.length] }} />
              {c.label}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function PcaDecisionBoundaryCard({ boundary }) {
  if (!boundary) return null;
  const { x_min, x_max, y_min, y_max, grid_res, grid, points, class_names, explained_variance } = boundary;
  const size = 280;
  const cellW = size / grid_res;
  const cellH = size / grid_res;

  const toSvgX = (x) => ((x - x_min) / (x_max - x_min || 1)) * size;
  const toSvgY = (y) => size - ((y - y_min) / (y_max - y_min || 1)) * size;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft">
      <div className="flex items-start justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">2D PCA Decision Boundary</h3>
          <p className="text-xs text-slate-500">
            Projected via PCA (PC1: {explained_variance?.[0]}%, PC2: {explained_variance?.[1]}%)
          </p>
        </div>
      </div>

      <div className="flex flex-col sm:flex-row items-center gap-4">
        <svg
          viewBox={`0 0 ${size} ${size}`}
          className="w-64 h-64 rounded-lg border border-slate-200 bg-slate-50 shrink-0"
        >
          {/* Decision regions */}
          {grid.map((row, rIdx) =>
            row.map((clsIdx, cIdx) => {
              const color = PALETTE[clsIdx % PALETTE.length];
              // grid row 0 corresponds to y_min, so flip Y for SVG
              const svgY = size - (rIdx + 1) * cellH;
              return (
                <rect
                  key={`${rIdx}-${cIdx}`}
                  x={cIdx * cellW}
                  y={svgY}
                  width={cellW + 0.6}
                  height={cellH + 0.6}
                  fill={color}
                  fillOpacity={0.18}
                />
              );
            })
          )}
          {/* Test points */}
          {points.map((pt, i) => (
            <circle
              key={i}
              cx={toSvgX(pt.x)}
              cy={toSvgY(pt.y)}
              r={pt.correct ? 3.2 : 4.2}
              fill={PALETTE[pt.true_idx % PALETTE.length]}
              stroke={pt.correct ? "#ffffff" : "#dc2626"}
              strokeWidth={pt.correct ? 1.1 : 2}
            >
              <title>{`Actual: ${pt.true_class} | Predicted: ${pt.pred_class}`}</title>
            </circle>
          ))}
        </svg>

        <div className="space-y-2 text-xs">
          <div className="font-semibold text-slate-700">Classes</div>
          <div className="space-y-1.5">
            {class_names.map((name, idx) => (
              <div key={name} className="flex items-center gap-2 text-slate-600">
                <span className="w-3 h-3 rounded-full shrink-0" style={{ backgroundColor: PALETTE[idx % PALETTE.length] }} />
                <span className="truncate max-w-[140px]">{name}</span>
              </div>
            ))}
          </div>
          <div className="pt-2 border-t border-slate-100 text-[11px] text-slate-500 space-y-1">
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border border-slate-400 bg-indigo-500 inline-block" />
              White border = Correct
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border-2 border-red-600 bg-indigo-500 inline-block" />
              Red ring = Misclassified
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export function RegressionScatterCard({ points }) {
  const bounds = useMemo(() => {
    if (!points || points.length === 0) return null;
    const vals = points.flatMap((p) => [p.actual, p.predicted]);
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    return { min, max: max === min ? min + 1 : max };
  }, [points]);

  if (!bounds) return null;
  const size = 280;
  const pad = 32;
  const plot = size - pad * 2;
  const mapVal = (v) => ((v - bounds.min) / (bounds.max - bounds.min)) * plot;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-soft">
      <div className="mb-3">
        <h3 className="text-sm font-semibold text-slate-900">Actual vs Predicted</h3>
        <p className="text-xs text-slate-500">Dashed diagonal shows ideal predictions (y = x)</p>
      </div>
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[290px] h-auto mx-auto">
        <rect x={pad} y={pad} width={plot} height={plot} fill="#f8fafc" stroke="#e2e8f0" />
        <line x1={pad} y1={pad + plot} x2={pad + plot} y2={pad} stroke="#94a3b8" strokeDasharray="4 4" strokeWidth="1.5" />
        {points.map((pt, i) => (
          <circle
            key={i}
            cx={pad + mapVal(pt.actual)}
            cy={pad + plot - mapVal(pt.predicted)}
            r={3}
            fill="#4f46e5"
            fillOpacity={0.7}
          >
            <title>{`Actual: ${pt.actual}, Predicted: ${pt.predicted}`}</title>
          </circle>
        ))}
        <text x={size / 2} y={size - 6} textAnchor="middle" className="fill-slate-500 text-[10px]">
          Actual Target
        </text>
        <text
          x={11}
          y={size / 2}
          textAnchor="middle"
          transform={`rotate(-90, 11, ${size / 2})`}
          className="fill-slate-500 text-[10px]"
        >
          Predicted
        </text>
      </svg>
    </div>
  );
}

