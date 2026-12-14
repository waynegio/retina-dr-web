"use client";

import { useState } from "react";
import evaluationData from "@/data/evaluation.json";

interface HistoryPoint {
  epoch: number;
  trainLoss: number | null;
  valLoss: number | null;
  trainAcc: number | null;
  valAcc: number | null;
  trainMacroF1: number | null;
  valMacroF1: number | null;
}

function CurveChart({
  title,
  history,
  trainKey,
  valKey,
  yMin,
  yMax,
}: {
  title: string;
  history: HistoryPoint[];
  trainKey: keyof HistoryPoint;
  valKey: keyof HistoryPoint;
  yMin: number;
  yMax: number;
}) {
  const width = 360;
  const height = 200;
  const padL = 38;
  const padR = 12;
  const padT = 12;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxEpoch = Math.max(...history.map((h) => h.epoch), 1);
  const toX = (ep: number) => padL + ((ep - 1) / Math.max(maxEpoch - 1, 1)) * plotW;
  const toY = (val: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, val));
    return padT + (1 - (clamped - yMin) / (yMax - yMin)) * plotH;
  };

  const buildPath = (key: keyof HistoryPoint) => {
    const pts: string[] = [];
    for (const h of history) {
      const v = h[key];
      if (typeof v !== "number") continue;
      pts.push(`${pts.length === 0 ? "M" : "L"}${toX(h.epoch).toFixed(1)},${toY(v).toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const yTicks = [yMin, (yMin + yMax) / 2, yMax];

  return (
    <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-4">
      <div className="mb-2 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-[var(--ink)]">{title}</h3>
        <div className="flex items-center gap-3 text-xs text-[var(--ink-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 bg-[var(--accent)]" />
            Train
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-[var(--teal)]" />
            Val
          </span>
        </div>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full"
        role="img"
        aria-label={`${title} across ${maxEpoch} epochs`}
      >
        {yTicks.map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="#E5E0D5"
                strokeWidth="1"
              />
              <text
                x={padL - 6}
                y={y + 3.5}
                textAnchor="end"
                fontSize="10"
                fill="#4B5563"
                className="font-mono-tabular"
              >
                {tick.toFixed(1)}
              </text>
            </g>
          );
        })}
        <text
          x={padL}
          y={height - 6}
          fontSize="10"
          fill="#4B5563"
          className="font-mono-tabular"
        >
          Ep 1
        </text>
        <text
          x={width - padR}
          y={height - 6}
          textAnchor="end"
          fontSize="10"
          fill="#4B5563"
          className="font-mono-tabular"
        >
          Ep {maxEpoch}
        </text>
        <path
          d={buildPath(trainKey)}
          fill="none"
          stroke="var(--accent)"
          strokeWidth="2"
        />
        <path
          d={buildPath(valKey)}
          fill="none"
          stroke="var(--teal)"
          strokeWidth="2"
          strokeDasharray="4 3"
        />
      </svg>
    </div>
  );
}

export function EvaluationClient() {
  const experiments = evaluationData.experiments;
  const [activeId, setActiveId] = useState<string>("e2");
  const [cmMode, setCmMode] = useState<"norm" | "counts">("norm");

  const active = experiments.find((e) => e.id === activeId) ?? experiments[1];

  return (
    <div className="space-y-10">
      <div className="space-y-2 border-b border-[var(--border)] pb-6">
        <h1 className="text-2xl font-bold tracking-tight text-[var(--ink)] sm:text-3xl">
          Model Evaluation (Held-Out Test Set, n = 4,105)
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-[var(--ink-muted)]">
          Side-by-side comparison of E1 through E4 (seed 42) across test accuracy, macro-F1,
          macro-AUC, and quadratic weighted kappa (QWK) on grades 0 to 4.
        </p>
      </div>

      {/* Overall E1-E4 Comparison */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-[var(--ink)]">
          How do the four architectures compare on the test split?
        </h2>
        <div className="overflow-x-auto rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-alt)] text-xs uppercase text-[var(--ink-muted)]">
              <tr>
                <th className="px-4 py-3 font-semibold">Model</th>
                <th className="px-4 py-3 font-semibold">Best Ep</th>
                <th className="px-4 py-3 font-semibold">Test Acc</th>
                <th className="px-4 py-3 font-semibold">Macro-F1</th>
                <th className="px-4 py-3 font-semibold">Weighted-F1</th>
                <th className="px-4 py-3 font-semibold">Macro-AUC</th>
                <th className="px-4 py-3 font-semibold">QWK (0–4)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {experiments.map((exp) => {
                const selected = exp.id === active.id;
                return (
                  <tr
                    key={exp.id}
                    className={
                      selected ? "bg-[var(--surface-alt)]/70" : "hover:bg-[var(--surface-alt)]/40"
                    }
                  >
                    <td className="px-4 py-2.5">
                      <button
                        type="button"
                        onClick={() => setActiveId(exp.id)}
                        className="min-h-[36px] text-left font-semibold text-[var(--ink)] underline decoration-[var(--border)] underline-offset-4 hover:text-[var(--accent)] hover:decoration-[var(--accent)]"
                      >
                        {exp.label}
                      </button>
                    </td>
                    <td className="font-mono-tabular px-4 py-2.5">{exp.metrics.best_epoch}</td>
                    <td className="font-mono-tabular px-4 py-2.5">
                      {(exp.metrics.test_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="font-mono-tabular px-4 py-2.5">
                      {exp.metrics.test_macro_f1.toFixed(4)}
                    </td>
                    <td className="font-mono-tabular px-4 py-2.5">
                      {exp.metrics.test_weighted_f1.toFixed(4)}
                    </td>
                    <td className="font-mono-tabular px-4 py-2.5">
                      {exp.metrics.test_macro_auc_ovr.toFixed(4)}
                    </td>
                    <td className="font-mono-tabular px-4 py-2.5">
                      {exp.metrics.test_qwk_grade0_4.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Model Deep-Dive Selector */}
      <section className="space-y-6">
        <div className="flex flex-col gap-3 border-b border-[var(--border)] pb-4 sm:flex-row sm:items-center sm:justify-between">
          <h2 className="text-lg font-bold text-[var(--ink)]">
            Detailed Diagnostics: {active.label}
          </h2>
          <div role="tablist" aria-label="Select model for diagnostics" className="flex flex-wrap gap-1.5">
            {experiments.map((exp) => {
              const isSelected = exp.id === active.id;
              return (
                <button
                  key={exp.id}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  onClick={() => setActiveId(exp.id)}
                  className={`min-h-[44px] rounded-[4px] border px-3.5 text-xs font-semibold transition-colors ${
                    isSelected
                      ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                      : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--surface-alt)]"
                  }`}
                >
                  {exp.id.toUpperCase()}
                </button>
              );
            })}
          </div>
        </div>

        {/* Training Curves */}
        <div className="grid gap-4 md:grid-cols-3">
          <CurveChart
            title="Loss by Epoch"
            history={active.history}
            trainKey="trainLoss"
            valKey="valLoss"
            yMin={0.2}
            yMax={1.8}
          />
          <CurveChart
            title="Accuracy by Epoch"
            history={active.history}
            trainKey="trainAcc"
            valKey="valAcc"
            yMin={0.2}
            yMax={1.0}
          />
          <CurveChart
            title="Macro-F1 by Epoch"
            history={active.history}
            trainKey="trainMacroF1"
            valKey="valMacroF1"
            yMin={0.2}
            yMax={1.0}
          />
        </div>

        {/* Per-Class Report + Confusion Matrix */}
        <div className="grid gap-8 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-5">
            <h3 className="text-base font-bold text-[var(--ink)]">
              Per-Class Precision, Recall &amp; F1
            </h3>
            <div className="overflow-x-auto rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-[var(--border)] bg-[var(--surface-alt)] text-xs uppercase text-[var(--ink-muted)]">
                  <tr>
                    <th className="px-3.5 py-2.5 font-semibold">Class</th>
                    <th className="px-3.5 py-2.5 font-semibold">Prec</th>
                    <th className="px-3.5 py-2.5 font-semibold">Rec</th>
                    <th className="px-3.5 py-2.5 font-semibold">F1</th>
                    <th className="px-3.5 py-2.5 font-semibold">N</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]">
                  {active.perClass.map((row) => (
                    <tr key={row.className}>
                      <td className="px-3.5 py-2 font-medium text-[var(--ink)]">
                        {row.className}
                      </td>
                      <td className="font-mono-tabular px-3.5 py-2">
                        {row.precision.toFixed(3)}
                      </td>
                      <td className="font-mono-tabular px-3.5 py-2">
                        {row.recall.toFixed(3)}
                      </td>
                      <td className="font-mono-tabular px-3.5 py-2 font-semibold">
                        {row.f1.toFixed(3)}
                      </td>
                      <td className="font-mono-tabular px-3.5 py-2 text-[var(--ink-muted)]">
                        {row.support}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="space-y-3 lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-bold text-[var(--ink)]">
                Test Confusion Matrix (Actual vs Predicted)
              </h3>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  aria-pressed={cmMode === "norm"}
                  onClick={() => setCmMode("norm")}
                  className={`min-h-[44px] rounded-[4px] border px-3 text-xs font-semibold ${
                    cmMode === "norm"
                      ? "border-[var(--ink)] bg-[var(--ink)] text-white"
                      : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink)]"
                  }`}
                >
                  Row %
                </button>
                <button
                  type="button"
                  aria-pressed={cmMode === "counts"}
                  onClick={() => setCmMode("counts")}
                  className={`min-h-[44px] rounded-[4px] border px-3 text-xs font-semibold ${
                    cmMode === "counts"
                      ? "border-[var(--ink)] bg-[var(--ink)] text-white"
                      : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink)]"
                  }`}
                >
                  Counts
                </button>
              </div>
            </div>

            <div className="overflow-x-auto rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
              <table className="w-full text-center text-xs">
                <thead className="border-b border-[var(--border)] bg-[var(--surface-alt)] text-[var(--ink-muted)]">
                  <tr>
                    <th className="px-2.5 py-2 text-left font-semibold">Actual \ Pred</th>
                    {evaluationData.classNames.map((cname) => (
                      <th key={cname} className="px-2 py-2 font-semibold">
                        {cname}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]">
                  {evaluationData.classNames.map((cname, i) => (
                    <tr key={cname}>
                      <th className="bg-[var(--surface-alt)]/50 px-2.5 py-2 text-left font-semibold text-[var(--ink)]">
                        {cname}
                      </th>
                      {evaluationData.classNames.map((_, j) => {
                        const normVal = active.confusionMatrixNorm[i][j];
                        const countVal = active.confusionMatrixCounts[i][j];
                        let bg = "#FFFFFF";
                        let fg = "#4B5563";
                        if (normVal >= 0.65) {
                          bg = "#0F6E6E";
                          fg = "#FFFFFF";
                        } else if (normVal >= 0.3) {
                          bg = "#CBE4E4";
                          fg = "#141A21";
                        } else if (normVal > 0) {
                          bg = "#EEF6F6";
                          fg = "#141A21";
                        }
                        return (
                          <td
                            key={j}
                            className="font-mono-tabular px-2 py-2.5"
                            style={{
                              backgroundColor: bg,
                              color: fg,
                              fontWeight: i === j ? 600 : 400,
                            }}
                          >
                            {cmMode === "norm" ? normVal.toFixed(2) : countVal}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
