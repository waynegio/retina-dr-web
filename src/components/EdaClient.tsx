"use client";

import { useState } from "react";
import edaData from "@/data/eda.json";

type SplitKey = "all" | "train" | "valid" | "test";

const SPLIT_OPTIONS: { key: SplitKey; label: string }[] = [
  { key: "all", label: "All Splits (13,673)" },
  { key: "train", label: "Train (6,835)" },
  { key: "valid", label: "Validation (2,733)" },
  { key: "test", label: "Test (4,105)" },
];

export function EdaClient() {
  const [split, setSplit] = useState<SplitKey>("all");

  const counts =
    split === "all" ? edaData.totalCounts : edaData.splits[split].counts;
  const total =
    split === "all" ? edaData.totalImages : edaData.splits[split].total;
  const maxCount = Math.max(...counts);

  return (
    <div className="space-y-10">
      <div className="space-y-2 border-b border-[var(--border)] pb-6">
        <h1 className="text-2xl font-bold tracking-tight text-[var(--ink)] sm:text-3xl">
          DDR Dataset Exploratory Analysis
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-[var(--ink-muted)]">
          Distribution and representative specimens from the 13,673 fundus photographs in the DDR
          dataset, pre-cropped and square-padded to {edaData.cacheResolution}×
          {edaData.cacheResolution}px.
        </p>
      </div>

      {/* Split Selector + Class Imbalance Chart */}
      <section className="rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-6 space-y-5">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-bold text-[var(--ink)]">
              How many fundus images belong to each DR grade?
            </h2>
            <p className="text-xs text-[var(--ink-muted)]">
              Severe class imbalance motivates WeightedRandomSampler during training.
            </p>
          </div>
          <div
            role="group"
            aria-label="Dataset split filter"
            className="flex flex-wrap gap-1.5"
          >
            {SPLIT_OPTIONS.map((opt) => {
              const active = split === opt.key;
              return (
                <button
                  key={opt.key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setSplit(opt.key)}
                  className={`min-h-[44px] rounded-[4px] border px-3 text-xs font-semibold transition-colors ${
                    active
                      ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                      : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--surface-alt)]"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="space-y-3 pt-1">
          {edaData.classNames.map((name, idx) => {
            const c = counts[idx];
            const pct = (c / total) * 100;
            const barWidth = (c / maxCount) * 100;
            return (
              <div key={name} className="grid items-center gap-2 sm:grid-cols-12 sm:gap-4">
                <div className="flex items-center justify-between text-sm sm:col-span-3">
                  <span className="font-semibold text-[var(--ink)]">
                    {idx}. {name}
                  </span>
                  <span className="font-mono-tabular text-xs text-[var(--ink-muted)] sm:hidden">
                    {c.toLocaleString()} ({pct.toFixed(1)}%)
                  </span>
                </div>
                <div className="sm:col-span-7">
                  <div className="h-5 w-full overflow-hidden rounded-[2px] bg-[var(--surface-alt)]">
                    <div
                      className="h-full transition-[width]"
                      style={{
                        width: `${Math.max(1, barWidth)}%`,
                        backgroundColor: idx === 5 ? "var(--accent)" : "var(--teal)",
                      }}
                    />
                  </div>
                </div>
                <div className="hidden text-right font-mono-tabular text-xs text-[var(--ink)] sm:col-span-2 sm:block">
                  {c.toLocaleString()} ({pct.toFixed(1)}%)
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Split Comparison Table */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-[var(--ink)]">
          Train, Validation, and Test Split Breakdown
        </h2>
        <div className="overflow-x-auto rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-alt)] text-xs uppercase text-[var(--ink-muted)]">
              <tr>
                <th className="px-4 py-3 font-semibold">Class</th>
                <th className="px-4 py-3 font-semibold">Train</th>
                <th className="px-4 py-3 font-semibold">Valid</th>
                <th className="px-4 py-3 font-semibold">Test</th>
                <th className="px-4 py-3 font-semibold">Total</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {edaData.classNames.map((name, idx) => (
                <tr key={name} className="hover:bg-[var(--surface-alt)]/50">
                  <td className="px-4 py-2.5 font-medium text-[var(--ink)]">
                    {idx}. {name}
                  </td>
                  <td className="font-mono-tabular px-4 py-2.5">
                    {edaData.splits.train.counts[idx].toLocaleString()}
                  </td>
                  <td className="font-mono-tabular px-4 py-2.5">
                    {edaData.splits.valid.counts[idx].toLocaleString()}
                  </td>
                  <td className="font-mono-tabular px-4 py-2.5">
                    {edaData.splits.test.counts[idx].toLocaleString()}
                  </td>
                  <td className="font-mono-tabular px-4 py-2.5 font-semibold">
                    {edaData.totalCounts[idx].toLocaleString()}
                  </td>
                </tr>
              ))}
              <tr className="bg-[var(--surface-alt)] font-semibold">
                <td className="px-4 py-2.5">All Classes</td>
                <td className="font-mono-tabular px-4 py-2.5">
                  {edaData.splits.train.total.toLocaleString()}
                </td>
                <td className="font-mono-tabular px-4 py-2.5">
                  {edaData.splits.valid.total.toLocaleString()}
                </td>
                <td className="font-mono-tabular px-4 py-2.5">
                  {edaData.splits.test.total.toLocaleString()}
                </td>
                <td className="font-mono-tabular px-4 py-2.5">
                  {edaData.totalImages.toLocaleString()}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Representative Samples */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-bold text-[var(--ink)]">
            Preprocessed 512×512 Fundus Specimens (Test Split)
          </h2>
          <p className="text-sm text-[var(--ink-muted)]">
            One held-out test image per grade after connected-component black-border cropping and
            square padding.
          </p>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {edaData.samples.map((sample) => (
            <figure
              key={sample.label}
              className="overflow-hidden rounded-[8px] border border-[var(--border)] bg-[var(--surface)]"
            >
              <div className="flex items-center justify-center bg-[var(--chamber)] p-3">
                <img
                  src={sample.src}
                  alt={`DDR test specimen for Grade ${sample.label}: ${sample.className}`}
                  width={512}
                  height={512}
                  loading="lazy"
                  className="aspect-square w-full max-w-[240px] object-contain"
                />
              </div>
              <figcaption className="flex items-center justify-between border-t border-[var(--border)] px-3.5 py-2.5 text-xs">
                <span className="font-semibold text-[var(--ink)]">
                  {sample.label}. {sample.className}
                </span>
                <span className="font-mono-tabular text-[var(--ink-muted)]">
                  {sample.filename}
                </span>
              </figcaption>
            </figure>
          ))}
        </div>
      </section>
    </div>
  );
}
