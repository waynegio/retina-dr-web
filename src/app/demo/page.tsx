"use client";

import { useEffect, useRef, useState } from "react";
import edaData from "@/data/eda.json";
import evaluationData from "@/data/evaluation.json";
import { runOnnxClassification } from "@/lib/onnxInference";
import { preprocessImageFile, type PreprocessedImage } from "@/lib/preprocess";

type Status = "empty" | "loading" | "ready" | "error";

const CLASS_NOTES = [
  "No visible diabetic retinopathy lesions detected.",
  "Mild NPDR (microaneurysms). Note: Mild is the hardest class in test benchmarks (F1 ~0.32–0.37).",
  "Moderate NPDR. Recommend clinical review.",
  "Severe NPDR. High risk of progression; prompt ophthalmologist review recommended.",
  "Proliferative DR (PDR). Urgent specialist evaluation recommended.",
  "Image flagged as Ungradable due to blur, poor illumination, or artifacts. Retake recommended.",
];

export default function DemoPage() {
  const experiments = evaluationData.experiments;
  const [selectedModelId, setSelectedModelId] = useState<string>("e2");
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [sourceName, setSourceName] = useState<string>("");
  const [status, setStatus] = useState<Status>("empty");
  const [statusDetail, setStatusDetail] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [preprocessed, setPreprocessed] = useState<PreprocessedImage | null>(null);
  const [probabilities, setProbabilities] = useState<number[] | null>(null);
  const [predictedIndex, setPredictedIndex] = useState<number | null>(null);
  const [timings, setTimings] = useState<{ loadMs: number; inferenceMs: number } | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);

  const activeModel = experiments.find((e) => e.id === selectedModelId) ?? experiments[1];

  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  async function analyzeSource(url: string, label: string, modelId = selectedModelId) {
    const model = experiments.find((e) => e.id === modelId) ?? experiments[1];
    setSourceUrl(url);
    setSourceName(label);
    setStatus("loading");
    setErrorMsg("");
    setProbabilities(null);
    setPredictedIndex(null);

    try {
      setStatusDetail(`Preprocessing fundus image to ${model.inputSize}x${model.inputSize}...`);
      const prep = await preprocessImageFile(url, model.inputSize);
      setPreprocessed(prep);

      const mb = (model.onnxSizeBytes / (1024 * 1024)).toFixed(1);
      setStatusDetail(`Loading ${model.label} (${mb} MB ONNX) and running inference...`);
      const res = await runOnnxClassification(
        model.id,
        model.onnxPath,
        prep.tensorData,
        model.inputSize
      );
      setProbabilities(res.probabilities);
      setPredictedIndex(res.predictedIndex);
      setTimings({ loadMs: res.loadMs, inferenceMs: res.inferenceMs });
      setStatus("ready");
      setStatusDetail("");
    } catch (err) {
      setStatus("error");
      setStatusDetail("");
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Inference failed. Verify the image format and try again."
      );
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("error");
      setErrorMsg("Please select a valid PNG or JPEG image file.");
      return;
    }
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const objUrl = URL.createObjectURL(file);
    objectUrlRef.current = objUrl;
    void analyzeSource(objUrl, file.name);
  }

  function handleModelChange(nextId: string) {
    setSelectedModelId(nextId);
    if (sourceUrl) {
      void analyzeSource(sourceUrl, sourceName, nextId);
    }
  }

  function handleClear() {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    if (fileInputRef.current) fileInputRef.current.value = "";
    setSourceUrl(null);
    setSourceName("");
    setPreprocessed(null);
    setProbabilities(null);
    setPredictedIndex(null);
    setTimings(null);
    setErrorMsg("");
    setStatus("empty");
  }

  return (
    <div className="space-y-8">
      <div className="space-y-2 border-b border-[var(--border)] pb-6">
        <h1 className="text-2xl font-bold tracking-tight text-[var(--ink)] sm:text-3xl">
          Single-Image Fundus Analysis
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-[var(--ink-muted)]">
          Upload a retinal fundus photograph or select a DDR test specimen below. Preprocessing
          (black-border cropping, square padding, and ImageNet normalization) and ONNX inference
          execute locally in your browser.
        </p>
      </div>

      <div className="grid gap-8 lg:grid-cols-12">
        {/* Controls & Image Input */}
        <section className="space-y-5 lg:col-span-5">
          <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 space-y-4">
            <div>
              <label
                htmlFor="model-select"
                className="block text-sm font-semibold text-[var(--ink)]"
              >
                Model Checkpoint (E1–E4)
              </label>
              <select
                id="model-select"
                value={selectedModelId}
                onChange={(e) => handleModelChange(e.target.value)}
                disabled={status === "loading"}
                className="mt-1.5 min-h-[44px] w-full rounded-[4px] border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-sm text-[var(--ink)]"
              >
                {experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.label} ({(exp.onnxSizeBytes / (1024 * 1024)).toFixed(1)} MB)
                  </option>
                ))}
              </select>
              <p className="mt-1.5 font-mono-tabular text-xs text-[var(--ink-muted)]">
                Input: {activeModel.inputSize}×{activeModel.inputSize} · Test Acc:{" "}
                {(activeModel.metrics.test_accuracy * 100).toFixed(2)}% · QWK:{" "}
                {activeModel.metrics.test_qwk_grade0_4.toFixed(4)}
              </p>
            </div>

            <div className="border-t border-[var(--border)] pt-4">
              <label
                htmlFor="fundus-file"
                className="block text-sm font-semibold text-[var(--ink)]"
              >
                Upload Fundus Image
              </label>
              <input
                ref={fileInputRef}
                id="fundus-file"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={handleFileChange}
                disabled={status === "loading"}
                className="mt-2 block w-full text-sm text-[var(--ink-muted)] file:mr-3 file:min-h-[44px] file:cursor-pointer file:rounded-[4px] file:border file:border-[var(--border)] file:bg-[var(--surface-alt)] file:px-4 file:py-2 file:text-sm file:font-semibold file:text-[var(--ink)] hover:file:bg-[var(--border)]"
              />
              {sourceUrl && (
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={status === "loading"}
                  className="mt-3 inline-flex min-h-[44px] items-center rounded-[4px] border border-[var(--border)] bg-[var(--surface)] px-3.5 text-sm font-medium text-[var(--ink)] hover:bg-[var(--surface-alt)]"
                >
                  Clear Current Image
                </button>
              )}
            </div>
          </div>

          <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 space-y-3">
            <h2 className="text-sm font-semibold text-[var(--ink)]">
              Or Test With a DDR Split Sample
            </h2>
            <p className="text-xs text-[var(--ink-muted)]">
              Real images from the held-out DDR test set, one per ground-truth class:
            </p>
            <div className="grid grid-cols-3 gap-2">
              {edaData.samples.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  disabled={status === "loading"}
                  onClick={() =>
                    void analyzeSource(sample.src, `${sample.className} (${sample.filename})`)
                  }
                  className="group flex flex-col items-center rounded-[4px] border border-[var(--border)] bg-[var(--surface)] p-2 text-left transition-colors hover:border-[var(--accent)] disabled:opacity-50"
                >
                  <img
                    src={sample.src}
                    alt={`Sample fundus image: ${sample.className}`}
                    width={96}
                    height={96}
                    className="aspect-square w-full rounded bg-[var(--chamber)] object-contain"
                  />
                  <span className="mt-1.5 w-full truncate text-center text-xs font-medium text-[var(--ink)] group-hover:text-[var(--accent)]">
                    {sample.label}: {sample.className}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* Preview & Prediction Output */}
        <section className="lg:col-span-7">
          {status === "empty" && (
            <div className="flex min-h-[360px] flex-col items-center justify-center rounded-[8px] border border-dashed border-[var(--border)] bg-[var(--surface)] p-8 text-center">
              <h2 className="text-base font-semibold text-[var(--ink)]">
                No Fundus Image Selected
              </h2>
              <p className="mt-1.5 max-w-md text-sm text-[var(--ink-muted)]">
                Upload a PNG or JPEG retinal image on the left, or click any of the 6 DDR test
                specimens to run {activeModel.label} in your browser.
              </p>
            </div>
          )}

          {status === "loading" && (
            <div
              role="status"
              aria-live="polite"
              className="flex min-h-[360px] flex-col items-center justify-center rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-8 text-center"
            >
              <div className="h-7 w-7 animate-spin rounded-full border-2 border-[var(--border)] border-t-[var(--accent)]" />
              <p className="mt-4 text-sm font-semibold text-[var(--ink)]">Running Analysis</p>
              <p className="mt-1 text-xs text-[var(--ink-muted)]">{statusDetail}</p>
            </div>
          )}

          {status === "error" && (
            <div
              role="alert"
              className="rounded-[8px] border border-[var(--accent)] bg-[var(--surface)] p-6 space-y-3"
            >
              <h2 className="text-base font-semibold text-[var(--accent)]">
                Analysis Could Not Complete
              </h2>
              <p className="text-sm text-[var(--ink)]">{errorMsg}</p>
              <button
                type="button"
                onClick={handleClear}
                className="inline-flex min-h-[44px] items-center rounded-[4px] border border-[var(--border)] bg-[var(--surface-alt)] px-4 text-sm font-semibold text-[var(--ink)] hover:bg-[var(--border)]"
              >
                Reset Viewer
              </button>
            </div>
          )}

          {status === "ready" && probabilities && predictedIndex !== null && preprocessed && (
            <div className="space-y-5">
              {/* Predicted Diagnosis Summary */}
              <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 space-y-3">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <p className="text-xs font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                      Predicted Grade ({activeModel.label})
                    </p>
                    <h2 className="mt-0.5 text-2xl font-bold text-[var(--ink)]">
                      Grade {predictedIndex}: {edaData.classNames[predictedIndex]}
                    </h2>
                  </div>
                  <div className="font-mono-tabular text-right">
                    <span className="text-2xl font-bold text-[var(--accent)]">
                      {(probabilities[predictedIndex] * 100).toFixed(1)}%
                    </span>
                    <div className="text-xs text-[var(--ink-muted)]">confidence</div>
                  </div>
                </div>

                {predictedIndex === 5 ? (
                  <div className="rounded-[4px] border border-[var(--warn-border)] bg-[var(--warn-bg)] px-3.5 py-2.5 text-sm font-medium text-[var(--warn-ink)]">
                    Quality Warning: {CLASS_NOTES[5]}
                  </div>
                ) : (
                  <p className="text-sm text-[var(--ink-muted)]">{CLASS_NOTES[predictedIndex]}</p>
                )}

                <div className="flex flex-wrap gap-x-6 gap-y-1 border-t border-[var(--border)] pt-3 font-mono-tabular text-xs text-[var(--ink-muted)]">
                  <span>Source: {sourceName}</span>
                  <span>
                    Original: {preprocessed.originalWidth}×{preprocessed.originalHeight}
                  </span>
                  {timings && (
                    <span>
                      Load: {timings.loadMs.toFixed(0)}ms · Inference:{" "}
                      {timings.inferenceMs.toFixed(0)}ms
                    </span>
                  )}
                </div>
              </div>

              {/* Side-by-side Original vs Preprocessed 512px */}
              <div className="grid gap-4 sm:grid-cols-2">
                <figure className="overflow-hidden rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
                  <div className="flex items-center justify-center bg-[var(--chamber)] p-3">
                    {sourceUrl && (
                      <img
                        src={sourceUrl}
                        alt="Original uploaded fundus image"
                        width={300}
                        height={300}
                        className="aspect-square w-full max-w-[240px] object-contain"
                      />
                    )}
                  </div>
                  <figcaption className="border-t border-[var(--border)] px-3 py-2 text-xs text-[var(--ink-muted)]">
                    Original Input ({preprocessed.originalWidth}×{preprocessed.originalHeight})
                  </figcaption>
                </figure>

                <figure className="overflow-hidden rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
                  <div className="flex items-center justify-center bg-[var(--chamber)] p-3">
                    <img
                      src={preprocessed.previewDataUrl}
                      alt="Cropped and square-padded fundus image fed to ONNX model"
                      width={512}
                      height={512}
                      className="aspect-square w-full max-w-[240px] object-contain"
                    />
                  </div>
                  <figcaption className="border-t border-[var(--border)] px-3 py-2 text-xs text-[var(--ink-muted)]">
                    Cropped &amp; Square-Padded ({activeModel.inputSize}×{activeModel.inputSize}{" "}
                    tensor)
                  </figcaption>
                </figure>
              </div>

              {/* 6-Class Probability Bars */}
              <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 space-y-3">
                <h3 className="text-sm font-semibold text-[var(--ink)]">
                  Class Probability Distribution
                </h3>
                <div className="space-y-2.5">
                  {edaData.classNames.map((name, idx) => {
                    const pct = probabilities[idx] * 100;
                    const isTop = idx === predictedIndex;
                    return (
                      <div key={name} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span
                            className={
                              isTop
                                ? "font-semibold text-[var(--ink)]"
                                : "font-medium text-[var(--ink-muted)]"
                            }
                          >
                            {idx}. {name}
                          </span>
                          <span className="font-mono-tabular font-semibold text-[var(--ink)]">
                            {pct.toFixed(2)}%
                          </span>
                        </div>
                        <div className="h-2.5 w-full overflow-hidden rounded-[2px] bg-[var(--surface-alt)]">
                          <div
                            className="h-full transition-[width]"
                            style={{
                              width: `${Math.max(0.5, pct)}%`,
                              backgroundColor: isTop ? "var(--accent)" : "var(--teal)",
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
