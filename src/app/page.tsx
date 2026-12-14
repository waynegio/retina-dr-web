import Link from "next/link";
import edaData from "@/data/eda.json";
import evaluationData from "@/data/evaluation.json";

const GRADE_DESCRIPTIONS = [
  "No visible diabetic retinopathy lesions.",
  "Microaneurysms only.",
  "More than microaneurysms, less than severe NPDR.",
  "Extensive intraretinal hemorrhages, venous beading, or IRMA.",
  "Proliferative DR: neovascularization or vitreous hemorrhage.",
  "Insufficient image quality for reliable clinical grading.",
];

export default function HomePage() {
  const heroSample = edaData.samples[2];
  const e2 = evaluationData.experiments.find((e) => e.id === "e2")!;
  const e4 = evaluationData.experiments.find((e) => e.id === "e4")!;

  return (
    <div className="space-y-12">
      <section className="grid gap-8 border-b border-[var(--border)] pb-10 lg:grid-cols-12 lg:items-center">
        <div className="space-y-5 lg:col-span-7">
          <p className="font-mono-tabular text-xs font-medium uppercase tracking-wider text-[var(--accent)]">
            DDR Dataset · 6-Class Fundus Screening · Browser ONNX
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-[var(--ink)] sm:text-4xl">
            Diabetic Retinopathy Grading in Your Browser
          </h1>
          <p className="max-w-2xl text-base leading-relaxed text-[var(--ink-muted)]">
            Run four trained convolutional models (DenseNet-121 and EfficientNet-B3 at 300px and
            512px) directly on retinal fundus images using{" "}
            <span className="font-mono-tabular text-sm text-[var(--ink)]">onnxruntime-web</span>.
            Images stay on your device during preprocessing and inference.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Link
              href="/demo"
              className="inline-flex min-h-[44px] items-center justify-center rounded-[8px] bg-[var(--accent)] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[var(--accent-hover)]"
            >
              Analyze a Fundus Image
            </Link>
            <Link
              href="/evaluation"
              className="inline-flex min-h-[44px] items-center justify-center rounded-[8px] border border-[var(--border)] bg-[var(--surface)] px-5 py-2.5 text-sm font-semibold text-[var(--ink)] transition-colors hover:bg-[var(--surface-alt)]"
            >
              Compare E1–E4 Metrics
            </Link>
          </div>
        </div>

        <div className="lg:col-span-5">
          <div className="overflow-hidden rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
            <div className="flex items-center justify-center bg-[var(--chamber)] p-4">
              <img
                src={heroSample.src}
                alt={`DDR test split fundus specimen labeled ${heroSample.className}`}
                width={512}
                height={512}
                fetchPriority="high"
                className="aspect-square w-full max-w-[300px] rounded object-contain"
              />
            </div>
            <div className="grid grid-cols-3 divide-x divide-[var(--border)] border-t border-[var(--border)] bg-[var(--surface)] text-center">
              <div className="p-3">
                <div className="font-mono-tabular text-lg font-semibold text-[var(--ink)]">
                  {edaData.totalImages.toLocaleString()}
                </div>
                <div className="text-xs text-[var(--ink-muted)]">DDR Images</div>
              </div>
              <div className="p-3">
                <div className="font-mono-tabular text-lg font-semibold text-[var(--ink)]">
                  {(e2.metrics.test_accuracy * 100).toFixed(2)}%
                </div>
                <div className="text-xs text-[var(--ink-muted)]">Best Acc (E2)</div>
              </div>
              <div className="p-3">
                <div className="font-mono-tabular text-lg font-semibold text-[var(--ink)]">
                  {e4.metrics.test_qwk_grade0_4.toFixed(4)}
                </div>
                <div className="text-xs text-[var(--ink-muted)]">Best QWK (E4)</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="grid gap-8 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-6">
          <h2 className="text-xl font-bold tracking-tight text-[var(--ink)]">
            Four Models, One Standardized Pipeline
          </h2>
          <p className="text-sm leading-relaxed text-[var(--ink-muted)]">
            Every model uses identical black-border connected-component cropping, square padding,
            and ImageNet normalization before inference. Higher 512px input resolution improved
            test accuracy by roughly 5 to 7 percentage points over 300px.
          </p>
          <div className="overflow-x-auto rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[var(--border)] bg-[var(--surface-alt)] text-xs uppercase text-[var(--ink-muted)]">
                <tr>
                  <th className="px-3.5 py-2.5 font-semibold">Experiment</th>
                  <th className="px-3.5 py-2.5 font-semibold">Test Acc</th>
                  <th className="px-3.5 py-2.5 font-semibold">Macro-F1</th>
                  <th className="px-3.5 py-2.5 font-semibold">QWK (0–4)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {evaluationData.experiments.map((exp) => (
                  <tr key={exp.id} className="hover:bg-[var(--surface-alt)]/50">
                    <td className="px-3.5 py-2.5 font-medium text-[var(--ink)]">{exp.label}</td>
                    <td className="font-mono-tabular px-3.5 py-2.5">
                      {(exp.metrics.test_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="font-mono-tabular px-3.5 py-2.5">
                      {exp.metrics.test_macro_f1.toFixed(4)}
                    </td>
                    <td className="font-mono-tabular px-3.5 py-2.5">
                      {exp.metrics.test_qwk_grade0_4.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="space-y-4 lg:col-span-6">
          <h2 className="text-xl font-bold tracking-tight text-[var(--ink)]">
            Six DDR Classification Targets
          </h2>
          <p className="text-sm leading-relaxed text-[var(--ink-muted)]">
            Grades 0 through 4 follow clinical diabetic retinopathy severity, while class 5 flags
            ungradable acquisitions caused by blur, poor illumination, or artifacts.
          </p>
          <ul className="divide-y divide-[var(--border)] rounded-[8px] border border-[var(--border)] bg-[var(--surface)]">
            {edaData.classNames.map((name, idx) => (
              <li key={name} className="flex items-start justify-between gap-4 px-4 py-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono-tabular inline-block rounded bg-[var(--surface-alt)] px-1.5 py-0.5 text-xs font-semibold text-[var(--ink)]">
                      {idx}
                    </span>
                    <span className="text-sm font-semibold text-[var(--ink)]">{name}</span>
                  </div>
                  <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                    {GRADE_DESCRIPTIONS[idx]}
                  </p>
                </div>
                <span className="font-mono-tabular shrink-0 text-xs text-[var(--ink-muted)]">
                  {edaData.splits.test.counts[idx].toLocaleString()} test
                </span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="grid gap-4 border-t border-[var(--border)] pt-8 sm:grid-cols-3">
        <Link
          href="/demo"
          className="group rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 transition-colors hover:border-[var(--accent)]"
        >
          <h3 className="text-base font-semibold text-[var(--ink)] group-hover:text-[var(--accent)]">
            Single-Image Inference
          </h3>
          <p className="mt-1.5 text-sm text-[var(--ink-muted)]">
            Upload a retinal image or pick a test specimen, choose E1–E4, and inspect the cropped
            input and 6-class probabilities.
          </p>
        </Link>
        <Link
          href="/eda"
          className="group rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 transition-colors hover:border-[var(--accent)]"
        >
          <h3 className="text-base font-semibold text-[var(--ink)] group-hover:text-[var(--accent)]">
            Dataset Exploration
          </h3>
          <p className="mt-1.5 text-sm text-[var(--ink-muted)]">
            Review class imbalance across train, validation, and test splits alongside sample
            fundus images for every grade.
          </p>
        </Link>
        <Link
          href="/evaluation"
          className="group rounded-[8px] border border-[var(--border)] bg-[var(--surface)] p-5 transition-colors hover:border-[var(--accent)]"
        >
          <h3 className="text-base font-semibold text-[var(--ink)] group-hover:text-[var(--accent)]">
            Model Evaluation
          </h3>
          <p className="mt-1.5 text-sm text-[var(--ink-muted)]">
            Inspect training curves, per-class precision and recall, and normalized confusion
            matrices across E1 through E4.
          </p>
        </Link>
      </section>
    </div>
  );
}
