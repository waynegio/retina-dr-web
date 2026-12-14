import type { Metadata } from "next";
import "@fontsource/plus-jakarta-sans/400.css";
import "@fontsource/plus-jakarta-sans/500.css";
import "@fontsource/plus-jakarta-sans/600.css";
import "@fontsource/plus-jakarta-sans/700.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/ibm-plex-mono/600.css";
import { SiteNav } from "@/components/SiteNav";
import "./globals.css";

export const metadata: Metadata = {
  title: "DDR Retinal Grading | Diabetic Retinopathy ONNX Workbench",
  description:
    "Browser-side ONNX inference, dataset exploratory analysis, and test-set evaluation for DenseNet-121 and EfficientNet-B3 models trained on the DDR fundus dataset.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="flex min-h-screen flex-col bg-[var(--bg)] text-[var(--ink)] antialiased">
        <SiteNav />
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10">
          {children}
        </main>
        <footer className="border-t border-[var(--border)] bg-[var(--surface)]">
          <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-5 text-xs text-[var(--ink-muted)] sm:flex-row sm:items-center sm:justify-between sm:px-6">
            <p>
              DDR Retinal Grading Workbench. Trained on the DDR dataset (13,673 fundus images across 6 classes).
            </p>
            <p>Research and educational demonstration only. Not a cleared medical device.</p>
          </div>
        </footer>
      </body>
    </html>
  );
}
