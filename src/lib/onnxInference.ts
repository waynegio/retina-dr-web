import * as ort from "onnxruntime-web";
import { softmax } from "./preprocess";

let envConfigured = false;
const sessionCache = new Map<string, ort.InferenceSession>();

function ensureOrtEnv() {
  if (envConfigured) return;
  ort.env.wasm.wasmPaths = "/ort/";
  // Single-threaded WASM works without COOP/COEP headers across all hosts
  ort.env.wasm.numThreads = 1;
  envConfigured = true;
}

export interface InferenceResult {
  probabilities: number[];
  predictedIndex: number;
  inferenceMs: number;
  loadMs: number;
}

export async function runOnnxClassification(
  modelId: string,
  onnxPath: string,
  tensorData: Float32Array,
  inputSize: number
): Promise<InferenceResult> {
  ensureOrtEnv();

  const tLoadStart = performance.now();
  let session = sessionCache.get(modelId);
  if (!session) {
    session = await ort.InferenceSession.create(onnxPath, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    sessionCache.set(modelId, session);
  }
  const loadMs = performance.now() - tLoadStart;

  const tInferStart = performance.now();
  const inputTensor = new ort.Tensor("float32", tensorData, [
    1,
    3,
    inputSize,
    inputSize,
  ]);
  const outputs = await session.run({ input: inputTensor });
  const logits = outputs.logits.data as Float32Array;
  const probabilities = softmax(logits);

  let predictedIndex = 0;
  for (let i = 1; i < probabilities.length; i++) {
    if (probabilities[i] > probabilities[predictedIndex]) {
      predictedIndex = i;
    }
  }
  const inferenceMs = performance.now() - tInferStart;

  return {
    probabilities,
    predictedIndex,
    inferenceMs,
    loadMs,
  };
}
