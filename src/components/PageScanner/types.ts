export interface Point2D {
  x: number;
  y: number;
}

/**
 * 4 document corners strictly ordered clockwise starting from top-left:
 * [topLeft, topRight, bottomRight, bottomLeft]
 */
export type PageQuad = [Point2D, Point2D, Point2D, Point2D];

export type OrientationAngle = 0 | 90 | 180 | 270;

export type ScanPageMode = 'auto' | 'single-sided' | 'double-sided';

export type PageSideLabel = 'single' | 'front' | 'back';

export type StorageBackendType = 'opfs' | 'indexeddb' | 'memory';

export type ModelCacheBackendType = 'cache-api' | 'indexeddb' | 'memory' | 'none';

export type DetectorBackend = 'onnx-docaligner' | 'onnx-yolo-obb' | 'geometric-fallback';

export type MotionState =
  | 'IDLE'
  | 'WAITING_FOR_SHEET'
  | 'PAGE_STABLE'
  | 'MOTION_DETECTED'
  | 'SETTLING'
  | 'CAPTURING';

export type CornerDetectorProfile = 'docaligner-lcnet100' | 'yolo-doc-v1' | 'geometric-only';

export type EdgeMarginPreset = 'tight' | 'balanced' | 'wide';

export type LiveFramingStatus = 'no-document' | 'adjust' | 'almost' | 'ready';

export type LiveMarginColor = 'red' | 'amber' | 'green';

export type LiveEdgeState = 'ok' | 'too-tight' | 'too-wide' | 'clipped';

export type LiveCapturePhase =
  | 'idle'
  | 'searching'
  | 'locking'
  | 'bursting'
  | 'processing'
  | 'reviewing'
  | 'awaiting-next'
  | 'paused';

export type LiveDirectionHint =
  | 'up'
  | 'down'
  | 'left'
  | 'right'
  | 'closer'
  | 'farther'
  | 'flatten'
  | 'remove-hand'
  | 'hold'
  | 'none';

export interface LiveFramingGuidance {
  status: LiveFramingStatus;
  marginColor: LiveMarginColor;
  isOptimal: boolean;
  guidanceText: string;
  subGuidanceText?: string;
  directionHint: LiveDirectionHint;
  margins: {
    top: number;
    bottom: number;
    left: number;
    right: number;
  };
  edgeStates: {
    top: LiveEdgeState;
    bottom: LiveEdgeState;
    left: LiveEdgeState;
    right: LiveEdgeState;
  };
  widthCoverage: number;
  heightCoverage: number;
  areaRatio: number;
  verticalBalanceDiff: number;
  horizontalBalanceDiff: number;
  tiltScore: number;
  balanceScore: number;
  proximityScore: number;
  handDetected: boolean;
}

export interface LiveCameraCapabilities {
  hasTorch: boolean;
  torchOn: boolean;
  resolutionWidth: number;
  resolutionHeight: number;
  cameraPaused: boolean;
  facingMode: string;
}

export interface WorkerCornerDetectResult {
  requestId: string;
  hasDocument: boolean;
  cornersNormalized: PageQuad | null;
  confidence: number;
  detectorUsed: DetectorBackend;
}

export interface ScannerPipelineSettings {
  scanMode: ScanPageMode;
  skipBlankPages: boolean;
  enhancePages: boolean;
  autoOrientation: boolean;
  cornerDetectorProfile: CornerDetectorProfile;
  edgeMarginPreset?: EdgeMarginPreset;
}

export interface ExtractedPageItem {
  id: string;
  pageNumber: number;
  sheetNumber: number;
  side: PageSideLabel;
  label: string;
  storageKey: string;
  aiStorageKey: string;
  originalStorageKey: string;
  previewUrl: string;
  aiOptimizedBlob?: Blob;
  widthPx: number;
  heightPx: number;
  aspectRatio: number;
  naturalWidthMm: number;
  naturalHeightMm: number;
  paperFormatLabel: string;
  cornersNormalized: PageQuad;
  cornerConfidence: number;
  detectorUsed: DetectorBackend;
  orientationAngle: OrientationAngle;
  orientationConfidence: number;
  sharpnessScore: number;
  inkCoverageRatio: number;
  isBlankCandidate: boolean;
  enhanced: boolean;
  sourceTimestampSec: number;
  strokeSignature: number[];
  denseInkMap48?: number[];
  inkMap160x224?: Float32Array;
}

export interface ScanCompleteResult {
  pdfBlob?: Blob;
  pageBlobs: Blob[];
  pageCount: number;
  pages: ExtractedPageItem[];
}

export interface VideoPageScannerProps {
  onScanComplete?: (result: ScanCompleteResult) => void;
  onPagesExtracted?: (pages: ExtractedPageItem[], pdfBlob: Blob) => void;
  initialScanMode?: ScanPageMode;
  initialSkipBlankPages?: boolean;
  initialEnhancePages?: boolean;
  className?: string;
}

export interface MotionTelemetry {
  state: MotionState;
  globalDiffScore: number;
  coreMotionRatio: number;
  sharpnessScore: number;
  candidatePoolCount: number;
  settlingProgress: number;
  liveCornersNormalized: PageQuad | null;
  hasDocumentInView: boolean;
  capturedCount: number;
  skippedBlankCount: number;
  skippedDuplicateCount: number;
  framing?: LiveFramingGuidance | null;
  livePhase?: LiveCapturePhase;
  liveLockProgress?: number;
  liveBurstCount?: number;
  liveBurstTotal?: number;
  lastCaptureNotice?: string | null;
  lastCaptureTimestampMs?: number;
  pendingReviewPageId?: string | null;
  liveAutoCaptureEnabled?: boolean;
  liveFrozenPreviewUrl?: string | null;
  cameraCapabilities?: LiveCameraCapabilities | null;
}

export interface ModelLoadStatus {
  ready: boolean;
  loading: boolean;
  cornerModelLoaded: boolean;
  orientationModelLoaded: boolean;
  executionProvider: 'webgpu' | 'wasm-mt' | 'wasm-st' | 'geometric-only';
  crossOriginIsolated: boolean;
  cacheBackend: ModelCacheBackendType;
  downloadProgressPct: number;
  statusMessage: string;
}

export interface WorkerInitPayload {
  ortCdnPrimary: string;
  ortCdnFallback: string;
  cornerModelBuffer: ArrayBuffer | null;
  yoloModelBuffer?: ArrayBuffer | null;
  cornerProfile: CornerDetectorProfile;
  orientationModelBuffer: ArrayBuffer | null;
  orientationConfidenceThreshold: number;
}

export interface WorkerProcessRequest {
  requestId: string;
  rgbaBuffer: ArrayBuffer;
  width: number;
  height: number;
  enhancePages: boolean;
  autoOrientation: boolean;
  outwardMarginRatio?: number;
  overrideCornersNormalized?: PageQuad;
  skipAutoDeskew?: boolean;
  additionalRotation?: OrientationAngle;
  manualAllowSoftGuards?: boolean;
  fastLiveMode?: boolean;
  maxOutputLongEdge?: number;
  liveHintCorners?: PageQuad;
}

export interface WorkerProcessResult {
  requestId: string;
  hasDocument: boolean;
  isBlankPage: boolean;
  inkCoverageRatio: number;
  cornersNormalized: PageQuad;
  cornerConfidence: number;
  detectorUsed: DetectorBackend;
  orientationAngle: OrientationAngle;
  orientationConfidence: number;
  warpedRgbaBuffer: ArrayBuffer | null;
  warpedWidth: number;
  warpedHeight: number;
  naturalWidthMm: number;
  naturalHeightMm: number;
  paperFormatLabel: string;
  strokeSignature: number[];
  denseInkMap48?: number[];
  inkMap160x224?: Float32Array;
}

export interface SmartRoutingPolicy {
  preferFastValidation?: boolean;
  validationModel?: 'gemini-4-hydrogen';
  gradingModel?: 'gemini-4-argon';
  confidenceThreshold?: number;
  maxOutputTokens?: number;
}

export interface TokenUsageTelemetry {
  promptTokens: number;
  completionTokens: number;
  thoughtsTokens: number;
  totalApiTokens: number;
  actualModelUsed: string;
  requestedModel: string;
  promptSentPreview: string;
  responsePreview: string;
}
