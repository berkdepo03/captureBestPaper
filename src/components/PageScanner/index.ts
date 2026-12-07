export {
  VideoPageScannerModule,
  VideoPageScannerModule as PageScanner,
  default,
} from './VideoPageScannerModule';

export {
  PAGE_SCANNER_CONFIG,
  PAGE_SCANNER_CHANGELOG,
  type ScannerReleaseNote,
} from './config';
export { StorageAdapter } from './storageAdapter';
export { VideoPageExtractorEngine } from './videoPageExtractor';
export { evaluateLiveFramingGuidance } from './visionPipeline';
export {
  buildNaturalAspectPdf,
  buildPagesZipBlob,
  triggerIframeSafeDownload,
} from './pdfExporter';

export type {
  CornerDetectorProfile,
  DetectorBackend,
  ExtractedPageItem,
  LiveCameraCapabilities,
  LiveCapturePhase,
  LiveDirectionHint,
  LiveEdgeState,
  LiveFramingGuidance,
  LiveFramingStatus,
  LiveMarginColor,
  ModelCacheBackendType,
  ModelLoadStatus,
  MotionState,
  MotionTelemetry,
  OrientationAngle,
  PageQuad,
  PageSideLabel,
  Point2D,
  ScanCompleteResult,
  ScannerPipelineSettings,
  ScanPageMode,
  SmartRoutingPolicy,
  StorageBackendType,
  TokenUsageTelemetry,
  VideoPageScannerProps,
} from './types';
