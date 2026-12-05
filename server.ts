import express, { type Request, type Response } from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

/**
 * SınavMatik AI Uyumlu Tek Girişli Express TypeScript Sunucusu.
 * - `src/components/PageScanner/` modülü %100 istemci taraflı çalışır ve bu sunucuya ihtiyaç duymaz.
 * - Bu sunucu yalnızca ana SınavMatik AI projesinin el yazısı okuma / sayfa doğrulama sözleşmesiyle
 *   birebir uyumluluk testi için hazır bulundurulur.
 */
const app = express();
const PORT = Number(process.env.PORT ?? 3001);

// SınavMatik AI zorunlu gövde sınırı: 35mb
app.use(express.json({ limit: '35mb' }));

const MODEL_LIGHT_VALIDATION = 'gemini-4-hydrogen';
const MODEL_EXAM_GRADING = 'gemini-4-argon';

interface SmartRoutingPolicyInput {
  preferFastValidation?: boolean;
  validationModel?: 'gemini-4-hydrogen';
  gradingModel?: 'gemini-4-argon';
  confidenceThreshold?: number;
  maxOutputTokens?: number;
}

interface TokenUsageTelemetry {
  promptTokens: number;
  completionTokens: number;
  thoughtsTokens: number;
  totalApiTokens: number;
  actualModelUsed: string;
  requestedModel: string;
  promptSentPreview: string;
  responsePreview: string;
}

function getServerGenAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('Sunucu ortamında GEMINI_API_KEY tanımlı değil.');
  }
  return new GoogleGenAI({ apiKey });
}

app.get('/api/health', (_req: Request, res: Response) => {
  res.json({
    ok: true,
    service: 'sinavmatik-page-scanner-host',
    models: {
      validation: MODEL_LIGHT_VALIDATION,
      grading: MODEL_EXAM_GRADING,
    },
  });
});

/**
 * Hafif sayfa doğrulama uç noktası (`gemini-4-hydrogen`)
 */
app.post('/api/ai/validate-page', async (req: Request, res: Response) => {
  const {
    imageBase64,
    mimeType = 'image/jpeg',
    smartRoutingPolicy,
  } = req.body as {
    imageBase64?: string;
    mimeType?: string;
    smartRoutingPolicy?: SmartRoutingPolicyInput;
  };

  const requestedModel =
    smartRoutingPolicy?.validationModel ?? MODEL_LIGHT_VALIDATION;
  const promptText =
    'Bu görselin okunabilir bir sınav veya çalışma kağıdı sayfası olup olmadığını JSON olarak doğrula.';

  if (!imageBase64) {
    res.status(400).json({ error: 'imageBase64 alanı zorunludur.' });
    return;
  }

  try {
    const ai = getServerGenAiClient();
    const response = await ai.models.generateContent({
      model: MODEL_LIGHT_VALIDATION,
      contents: [
        {
          role: 'user',
          parts: [
            { text: promptText },
            { inlineData: { mimeType, data: imageBase64 } },
          ],
        },
      ],
    });

    const outputText = response.text ?? '';
    const usage = response.usageMetadata;
    const tokenUsage: TokenUsageTelemetry = {
      promptTokens: usage?.promptTokenCount ?? 0,
      completionTokens: usage?.candidatesTokenCount ?? 0,
      thoughtsTokens: usage?.thoughtsTokenCount ?? 0,
      totalApiTokens: usage?.totalTokenCount ?? 0,
      actualModelUsed: response.modelVersion ?? MODEL_LIGHT_VALIDATION,
      requestedModel,
      promptSentPreview: promptText,
      responsePreview: outputText,
    };

    res.json({
      valid: true,
      analysis: outputText,
      tokenUsage,
    });
  } catch (err: unknown) {
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Sayfa doğrulama hatası',
    });
  }
});

/**
 * El yazısı sınav kağıdı okuma ve rubrik puanlama uç noktası (`gemini-4-argon`)
 */
app.post('/api/ai/analyze-exam-paper', async (req: Request, res: Response) => {
  const {
    pages,
    rubricInstructions = 'Öğrencinin el yazısı yanıtlarını oku ve soru bazında değerlendir.',
    smartRoutingPolicy,
  } = req.body as {
    pages?: Array<{ imageBase64: string; mimeType?: string; label?: string }>;
    rubricInstructions?: string;
    smartRoutingPolicy?: SmartRoutingPolicyInput;
  };

  const requestedModel = smartRoutingPolicy?.gradingModel ?? MODEL_EXAM_GRADING;

  if (!Array.isArray(pages) || pages.length === 0) {
    res.status(400).json({ error: 'En az bir sayfa görseli gönderilmelidir.' });
    return;
  }

  try {
    const ai = getServerGenAiClient();
    const parts: Array<
      | { text: string }
      | { inlineData: { mimeType: string; data: string } }
    > = [{ text: rubricInstructions }];

    for (const p of pages) {
      parts.push({
        inlineData: {
          mimeType: p.mimeType ?? 'image/jpeg',
          data: p.imageBase64,
        },
      });
    }

    const response = await ai.models.generateContent({
      model: MODEL_EXAM_GRADING,
      contents: [{ role: 'user', parts }],
    });

    const outputText = response.text ?? '';
    const usage = response.usageMetadata;
    const tokenUsage: TokenUsageTelemetry = {
      promptTokens: usage?.promptTokenCount ?? 0,
      completionTokens: usage?.candidatesTokenCount ?? 0,
      thoughtsTokens: usage?.thoughtsTokenCount ?? 0,
      totalApiTokens: usage?.totalTokenCount ?? 0,
      actualModelUsed: response.modelVersion ?? MODEL_EXAM_GRADING,
      requestedModel,
      promptSentPreview: rubricInstructions,
      responsePreview: outputText,
    };

    res.json({
      result: outputText,
      pageCount: pages.length,
      tokenUsage,
    });
  } catch (err: unknown) {
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Sınav kağıdı analiz hatası',
    });
  }
});

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const distPath = path.join(__dirname, 'dist');

app.use(express.static(distPath));

app.listen(PORT, () => {
  console.log(`[SınavMatik Host] Express TS sunucusu http://localhost:${PORT} üzerinde hazır.`);
});
