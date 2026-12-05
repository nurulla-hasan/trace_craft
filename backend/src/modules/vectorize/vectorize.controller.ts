import http from 'node:http';
import https from 'node:https';
import httpStatus from 'http-status';
import config from '../../config/index.js';
import { prisma } from '../../lib/prisma.js';
import { AppError } from '../../utils/app-error.js';
import { catchAsync } from '../../utils/catch-async.js';
import { sendResponse } from '../../utils/send-response.js';

const ENGINE_TIMEOUT_MS = 10 * 60 * 1000;

interface EngineRawResponse {
  status: number;
  body: string;
}

interface EngineBinaryResponse {
  status: number;
  body: Buffer;
}

async function postFormToEngine(urlStr: string, form: FormData): Promise<EngineRawResponse> {
  const serialized = new Response(form);
  const contentType = serialized.headers.get('content-type') || 'multipart/form-data';
  const payload = Buffer.from(await serialized.arrayBuffer());
  const url = new URL(urlStr);
  const transport = url.protocol === 'https:' ? https : http;

  return new Promise((resolve, reject) => {
    const req = transport.request(
      url,
      {
        method: 'POST',
        headers: {
          'Content-Type': contentType,
          'Content-Length': String(payload.byteLength),
        },
        timeout: ENGINE_TIMEOUT_MS,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk: Buffer) => chunks.push(chunk));
        res.on('end', () => {
          resolve({
            status: res.statusCode ?? 500,
            body: Buffer.concat(chunks).toString('utf-8'),
          });
        });
      },
    );

    req.on('timeout', () => {
      req.destroy(new Error('ENGINE_TIMEOUT'));
    });
    req.on('error', reject);
    req.write(payload);
    req.end();
  });
}

async function postSvgToEngine(urlStr: string, svg: string): Promise<EngineBinaryResponse> {
  const payload = Buffer.from(svg, 'utf-8');
  const url = new URL(urlStr);
  const transport = url.protocol === 'https:' ? https : http;

  return new Promise((resolve, reject) => {
    const req = transport.request(
      url,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'image/svg+xml; charset=utf-8',
          'Content-Length': String(payload.byteLength),
        },
        timeout: ENGINE_TIMEOUT_MS,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk: Buffer) => chunks.push(chunk));
        res.on('end', () => {
          resolve({
            status: res.statusCode ?? 500,
            body: Buffer.concat(chunks),
          });
        });
      },
    );

    req.on('timeout', () => {
      req.destroy(new Error('ENGINE_TIMEOUT'));
    });
    req.on('error', reject);
    req.write(payload);
    req.end();
  });
}

function engineErrorDetail(body: Buffer): string {
  const text = body.toString('utf-8').trim();
  if (!text) return 'Unknown error';
  try {
    const parsed = JSON.parse(text) as { detail?: string; message?: string };
    return parsed.detail || parsed.message || text.slice(0, 500);
  } catch {
    return text.slice(0, 500);
  }
}

const vectorizeImage = catchAsync(async (req, res) => {
  const file = req.file;
  if (!file) {
    throw new AppError(
      httpStatus.BAD_REQUEST,
      'Please upload a raster image file.',
      'IMAGE_REQUIRED',
    );
  }

  // Enforce plan credits if authenticated user is on FREE plan
  let isUnlimited = false;
  let currentCredits: number | null = null;

  if (req.user?.id) {
    const dbUser = await prisma.user.findUnique({
      where: { id: req.user.id },
      select: { id: true, plan: true, credits: true, role: true },
    });

    if (!dbUser) {
      throw new AppError(httpStatus.UNAUTHORIZED, 'User not found');
    }

    isUnlimited = dbUser.plan === 'PRO' || dbUser.role === 'ADMIN';
    currentCredits = dbUser.credits;

    if (!isUnlimited && dbUser.credits <= 0) {
      throw new AppError(
        httpStatus.FORBIDDEN,
        'You have used all 5 free credits. Upgrade to Pro for unlimited vector exports.',
        'OUT_OF_CREDITS',
      );
    }
  }

  const modeRaw = String(req.body?.mode || 'auto').toLowerCase();
  const mode = ['auto', 'binary', 'color'].includes(modeRaw) ? modeRaw : 'auto';
  const includeBg = String(req.body?.includeBg ?? 'true') !== 'false';

  const form = new FormData();
  const blob = new Blob([new Uint8Array(file.buffer)], { type: file.mimetype });
  form.append('file', blob, file.originalname || 'input.png');
  form.append('mode', mode);
  form.append('include_bg', includeBg ? 'true' : 'false');

  let engineRes: EngineRawResponse;
  try {
    engineRes = await postFormToEngine(
      `${config.vectorizer_engine_url.replace(/\/$/, '')}/vectorize`,
      form,
    );
  } catch (err: unknown) {
    if (err instanceof Error && err.message === 'ENGINE_TIMEOUT') {
      throw new AppError(
        httpStatus.GATEWAY_TIMEOUT,
        'Vectorization timed out while processing a very large image. Please try again.',
        'ENGINE_TIMEOUT',
      );
    }
    throw new AppError(
      httpStatus.SERVICE_UNAVAILABLE,
      'Vectorization engine is unreachable. Please ensure the engine service is running on port 8000.',
      'ENGINE_UNAVAILABLE',
    );
  }

  if (engineRes.status < 200 || engineRes.status >= 300) {
    throw new AppError(
      httpStatus.BAD_GATEWAY,
      `Vectorization engine error (${engineRes.status}): ${engineRes.body || 'Unknown error'}`,
      'ENGINE_ERROR',
    );
  }

  const data = JSON.parse(engineRes.body) as {
    svg: string;
    stats: Record<string, unknown>;
  };

  // Deduct 1 credit for FREE plan user after successful conversion
  let remainingCredits = currentCredits;
  if (req.user?.id && !isUnlimited) {
    const updated = await prisma.user.update({
      where: { id: req.user.id },
      data: { credits: { decrement: 1 } },
      select: { credits: true },
    });
    remainingCredits = updated.credits;
  }

  sendResponse(res, {
    statusCode: httpStatus.OK,
    success: true,
    message: 'Image vectorized successfully',
    data: {
      ...data,
      quota: {
        unlimited: isUnlimited,
        remainingCredits,
      },
    },
  });
});

const exportEps = catchAsync(async (req, res) => {
  const svg = typeof req.body === 'string' ? req.body : '';
  if (!svg.trim()) {
    throw new AppError(
      httpStatus.BAD_REQUEST,
      'No SVG artwork was provided for export.',
      'SVG_REQUIRED',
    );
  }
  if (!svg.includes('<svg')) {
    throw new AppError(
      httpStatus.BAD_REQUEST,
      'The provided artwork is not a valid SVG document.',
      'SVG_INVALID',
    );
  }

  let engineRes: EngineBinaryResponse;
  try {
    engineRes = await postSvgToEngine(
      `${config.vectorizer_engine_url.replace(/\/$/, '')}/export/eps`,
      svg,
    );
  } catch (err: unknown) {
    if (err instanceof Error && err.message === 'ENGINE_TIMEOUT') {
      throw new AppError(
        httpStatus.GATEWAY_TIMEOUT,
        'EPS export timed out. Please try again.',
        'ENGINE_TIMEOUT',
      );
    }
    throw new AppError(
      httpStatus.SERVICE_UNAVAILABLE,
      'Vectorization engine is unreachable. Please ensure the engine service is running on port 8000.',
      'ENGINE_UNAVAILABLE',
    );
  }

  if (engineRes.status < 200 || engineRes.status >= 300) {
    throw new AppError(
      httpStatus.BAD_GATEWAY,
      `EPS export failed (${engineRes.status}): ${engineErrorDetail(engineRes.body)}`,
      'ENGINE_ERROR',
    );
  }

  res.setHeader('Content-Type', 'application/postscript');
  res.setHeader('Content-Disposition', 'attachment; filename="artwork.eps"');
  res.setHeader('Content-Length', String(engineRes.body.byteLength));
  res.send(engineRes.body);
});

export const vectorizeController = {
  vectorizeImage,
  exportEps,
};
