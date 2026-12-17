/**
 * @jest-environment node
 *
 * Regression coverage for the dedicated GridFS content delivery route.
 */

jest.mock('next/server', () => ({
  NextResponse: class {
    status: number;
    headers: Record<string, string>;
    body: unknown;

    constructor(
      body: unknown,
      init: { status?: number; headers?: Record<string, string> } = {},
    ) {
      this.body = body;
      this.status = init.status ?? 200;
      this.headers = init.headers ?? {};
    }

    static json(body: unknown, init: { status?: number } = {}) {
      return {
        status: init.status ?? 200,
        json: jest.fn().mockResolvedValue(body),
        _body: body,
      };
    }
  },
}));

jest.mock('mongoose', () => ({
  __esModule: true,
  default: { Types: { ObjectId: { isValid: jest.fn(() => true) } } },
}));

jest.mock('@/lib/dbConnect', () => ({ __esModule: true, default: jest.fn() }));
jest.mock('@/models/mongoose/UseCase', () => ({
  __esModule: true,
  default: { findById: jest.fn() },
}));
jest.mock('@/lib/gridfs', () => ({ getGridFSBucket: jest.fn() }));
jest.mock('@/app/api/library/errorResponse', () => ({
  errorResponse: jest.fn(),
}));

import { Readable } from 'stream';
import { GET } from '@/app/api/usecases/[id]/content/route';
import { getGridFSBucket } from '@/lib/gridfs';
import UseCase from '@/models/mongoose/UseCase';

const useCaseId = '507f1f77bcf86cd799439011';
const fileId = 'gridfs-file-id';
const notebook = '{"cells":[{"cell_type":"markdown","source":["GridFS body"]}]}';

describe('GET /api/usecases/[id]/content', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (UseCase.findById as jest.Mock).mockReturnValue({
      lean: jest.fn().mockResolvedValue({
        content_file_id: fileId,
        content_type: 'notebook',
      }),
    });
    (getGridFSBucket as jest.Mock).mockResolvedValue({
      find: jest.fn().mockReturnValue({
        next: jest.fn().mockResolvedValue({ _id: fileId }),
      }),
      openDownloadStream: jest
        .fn()
        .mockReturnValue(Readable.from([Buffer.from(notebook)])),
    });
  });

  it('streams the notebook body from GridFS with its JSON content type', async () => {
    const response = await GET(
      new Request(`http://localhost/api/usecases/${useCaseId}/content`) as never,
      { params: Promise.resolve({ id: useCaseId }) },
    );

    expect(response.status).toBe(200);
    expect(response.headers).toMatchObject({
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'public, max-age=3600',
    });
    expect(UseCase.findById).toHaveBeenCalledWith(useCaseId);

    const bodyText = await new Response(response.body as ReadableStream).text();
    expect(bodyText).toBe(notebook);
  });
});
