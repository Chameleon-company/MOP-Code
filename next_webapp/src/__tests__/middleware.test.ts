/**
 * @jest-environment node
 *
 * Regression tests for authenticated middleware activity logging.
 */

import { createHmac } from 'node:crypto';
import { NextRequest } from 'next/server';

jest.mock('next-intl/middleware', () => ({
  __esModule: true,
  default: jest.fn(() => jest.fn()),
}));

jest.mock('../utils/logger', () => ({
  __esModule: true,
  default: {
    info: jest.fn(),
  },
}));

import logger from '../utils/logger';
import middleware, { config } from '../middleware';

const JWT_SECRET = 'b3-test-secret';

function encodeBase64Url(value: string): string {
  return Buffer.from(value).toString('base64url');
}

function createToken(
  payload: Record<string, unknown>,
  secret = JWT_SECRET,
): string {
  const header = encodeBase64Url(
    JSON.stringify({ alg: 'HS256', typ: 'JWT' }),
  );

  const body = encodeBase64Url(JSON.stringify(payload));
  const signingInput = `${header}.${body}`;

  const signature = createHmac('sha256', secret)
    .update(signingInput)
    .digest('base64url');

  return `${signingInput}.${signature}`;
}

function createRequest(
  method: string,
  token?: string,
): NextRequest {
  const headers = new Headers({
    'x-user-id': 'forged-user-id',
    'x-user-role': 'forged-role',
    'user-agent': 'B3 middleware test',
  });

  if (token) {
    headers.set('authorization', `Bearer ${token}`);
  }

  return new NextRequest(
    'http://localhost/api/admin/activity-history',
    { method, headers },
  );
}

describe('Middleware activity logging', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    process.env.JWT_SECRET = JWT_SECRET;
  });

  test('uses the verified JWT identity rather than incoming identity headers', async () => {
    const userId = '507f1f77bcf86cd799439011';

    const token = createToken({
      userId,
      roleId: 1,
      roleName: 'admin',
      exp: Math.floor(Date.now() / 1000) + 60,
    });

    await middleware(createRequest('POST', token));

    expect(logger.info).toHaveBeenCalledWith(
      'Request: POST /api/admin/activity-history',
      expect.objectContaining({
        source: 'middleware',
        method: 'POST',
        url: '/api/admin/activity-history',
        user_id: userId,
        user_role: 'admin',
      }),
    );
  });

  test('does not persist GET requests', async () => {
    const token = createToken({
      userId: '507f1f77bcf86cd799439011',
      roleId: 1,
      roleName: 'admin',
      exp: Math.floor(Date.now() / 1000) + 60,
    });

    await middleware(createRequest('GET', token));

    expect(logger.info).not.toHaveBeenCalled();
  });

  test('does not persist requests with an invalid JWT signature', async () => {
    const token = createToken(
      {
        userId: '507f1f77bcf86cd799439011',
        roleId: 1,
        roleName: 'admin',
        exp: Math.floor(Date.now() / 1000) + 60,
      },
      'incorrect-secret',
    );

    const response = await middleware(createRequest('POST', token));

    expect(response.status).toBe(401);
    expect(logger.info).not.toHaveBeenCalled();
  });

  test('does not persist requests without a JWT', async () => {
    const response = await middleware(createRequest('POST'));

    expect(response.status).toBe(401);
    expect(logger.info).not.toHaveBeenCalled();
  });

  test('configures the middleware to use the Node.js runtime', () => {
    expect(config.runtime).toBe('nodejs');
  });
});
