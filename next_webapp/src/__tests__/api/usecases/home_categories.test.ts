/**
 * @jest-environment node
 *
 * Contract test for the public categories endpoint used by the Use Case Explorer.
 */

jest.mock('next/server', () => ({
  NextResponse: {
    json: jest.fn().mockImplementation((body: unknown, init?: { status?: number }) => ({
      status: init?.status ?? 200,
      json: jest.fn().mockResolvedValue(body),
      _body: body,
    })),
  },
}));

jest.mock('@/lib/dbConnect', () => ({
  __esModule: true,
  default: jest.fn(),
}));

jest.mock('@/models/mongoose/Category', () => ({
  __esModule: true,
  default: {
    find: jest.fn(),
  },
}));

jest.mock('@/app/api/library/errorResponse', () => ({
  errorResponse: jest.fn(),
}));

import { GET } from '../../../app/api/home/categories/route';
import dbConnect from '@/lib/dbConnect';
import Category from '@/models/mongoose/Category';

const categoryId = '507f1f77bcf86cd799439011';

beforeEach(() => {
  jest.clearAllMocks();
  (dbConnect as jest.Mock).mockResolvedValue(undefined);
});

test('returns the public category shape expected by the Use Case Explorer', async () => {
  const categories = [
    {
      _id: { toString: () => categoryId },
      __v: 0,
      category_name: 'Community',
      description: 'Community services',
      cover_img: '/images/community.jpg',
    },
  ];
  const query: any = {};
  query.select = jest.fn().mockReturnValue(query);
  query.sort = jest.fn().mockReturnValue(query);
  query.lean = jest.fn().mockResolvedValue(categories);
  (Category.find as jest.Mock).mockReturnValue(query);

  const response = await GET();
  const body = await response.json();

  expect(response.status).toBe(200);
  expect(body.success).toBe(true);
  expect(body.data).toEqual([
    {
      id: categoryId,
      category_name: 'Community',
      description: 'Community services',
      cover_img: '/images/community.jpg',
    },
  ]);
  expect(body.data[0]).not.toHaveProperty('_id');
  expect(body.data[0]).not.toHaveProperty('__v');
  expect(Category.find).toHaveBeenCalledWith({});
  expect(query.select).toHaveBeenCalledWith('category_name description cover_img');
  expect(query.sort).toHaveBeenCalledWith({ category_name: 1 });
});
