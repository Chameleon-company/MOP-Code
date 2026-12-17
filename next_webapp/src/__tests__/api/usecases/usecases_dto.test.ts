import { toUseCaseDTO } from '@/app/api/library/useCaseDto';

describe('toUseCaseDTO notebook delivery contract', () => {
  it('returns content metadata without inlining notebook or legacy HTML bytes', () => {
    const dto = toUseCaseDTO({
      _id: { toString: () => 'use-case-id' },
      __v: 1,
      title: 'Public use case',
      description: 'Metadata only',
      content_file_id: 'gridfs-file-id',
      content_type: 'notebook',
      content: '{"cells":[{"cell_type":"markdown","source":["body sentinel"]}]}',
    });

    expect(dto).toMatchObject({
      id: 'use-case-id',
      title: 'Public use case',
      content_file_id: 'gridfs-file-id',
      content_type: 'notebook',
    });
    expect(dto).not.toHaveProperty('content');
    expect(JSON.stringify(dto)).not.toContain('body sentinel');
    expect(dto).not.toHaveProperty('_id');
    expect(dto).not.toHaveProperty('__v');
  });
});
