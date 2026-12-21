export {};

const useCaseId = 'public-detail-test';

function metadata(overrides: Record<string, unknown> = {}) {
  return {
    success: true,
    data: {
      id: useCaseId,
      title: 'Detail page test use case',
      description: 'A public detail page fixture.',
      tags: [],
      content_file_id: 'gridfs-content-id',
      content_type: 'notebook',
      ...overrides,
    },
  };
}

function visitDetail() {
  cy.visit(`/usecases/${useCaseId}`);
}

describe('Public use case detail content states', () => {
  it('shows a content error and retries the dedicated content request successfully', () => {
    cy.intercept('GET', `/api/usecases/${useCaseId}`, { body: metadata() }).as('metadata');
    let contentAttempts = 0;
    cy.intercept('GET', `/api/usecases/${useCaseId}/content`, (request) => {
      contentAttempts += 1;
      if (contentAttempts === 1) {
        request.reply({ statusCode: 503, body: 'GridFS unavailable' });
      } else {
        request.reply({ statusCode: 200, body: JSON.stringify({ cells: [{ cell_type: 'markdown', source: ['Recovered notebook content'] }] }) });
      }
    }).as('content');

    visitDetail();
    cy.wait(['@metadata', '@content']).then(([metadataRequest, contentRequest]) => {
      expect(metadataRequest.response?.body.data).to.include({
        content_file_id: 'gridfs-content-id',
        content_type: 'notebook',
      });
      expect(metadataRequest.response?.body.data).not.to.have.property('content');
      expect(metadataRequest.request.url).not.to.include('/content');
      expect(contentRequest.request.url).to.include(`/api/usecases/${useCaseId}/content`);
    });
    cy.contains('Failed to load notebook content.').should('be.visible');
    cy.contains('Use case not found').should('not.exist');
    cy.contains('button', 'Retry').click();
    cy.wait('@content');

    cy.contains('Recovered notebook content').should('be.visible');
    cy.contains('Failed to load notebook content.').should('not.exist');
    cy.get(`a[href="/api/usecases/${useCaseId}/content"]`)
      .should('have.attr', 'download', 'Detail page test use case.ipynb');
    cy.get(`a[href="/api/usecases/${useCaseId}/content"]`).click();
    cy.wait('@content').its('response.statusCode').should('eq', 200);
  });

  it('shows not found when the metadata request returns 404', () => {
    cy.intercept('GET', `/api/usecases/${useCaseId}`, {
      statusCode: 404,
      body: { success: false, message: 'Use case not found' },
    }).as('metadata');

    visitDetail();
    cy.wait('@metadata');
    cy.contains('Use case not found').should('be.visible');
    cy.contains('No notebook content available').should('not.exist');
  });

  it('keeps the no-content state distinct when metadata has no content file', () => {
    cy.intercept('GET', `/api/usecases/${useCaseId}`, {
      body: metadata({ content_file_id: null, content_type: null }),
    }).as('metadata');
    cy.intercept('GET', `/api/usecases/${useCaseId}/content`).as('content');

    visitDetail();
    cy.wait('@metadata');
    cy.contains('No notebook content available for this use case.').should('be.visible');
    cy.get('@content.all').should('have.length', 0);
  });

  it('shows a loading indicator while slow content is retrieved, then renders notebook JSON', () => {
    cy.intercept('GET', `/api/usecases/${useCaseId}`, { body: metadata() }).as('metadata');
    cy.intercept('GET', `/api/usecases/${useCaseId}/content`, {
      delay: 400,
      statusCode: 200,
      body: JSON.stringify({ cells: [{ cell_type: 'markdown', source: ['Slow notebook content'] }] }),
    }).as('content');

    visitDetail();
    cy.wait('@metadata');
    cy.get('.animate-spin').should('be.visible');
    cy.wait('@content');
    cy.contains('Slow notebook content').should('be.visible');
  });

  it('renders legacy HTML in the existing iframe branch', () => {
    cy.intercept('GET', `/api/usecases/${useCaseId}`, {
      body: metadata({ content_type: 'html' }),
    }).as('metadata');
    cy.intercept('GET', `/api/usecases/${useCaseId}/content`, {
      statusCode: 200,
      body: '<h1>Legacy HTML content</h1>',
    }).as('content');

    visitDetail();
    cy.wait('@metadata').then((metadataRequest) => {
      expect(metadataRequest.response?.body).to.deep.equal(
        metadata({ content_type: 'html' }),
      );
      expect(metadataRequest.response?.body.data).not.to.have.property('content');
      expect(metadataRequest.request.url).not.to.include('/content');
    });
    cy.wait('@content').then((contentRequest) => {
      expect(contentRequest.request.url).to.include(`/api/usecases/${useCaseId}/content`);
    });
    cy.get('iframe[title="Detail page test use case"]')
      .should('have.attr', 'srcdoc', '<h1>Legacy HTML content</h1>');
  });
});
