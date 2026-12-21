// Home page E2E tests — verifies key content and critical interactions.
// API calls are stubbed so tests run without a live backend.
//
// Selectors:
//   - Page heading:    cy.get('h1')
//   - Header nav:      cy.get('nav[aria-label="Main navigation"]')
//   - Category card:   a[aria-label="Explore <category> use cases"]
//   - Chatbot button:  cy.get('button[aria-label="Open chat"]')

export {};

// Shared category IDs — realistic MongoDB-style IDs
const BUSINESS_CATEGORY_ID = "65f1a2b3c4d5e6f789012345";
const TRANSPORT_CATEGORY_ID = "65f1a2b3c4d5e6f789012346";

// Shared stubs — stub home page API calls so tests run without a live backend
const CATEGORIES_STUB = {
  success: true,
  data: [
    {
      id: BUSINESS_CATEGORY_ID,
      category_name: "Business and Economy",
      description: "Test category",
      cover_img: "",
    },
    {
      id: TRANSPORT_CATEGORY_ID,
      category_name: "Transport",
      description: "Test category 2",
      cover_img: "",
    },
  ],
};

const USECASES_STUB = {
  success: true,
  data: [
    {
      id: 1,
      title: "Test Use Case",
      description: "Test description",
      cover_img: "",
      tags: [],
    },
    {
      id: 2,
      title: "Another Use Case",
      description: "Another description",
      cover_img: "",
      tags: [],
    },
  ],
};

const SEARCH_RESULT_STUB = {
  success: true,
  data: [{
    id: "public-detail-test",
    title: "Test Use Case",
    description: "A public search result.",
    tags: [{ name: "climate", slug: "climate" }],
    cover_img: "",
  }],
};

// Empty response for category-filtered use cases
const EMPTY_USECASES_STUB = {
  success: true,
  data: [],
  pagination: {
    page: 1,
    pageSize: 9,
    total: 0,
    totalPages: 1,
  },
};

// 1. Home Page
describe("Home Page", () => {
  beforeEach(() => {
    cy.intercept("GET", "/api/home/categories", {
      body: CATEGORIES_STUB,
    }).as("categories");

    cy.intercept("GET", "/api/usecases/recent", {
      body: USECASES_STUB,
    }).as("recentUseCases");

    cy.visit("/");
  });

  it("renders the page heading", () => {
    cy.get("h1").should("be.visible");
  });

  it("renders the header navigation", () => {
    cy.get("header").should("be.visible");
    cy.get('nav[aria-label="Main navigation"]').should("be.visible");
    cy.contains("About Us").should("be.visible");
  });

  it("loads and displays category cards from API", () => {
    cy.wait("@categories");
    cy.contains("Business and Economy").should("be.visible");
  });

  it("loads and displays recent use case cards from API", () => {
    cy.wait("@recentUseCases");
    cy.contains("Test Use Case").should("be.visible");
  });

  it("opens the matching detail page when a Title preview result is selected", () => {
    cy.intercept("GET", "/api/usecases?*", (request) => {
      if (request.query.search === "Test Use Case") request.alias = "titleSearch";
      request.reply({ body: SEARCH_RESULT_STUB });
    });
    cy.intercept("GET", "/api/usecases/public-detail-test", {
      body: {
        success: true,
        data: {
          id: "public-detail-test",
          title: "Test Use Case",
          description: "A public search result.",
          tags: [{ name: "climate" }],
          content_file_id: "gridfs-content-id",
          content_type: "notebook",
        },
      },
    }).as("detailMetadata");
    cy.intercept("GET", "/api/usecases/public-detail-test/content", {
      statusCode: 200,
      body: JSON.stringify({
        cells: [{ cell_type: "markdown", source: ["Notebook body from content route"] }],
      }),
    }).as("detailContent");

    cy.get(".search-input").type("Test Use Case");
    cy.wait("@titleSearch").its("request.query").should("deep.include", {
      search: "Test Use Case",
      search_by: "title",
    });
    cy.contains(".search-result-item", "Test Use Case")
      .should("have.attr", "href")
      .and("include", "/usecases/public-detail-test");
    cy.contains(".search-result-item", "Test Use Case").click();

    cy.location("pathname").should("include", "/usecases/public-detail-test");
    cy.wait(["@detailMetadata", "@detailContent"]);
    cy.contains("h1", "Test Use Case").should("be.visible");
    cy.contains("Notebook body from content route").should("be.visible");
  });

  it("previews and submits Content search with the supported all mode", () => {
    cy.intercept("GET", "/api/usecases?*", {
      body: USECASES_STUB,
    }).as("useCaseSearch");
    cy.intercept({ method: "GET", pathname: "/en/usecases" }, (request) => {
      if (
        request.query.search_by === "all" &&
        request.query.search === "water"
      ) {
        request.alias = "contentExplorerNavigation";
      }
    });

    cy.contains('button.search-option', 'Content').click();
    cy.get('.search-input').type('water');

    cy.wait("@useCaseSearch").its("request.query").should("deep.include", {
      search: "water",
      search_by: "all",
    });

    cy.get("button.search-button").click();
    cy.wait("@contentExplorerNavigation")
      .its("request.query")
      .should("deep.include", {
        search: "water",
        search_by: "all",
      });
    cy.wait("@useCaseSearch").its("request.query").should("deep.include", {
      search: "water",
      search_by: "all",
    });
    cy.location("search").should("include", "search_by=all");
    cy.contains("Test Use Case").should("be.visible");
  });

  it("previews Tag results and submits the same tag filter to the Explorer", () => {
    cy.intercept("GET", "/api/usecases?*", (request) => {
      if (request.query.tag_name === "climate") request.alias = "tagSearch";
      request.reply({ body: SEARCH_RESULT_STUB });
    });
    cy.intercept({ method: "GET", pathname: "/en/usecases" }, (request) => {
      if (request.query.tag_name === "climate") request.alias = "tagExplorerNavigation";
    });

    cy.contains('button.search-option', 'Tag').click();
    cy.get('.search-input').type('climate');
    cy.wait("@tagSearch").its("request.query").should("deep.include", {
      tag_name: "climate",
    });
    cy.contains(".search-result-item", "Test Use Case").should("be.visible");

    cy.get("button.search-button").click();
    cy.wait("@tagExplorerNavigation").its("request.query").should("deep.include", {
      tag_name: "climate",
    });
    cy.wait("@tagSearch").its("request.query").should("deep.include", {
      tag_name: "climate",
    });
    cy.location("search").should("include", "tag_name=climate");
    cy.contains("Test Use Case").should("be.visible");
  });

  it("displays all category cards returned by the API", () => {
    cy.wait("@categories");

    cy.contains("Business and Economy").should("be.visible");
    cy.contains("Transport").should("be.visible");
  });

  it("the chatbot toggle button is visible on the home page", () => {
    cy.wait(["@categories", "@recentUseCases"]);

    cy.get('button[aria-label="Open chat"]').should("be.visible");
  });

  // 2. F6 — Category Navigation

  it("renders category cards as accessible navigation links", () => {
    cy.wait("@categories");

    cy.get('a[aria-label="Explore Business and Economy use cases"]')
      .should("be.visible")
      .and("have.attr", "href")
      .and("include", `category_id=${BUSINESS_CATEGORY_ID}`);

    cy.get('a[aria-label="Explore Transport use cases"]')
      .should("be.visible")
      .and("have.attr", "href")
      .and("include", `category_id=${TRANSPORT_CATEGORY_ID}`);
  });

  it("navigates to the selected category and preserves it after refresh", () => {
    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
        query: { category_id: BUSINESS_CATEGORY_ID },
      },
      {
        body: EMPTY_USECASES_STUB,
      },
    ).as("businessUseCases");

    cy.get('a[aria-label="Explore Business and Economy use cases"]').click();

    // Verify navigation to the Use Case Explorer
    // The app includes the active locale (for example, /en/usecases) in its path.
    cy.location("pathname").should("match", /(?:^|\/)usecases$/);

    // Verify the real category ID is present in the URL
    cy.location("search").should(
      "include",
      `category_id=${BUSINESS_CATEGORY_ID}`,
    );

    // Verify the category dropdown selects the correct category
    cy.get("#use-case-category").should(
      "have.value",
      BUSINESS_CATEGORY_ID,
    );

    // Verify the API receives the selected category ID
    cy.wait("@businessUseCases")
      .its("request.query.category_id")
      .should("equal", BUSINESS_CATEGORY_ID);

    // Verify the translated empty state appears
    cy.contains(
      "No use cases match these filters. Try a different search or select All categories.",
    ).should("be.visible");

    // Refresh the page
    cy.reload();

    // Verify the category is still selected
    cy.get("#use-case-category").should(
      "have.value",
      BUSINESS_CATEGORY_ID,
    );

    // Verify the API still receives the selected category ID
    cy.wait("@businessUseCases")
      .its("request.query.category_id")
      .should("equal", BUSINESS_CATEGORY_ID);
  });

  it("updates the URL when the category dropdown selection changes", () => {
    // Intercept Business and Transport requests separately
    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
        query: { category_id: BUSINESS_CATEGORY_ID },
      },
      {
        body: EMPTY_USECASES_STUB,
      },
    ).as("businessUseCases");

    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
        query: { category_id: TRANSPORT_CATEGORY_ID },
      },
      {
        body: EMPTY_USECASES_STUB,
      },
    ).as("transportUseCases");

    // Navigate to the Business category first
    cy.get('a[aria-label="Explore Business and Economy use cases"]').click();

    cy.get("#use-case-category").should(
      "have.value",
      BUSINESS_CATEGORY_ID,
    );

    cy.wait("@businessUseCases");

    // Change the selected category to Transport
    cy.get("#use-case-category").select(TRANSPORT_CATEGORY_ID);

    // Verify the URL updates
    cy.location("search").should(
      "include",
      `category_id=${TRANSPORT_CATEGORY_ID}`,
    );

    // Verify the dropdown selection updates
    cy.get("#use-case-category").should(
      "have.value",
      TRANSPORT_CATEGORY_ID,
    );

    // Verify the API receives the Transport category ID
    cy.wait("@transportUseCases")
      .its("request.query.category_id")
      .should("equal", TRANSPORT_CATEGORY_ID);

    // Verify the updated selection survives a refresh
    cy.reload();

    cy.get("#use-case-category").should(
      "have.value",
      TRANSPORT_CATEGORY_ID,
    );

    cy.wait("@transportUseCases")
      .its("request.query.category_id")
      .should("equal", TRANSPORT_CATEGORY_ID);
  });

  it("allows homepage category cards to be activated using the keyboard", () => {
    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
        query: { category_id: BUSINESS_CATEGORY_ID },
      },
      {
        body: EMPTY_USECASES_STUB,
      },
    ).as("businessUseCases");

    const selector =
      'a[aria-label="Explore Business and Economy use cases"]';

    // Verify the link is visible
    cy.get(selector).should("be.visible");

    // Verify visible keyboard focus styling is defined
    cy.get(selector)
      .should("have.class", "focus-visible:ring-4");

    // Focus the actual link
    cy.get(selector).focus().should("have.focus");

    // Activate using Enter
    cy.press("Enter");

    // Verify navigation
    cy.location("pathname").should("match", /\/usecases$/);

    cy.location("search").should(
      "include",
      `category_id=${BUSINESS_CATEGORY_ID}`,
    );

    cy.wait("@businessUseCases");
  });
});
