
describe("F7 — Public Use Case Explorer state management", () => {
  const transport = {
    id: "64a000000000000000000001",
    category_name: "Transport",
  };

  const environment = {
    id: "64a000000000000000000002",
    category_name: "Environment",
  };

  const searchInput = 'input[placeholder="Search use cases"]';
  const categoryControl = "#use-case-category";
  const sortControl = "#use-case-sort";

  // Verify that a request containing the expected parameters occurred.
  function assertExplorerRequest(expected: Record<string, string>) {
    cy.get("@explorerRequest.all").should((requests: any[]) => {
      const matchingRequest = requests.some(({ request }) =>
        Object.entries(expected).every(
          ([key, value]) =>
            String(request.query[key] ?? "") === value,
        ),
      );

      expect(
        matchingRequest,
        `Expected request matching ${JSON.stringify(expected)}`,
      ).to.equal(true);
    });
  }

  beforeEach(() => {
    cy.intercept("GET", "/api/home/categories", {
      statusCode: 200,
      body: {
        success: true,
        data: [transport, environment],
      },
    }).as("categories");

    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
      },
      (request) => {
        const query = request.query;

        const categoryId = String(query.category_id ?? "");
        const page = String(query.page ?? "1");

        const search = String(
          query.search ?? query.tag_name ?? "",
        );

        const hasResults = categoryId !== environment.id;

        let title: string | null = null;

        if (hasResults) {
          if (search) {
            title = `${search} result`;
          } else if (categoryId === transport.id) {
            title =
              page === "2"
                ? "Tram study page two"
                : "Tram study";
          } else {
            title = "City data study";
          }
        }

        request.reply({
          statusCode: 200,
          body: {
            success: true,
            data: title
              ? [
                  {
                    id: "study-1",
                    title,
                    description: "Cypress Explorer test study",
                    tags: [],
                    category: {
                      id: transport.id,
                      name: "Transport",
                    },
                    cover_img: null,
                  },
                ]
              : [],
            count: hasResults ? 27 : 0,
            pagination: {
              page: Number(page),
              pageSize: 9,
              total: hasResults ? 27 : 0,
              totalPages: hasResults ? 3 : 1,
            },
          },
        });
      },
    ).as("explorerRequest");
  });

  it("resets pagination to page 1 when sorting changes", () => {
    cy.visit("./usecases?page=2");

    cy.wait("@categories");

    assertExplorerRequest({
      page: "2",
      sortBy: "created_at",
      sortOrder: "DESC",
    });

    cy.get(sortControl).select("title-ASC");

    assertExplorerRequest({
      page: "1",
      sortBy: "title",
      sortOrder: "ASC",
    });

    cy.location("search").should((search) => {
      const params = new URLSearchParams(search);

      expect(params.get("page")).to.be.null;
      expect(params.get("sortBy")).to.equal("title");
      expect(params.get("sortOrder")).to.equal("ASC");
    });
  });

  it("resets pagination when category changes from page 2", () => {
    cy.visit("./usecases?page=2");

    cy.wait("@categories");

    assertExplorerRequest({
      page: "2",
      sortBy: "created_at",
      sortOrder: "DESC",
    });

    cy.get(categoryControl).select(transport.id);

    assertExplorerRequest({
      category_id: transport.id,
      page: "1",
    });

    cy.location("search").should((search) => {
      const params = new URLSearchParams(search);

      expect(params.get("category_id")).to.equal(transport.id);
      expect(params.get("page")).to.be.null;
    });

    cy.get(categoryControl).select(environment.id);

    assertExplorerRequest({
      category_id: environment.id,
      page: "1",
    });

    cy.contains(
      "No use cases match these filters. Try a different search or select All categories.",
    ).should("be.visible");
  });

  it("combines search, category and sorting parameters", () => {
    cy.visit("./usecases");

    cy.wait("@categories");

    cy.get(searchInput).type("tram");

    assertExplorerRequest({
      search: "tram",
      search_by: "title",
      page: "1",
      sortBy: "created_at",
      sortOrder: "DESC",
    });

    cy.get(categoryControl).select(transport.id);

    assertExplorerRequest({
      search: "tram",
      search_by: "title",
      category_id: transport.id,
      page: "1",
    });

    cy.get(sortControl).select("title-DESC");

    assertExplorerRequest({
      search: "tram",
      search_by: "title",
      category_id: transport.id,
      sortBy: "title",
      sortOrder: "DESC",
      page: "1",
    });

    cy.location("search").should((search) => {
      const params = new URLSearchParams(search);

      expect(params.get("search")).to.equal("tram");
      expect(params.get("search_by")).to.equal("title");
      expect(params.get("category_id")).to.equal(transport.id);
      expect(params.get("sortBy")).to.equal("title");
      expect(params.get("sortOrder")).to.equal("DESC");
      expect(params.get("page")).to.be.null;
    });
  });

  it("restores search, category, sorting and pagination after refresh", () => {
    const url =
      `/usecases?search=tram` +
      `&search_by=title` +
      `&category_id=${transport.id}` +
      `&sortBy=title` +
      `&sortOrder=ASC` +
      `&page=2`;

    cy.visit(url);

    cy.wait("@categories");

    assertExplorerRequest({
      search: "tram",
      search_by: "title",
      category_id: transport.id,
      sortBy: "title",
      sortOrder: "ASC",
      page: "2",
    });

    cy.get(searchInput).should("have.value", "tram");

    cy.get(categoryControl).should(
      "have.value",
      transport.id,
    );

    cy.get(sortControl).should(
      "have.value",
      "title-ASC",
    );

    cy.contains("span", "Page 2 of 3").should("be.visible");

    // Verify that the same state survives a browser refresh.
    cy.reload();

    cy.wait("@categories");

    assertExplorerRequest({
      search: "tram",
      search_by: "title",
      category_id: transport.id,
      sortBy: "title",
      sortOrder: "ASC",
      page: "2",
    });

    cy.get(searchInput).should("have.value", "tram");

    cy.get(categoryControl).should(
      "have.value",
      transport.id,
    );

    cy.get(sortControl).should(
      "have.value",
      "title-ASC",
    );
  });

  it("keeps the latest search results when an older request is delayed", () => {
    // Older search: deliberately delayed response.
    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
        query: { search: "old" },
      },
      {
        delay: 2500,
        statusCode: 200,
        body: {
          success: true,
          data: [
            {
              id: "old-study",
              title: "OLD SEARCH RESULT",
              description: "Delayed result",
              tags: [],
            },
          ],
          count: 1,
          pagination: {
            page: 1,
            pageSize: 9,
            total: 1,
            totalPages: 1,
          },
        },
      },
    ).as("oldSearch");

    // Newer search: fast response.
    cy.intercept(
      {
        method: "GET",
        pathname: "/api/usecases",
        query: { search: "new" },
      },
      {
        delay: 50,
        statusCode: 200,
        body: {
          success: true,
          data: [
            {
              id: "new-study",
              title: "NEW SEARCH RESULT",
              description: "Latest result",
              tags: [],
            },
          ],
          count: 1,
          pagination: {
            page: 1,
            pageSize: 9,
            total: 1,
            totalPages: 1,
          },
        },
      },
    ).as("newSearch");

    cy.visit("./usecases");

    cy.wait("@categories");
    cy.wait("@explorerRequest");

    // Start the older search.
    cy.get(searchInput).type("old");

    // Confirm that the older request was intercepted.
    cy.get("@oldSearch.all").should("have.length", 1);

    // Start the newer search while the older response is delayed.
    cy.get(searchInput).clear().type("new");

    cy.wait("@newSearch");

    cy.contains("NEW SEARCH RESULT").should("be.visible");

    // Allow the delayed response time to finish.
    cy.wait(2700);

    // The stale response must not replace the latest results.
    cy.contains("NEW SEARCH RESULT").should("be.visible");
    cy.contains("OLD SEARCH RESULT").should("not.exist");
  });
});
