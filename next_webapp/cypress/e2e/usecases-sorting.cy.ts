describe("Public Use Case Explorer sorting", () => {
    const sortControl = "#use-case-sort";
    const categoryControl = "#use-case-category";
    const searchInput = 'input[placeholder="Search use cases"]';

    const transport = {
        id: "64a000000000000000000001",
        category_name: "Transport",
    };

    const environment = {
        id: "64a000000000000000000002",
        category_name: "Environment",
    };

    beforeEach(() => {
        cy.intercept("GET", "/api/home/categories", {
            success: true,
            data: [transport, environment],
        }).as("categories");

        cy.intercept(
            { method: "GET", pathname: "/api/usecases" },
            (request) => {
                const {
                    sortBy,
                    sortOrder,
                    page,
                    category_id,
                    search,
                    tag_name,
                } = request.query;

                const currentPage = Number(page || 1);

                const records = Array.from({ length: 18 }, (_, index) => ({
                    id: `study-${index + 1}`,
                    title: `Tram study ${String(index + 1).padStart(2, "0")}`,
                    description: "A transport study",
                    tags: [{ name: "transit" }],
                    created_at: new Date(
                        Date.UTC(2026, 0, index + 1),
                    ).toISOString(),
                    updated_at: new Date(
                        Date.UTC(2026, 1, 18 - index),
                    ).toISOString(),
                }));

                const field =
                    sortBy === "title"
                        ? "title"
                        : sortBy === "updated_at"
                            ? "updated_at"
                            : "created_at";

                records.sort((a, b) => {
                    const comparison = a[field].localeCompare(b[field]);
                    return sortOrder === "asc"
                        ? comparison
                        : -comparison;
                });

                const start = (currentPage - 1) * 9;

                request.reply({
                    success: true,
                    data: records.slice(start, start + 9),
                    pagination: {
                        total: 18,
                        totalPages: 2,
                    },
                });

                if (category_id && search) {
                    request.alias = "combined";
                } else if (category_id) {
                    request.alias = "categorySort";
                } else if (search) {
                    request.alias = "searchSort";
                } else if (tag_name) {
                    request.alias = sortOrder === "asc" ? "tagSortOldest" : "tagSort";
                } else if (currentPage === 2) {
                    request.alias = "pageTwo";
                } else if (sortBy === "title") {
                    request.alias = "titleSort";
                } else if (sortBy === "updated_at") {
                    request.alias = "updatedSort";
                } else if (sortOrder === "asc") {
                    request.alias = "oldestSort";
                } else {
                    request.alias = "newestSort";
                }
            },
        );
    });

    it("defaults to Newest and exposes all four sorting options", () => {
        cy.visit("./usecases");

        cy.wait("@newestSort")
            .its("request.query")
            .should("deep.include", {
                sortBy: "created_at",
                sortOrder: "desc",
                page: "1",
                pageSize: "9",
            });

        cy.contains("label", "Sort by")
            .should("have.attr", "for", "use-case-sort");

        cy.get(sortControl)
            .should("be.visible")
            .and("have.value", "newest");

        cy.get(sortControl)
            .find("option")
            .should("have.length", 4);
    });

    it("requests Oldest sorting from the API", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("oldest");

        cy.wait("@oldestSort")
            .its("request.query")
            .should("deep.include", {
                sortBy: "created_at",
                sortOrder: "asc",
                page: "1",
            });

        cy.contains("Tram study 01").should("be.visible");
        cy.contains("Tram study 18").should("not.exist");
    });

    it("requests Title A-Z sorting from the API", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("title");

        cy.wait("@titleSort")
            .its("request.query")
            .should("deep.include", {
                sortBy: "title",
                sortOrder: "asc",
                page: "1",
            });
    });

    it("requests Recently updated sorting from the API", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("updated");

        cy.wait("@updatedSort")
            .its("request.query")
            .should("deep.include", {
                sortBy: "updated_at",
                sortOrder: "desc",
                page: "1",
            });
    });

    it("resets pagination when sorting changes", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.contains("span", "Page 1 of 2")
            .next("button")
            .click();

        cy.wait("@pageTwo");

        cy.contains("span", "Page 2 of 2")
            .should("be.visible");

        cy.get(sortControl).select("oldest");

        cy.wait("@oldestSort")
            .its("request.query")
            .should("deep.include", {
                sortBy: "created_at",
                sortOrder: "asc",
                page: "1",
            });

        cy.contains("span", "Page 1 of 2")
            .should("be.visible");
    });

    it("preserves sorting when navigating between pages", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("title");
        cy.wait("@titleSort");

        cy.contains("span", "Page 1 of 2")
            .next("button")
            .click();

        cy.wait("@pageTwo")
            .its("request.query")
            .should("deep.include", {
                sortBy: "title",
                sortOrder: "asc",
                page: "2",
                pageSize: "9",
            });

        cy.get(sortControl).should("have.value", "title");
    });

    it("preserves sorting when changing category filters", () => {
        cy.visit("./usecases");
        cy.wait(["@newestSort", "@categories"]);

        cy.get(sortControl).select("oldest");
        cy.wait("@oldestSort");

        cy.get(categoryControl).select("Transport");

        cy.wait("@categorySort")
            .its("request.query")
            .should("deep.include", {
                category_id: transport.id,
                sortBy: "created_at",
                sortOrder: "asc",
                page: "1",
            });

        cy.get(sortControl).should("have.value", "oldest");
    });

    it("preserves sorting when searching", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("title");
        cy.wait("@titleSort");

        cy.get(searchInput).type("tram");

        cy.wait("@searchSort")
            .its("request.query")
            .should("deep.include", {
                search: "tram",
                search_by: "title",
                sortBy: "title",
                sortOrder: "asc",
                page: "1",
            });

        cy.get(sortControl).should("have.value", "title");
    });

    it("combines sorting, category and search filters", () => {
        cy.visit("./usecases");
        cy.wait(["@newestSort", "@categories"]);

        cy.get(categoryControl).select("Transport");
        cy.wait("@categorySort");

        cy.get(searchInput).type("tram");
        cy.wait("@combined");

        cy.get(sortControl).select("updated");

        cy.wait("@combined")
            .its("request.query")
            .should("deep.include", {
                category_id: transport.id,
                search: "tram",
                search_by: "title",
                sortBy: "updated_at",
                sortOrder: "desc",
                page: "1",
            });
    });

    it("preserves tag search when changing sorting", () => {
        cy.visit("./usecases?tag_name=transit");

        cy.wait("@tagSort")
            .its("request.query")
            .should("deep.include", {
                tag_name: "transit",
                sortBy: "created_at",
                sortOrder: "desc",
                page: "1",
            });

        cy.get(sortControl).select("oldest");

        cy.wait("@tagSortOldest")
            .its("request.query")
            .should((query) => {
                expect(query).to.deep.include({
                    tag_name: "transit",
                    sortBy: "created_at",
                    sortOrder: "asc",
                    page: "1",
                });

                expect(query).not.to.have.property("search");
            });

        cy.get(sortControl).should("have.value", "oldest");
    });

    it("displays server-provided records across pages without duplicates", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("title");
        cy.wait("@titleSort");

        for (let i = 1; i <= 9; i++) {
            const title = `Tram study ${String(i).padStart(2, "0")}`;
            cy.contains(title).should("be.visible");
        }

        cy.contains("Tram study 10").should("not.exist");

        cy.contains("span", "Page 1 of 2")
            .next("button")
            .click();

        cy.wait("@pageTwo");

        for (let i = 10; i <= 18; i++) {
            cy.contains(`Tram study ${i}`).should("be.visible");
        }

        for (let i = 1; i <= 9; i++) {
            const title = `Tram study ${String(i).padStart(2, "0")}`;
            cy.contains(title).should("not.exist");
        }
    });

    it("restores default Newest sorting after a reload", () => {
        cy.visit("./usecases");
        cy.wait("@newestSort");

        cy.get(sortControl).select("oldest");
        cy.wait("@oldestSort");

        cy.reload();

        cy.wait("@newestSort")
            .its("request.query")
            .should("deep.include", {
                sortBy: "created_at",
                sortOrder: "desc",
                page: "1",
            });

        cy.get(sortControl).should("have.value", "newest");
    });
});