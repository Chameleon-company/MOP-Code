
"use client";

import React, {
  Suspense,
  useState,
  useEffect,
  useCallback,
  useRef,
} from "react";
import { useSearchParams } from "next/navigation";
import { useTranslations } from "next-intl";

import Header from "../../../components/Header";
import Footer from "../../../components/Footer";
import SearchBar, { LocalSearchMode } from "./searchbar";
import PreviewComponent from "./preview";
import { CATEGORY, CaseStudy } from "../../types";
import Tooglebutton from "../Tooglebutton/Tooglebutton";
import { apiFetch } from "@/lib/apiFetch";

const PAGE_SIZE = 9;

type PublicCategory = {
  id: string;
  category_name: string;
};

type ExplorerSort =
  | "created_at-DESC"
  | "created_at-ASC"
  | "title-ASC"
  | "title-DESC";

const UseCases: React.FC = () => {
  const t = useTranslations("usecases");
  const searchParams = useSearchParams();

  // Restore pagination from the URL.
  const initialPageParam = Number(searchParams.get("page"));

  const initialPage =
    Number.isInteger(initialPageParam) && initialPageParam > 0
      ? initialPageParam
      : 1;

  // Restore sorting from the URL.
  const requestedSortBy = searchParams.get("sortBy");

  const requestedSortOrder = (
    searchParams.get("sortOrder") ?? "DESC"
  ).toUpperCase();

  const initialSort: ExplorerSort =
    (requestedSortBy === "created_at" ||
      requestedSortBy === "title") &&
    (requestedSortOrder === "ASC" ||
      requestedSortOrder === "DESC")
      ? (`${requestedSortBy}-${requestedSortOrder}` as ExplorerSort)
      : "created_at-DESC";

  // Main page states.
  const [darkMode, setDarkMode] = useState(false);
  const [usecases, setUsecases] = useState<CaseStudy[]>([]);
  const [loading, setLoading] = useState(true);

  const [categories, setCategories] = useState<PublicCategory[]>([]);

  const [categoryStatus, setCategoryStatus] = useState<
    "loading" | "ready" | "error"
  >("loading");

  const [categoryId, setCategoryId] = useState(
    searchParams.get("category_id") ?? "",
  );

  const [resultsError, setResultsError] = useState(false);

  const [page, setPage] = useState(initialPage);

  const [sortOption, setSortOption] =
    useState<ExplorerSort>(initialSort);

  const [totalPages, setTotalPages] = useState(1);
  const [total, setTotal] = useState(0);

  // Restore search state from the URL.
  const initTerm =
    searchParams.get("tag_name") ??
    searchParams.get("search") ??
    "";

  const searchBy = searchParams.get("search_by");

  const initMode: LocalSearchMode = searchParams.get("tag_name")
    ? "tag"
    : searchBy === "tag"
      ? "tag"
      : "title";

  const [searchTerm, setSearchTerm] = useState<string>(initTerm);

  const [searchMode, setSearchMode] =
    useState<LocalSearchMode>(initMode);

  const [debouncedTerm, setDebouncedTerm] =
    useState<string>(initTerm);

  const [debouncedMode, setDebouncedMode] =
    useState<LocalSearchMode>(initMode);

  // Identify requests so an older response cannot replace newer results.
  const requestSequence = useRef(0);

  // Restore saved dark mode.
  useEffect(() => {
    const storedTheme = localStorage.getItem("theme");

    if (storedTheme === "dark") {
      setDarkMode(true);
      document.documentElement.classList.add("dark");
    }
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  const handleToggle = useCallback((value: boolean) => {
    setDarkMode(value);
    localStorage.setItem("theme", value ? "dark" : "light");
  }, []);

  // Load available categories.
  useEffect(() => {
    const controller = new AbortController();

    async function loadCategories() {
      try {
        const { data } = await apiFetch<{
          data: PublicCategory[];
        }>("/api/home/categories", {
          signal: controller.signal,
          silent: true,
        });

        if (!Array.isArray(data)) {
          throw new Error("Invalid categories response");
        }

        if (controller.signal.aborted) return;

        setCategories(data);
        setCategoryStatus("ready");
      } catch {
        if (!controller.signal.aborted) {
          setCategoryStatus("error");
        }
      }
    }

    loadCategories();

    return () => controller.abort();
  }, []);

  // Fetch use cases using the combined Explorer state.
  const fetchUsecases = useCallback(
    async (
      currentPage: number,
      term: string,
      mode: LocalSearchMode,
      selectedCategoryId: string,
      selectedSort: ExplorerSort,
      signal: AbortSignal,
    ) => {
      const requestId = ++requestSequence.current;

      setLoading(true);
      setResultsError(false);

      try {
        const params = new URLSearchParams({
          page: String(currentPage),
          pageSize: String(PAGE_SIZE),
        });

        // Category filter.
        if (selectedCategoryId) {
          params.set("category_id", selectedCategoryId);
        }

        // Search filter.
        if (term) {
          if (mode === "tag") {
            params.set("tag_name", term);
          } else {
            params.set("search", term);
            params.set("search_by", "title");
          }
        }

        // Sorting parameters.
        const [sortBy, sortOrder] = selectedSort.split("-");

        params.set("sortBy", sortBy);
        params.set("sortOrder", sortOrder);

        const json = await apiFetch<{
          success: boolean;
          data: any[];
          pagination?: {
            total: number;
            totalPages: number;
          };
        }>(`/api/usecases?${params.toString()}`, {
          signal,
          silent: true,
        });

        // Ignore requests that have been aborted or superseded.
        if (
          signal.aborted ||
          requestId !== requestSequence.current
        ) {
          return;
        }

        if (json.success) {
          const mapped: CaseStudy[] = (json.data || []).map(
            (u: any) => {
              // Support both object and string category shapes.
              const category =
                typeof u.category === "string"
                  ? u.category
                  : (u.category?.name ??
                    u.category?.title ??
                    u.category?.id ??
                    "");

              return {
                id: u.id,
                title: u.title,
                description: u.description ?? "",
                tags: (u.tags || []).map((tag: any) =>
                  typeof tag === "string" ? tag : tag.name,
                ),
                image: u.cover_img ?? "",
                category: String(category),
                htmlFile: "",
              };
            },
          );

          setUsecases(mapped);
          setTotal(json.pagination?.total ?? 0);
          setTotalPages(json.pagination?.totalPages ?? 1);
        } else {
          throw new Error("Invalid use cases response");
        }
      } catch {
        if (
          signal.aborted ||
          requestId !== requestSequence.current
        ) {
          return;
        }

        setResultsError(true);
        setUsecases([]);
        setTotal(0);
        setTotalPages(1);
      } finally {
        if (
          !signal.aborted &&
          requestId === requestSequence.current
        ) {
          setLoading(false);
        }
      }
    },
    [],
  );

  // Debounce live search input.
  useEffect(() => {
    if (
      searchTerm === debouncedTerm &&
      searchMode === debouncedMode
    ) {
      return;
    }

    const timer = setTimeout(() => {
      setDebouncedTerm(searchTerm);
      setDebouncedMode(searchMode);
      setPage(1);
    }, 350);

    return () => clearTimeout(timer);
  }, [
    searchTerm,
    searchMode,
    debouncedTerm,
    debouncedMode,
  ]);

  // Fetch only when the search input and committed search state match.
  // This prevents unnecessary requests while the user is still typing.
  useEffect(() => {
    if (
      searchTerm !== debouncedTerm ||
      searchMode !== debouncedMode
    ) {
      return;
    }

    const controller = new AbortController();

    fetchUsecases(
      page,
      debouncedTerm,
      debouncedMode,
      categoryId,
      sortOption,
      controller.signal,
    );

    return () => controller.abort();
  }, [
    page,
    debouncedTerm,
    debouncedMode,
    categoryId,
    sortOption,
    searchTerm,
    searchMode,
    fetchUsecases,
  ]);

  // Keep the URL synchronised with the committed Explorer state.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);

    // Remove legacy search parameters that are not controlled
    // by the current Explorer interface.
    params.delete("q");
    params.delete("tag");
    params.delete("tag_id");
    params.delete("tag_ids");

    // Search parameters.
    if (debouncedTerm) {
      if (debouncedMode === "tag") {
        params.set("tag_name", debouncedTerm);
        params.delete("search");
        params.delete("search_by");
      } else {
        params.set("search", debouncedTerm);
        params.set("search_by", "title");
        params.delete("tag_name");
      }
    } else {
      params.delete("search");
      params.delete("tag_name");
      params.delete("search_by");
    }

    // Category parameter.
    if (categoryId) {
      params.set("category_id", categoryId);
    } else {
      params.delete("category_id");
    }

    // Sorting parameters.
    const [sortBy, sortOrder] = sortOption.split("-");

    params.set("sortBy", sortBy);
    params.set("sortOrder", sortOrder);

    // Pagination parameter.
    if (page > 1) {
      params.set("page", String(page));
    } else {
      params.delete("page");
    }

    const query = params.toString();

    const updatedUrl = `${window.location.pathname}${
      query ? `?${query}` : ""
    }${window.location.hash}`;

    const currentUrl = `${window.location.pathname}${
      window.location.search
    }${window.location.hash}`;

    if (updatedUrl !== currentUrl) {
      window.history.replaceState(
        window.history.state,
        "",
        updatedUrl,
      );
    }
  }, [
    debouncedTerm,
    debouncedMode,
    categoryId,
    sortOption,
    page,
  ]);

  // Submit search immediately.
  const handleSearch = useCallback(
    (term: string, mode: LocalSearchMode, _cat: CATEGORY) => {
      setSearchTerm(term);
      setSearchMode(mode);
      setDebouncedTerm(term);
      setDebouncedMode(mode);
      setPage(1);
    },
    [],
  );

  // Live typing callback.
  const handleTermChange = useCallback(
    (term: string, mode: LocalSearchMode) => {
      setSearchTerm(term);
      setSearchMode(mode);
      setPage(1);
    },
    [],
  );

  // Change sorting and reset pagination.
  const handleSortChange = useCallback(
    (value: ExplorerSort) => {
      setSortOption(value);
      setPage(1);
    },
    [],
  );

  return (
    <div className="flex min-h-screen flex-col bg-[#f7f9fb] text-black transition-colors duration-200 dark:bg-gray-900 dark:text-white">
      <Header />

      <main className="flex-grow">
        <section className="relative overflow-hidden bg-gradient-to-br from-green-700 via-green-600 to-green-500 px-4 pb-20 pt-20 text-center dark:from-green-900 dark:via-green-800 dark:to-green-700">
          <div className="pointer-events-none absolute -left-16 -top-16 h-64 w-64 rounded-full bg-white/10 blur-2xl" />

          <div className="pointer-events-none absolute -bottom-12 -right-12 h-80 w-80 rounded-full bg-white/10 blur-2xl" />

          <div className="relative mx-auto max-w-3xl">
            <span className="mb-4 inline-block rounded-full bg-white/20 px-4 py-1 text-xs font-semibold uppercase tracking-widest text-green-100">
              {t("Melbourne Open Data")}
            </span>

            <h1
              className="mb-5 text-5xl text-white drop-shadow-sm sm:text-6xl font-[family-name:var(--font-barlow-condensed)]"
              style={{
                fontWeight: 900,
                fontStyle: "normal",
                letterSpacing: "-0.02em",
                textShadow: "2px 2px 8px rgba(0,0,0,0.35)",
              }}
            >
              {t("User Cases")}
            </h1>

            <p className="mx-auto max-w-2xl text-lg leading-relaxed text-green-100">
              {t("Page description")}
            </p>
          </div>

          <div className="absolute bottom-0 left-0 right-0 overflow-hidden leading-none">
            <svg
              viewBox="0 0 1440 40"
              xmlns="http://www.w3.org/2000/svg"
              className="block w-full fill-[#f7f9fb] dark:fill-gray-900"
            >
              <path d="M0,20 C360,40 1080,0 1440,20 L1440,40 L0,40 Z" />
            </svg>
          </div>
        </section>

        <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-10">
          {/* Search controls */}
          <SearchBar
            onSearch={handleSearch}
            onTermChange={handleTermChange}
            initialTerm={initTerm}
            initialMode={initMode}
          />

          {/* Category and sorting controls */}
          <div className="mb-6 flex flex-wrap items-center gap-3">
            <label
              htmlFor="use-case-category"
              className="text-sm font-medium"
            >
              {t("Category filter")}
            </label>

            <select
              id="use-case-category"
              className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm dark:border-gray-600 dark:bg-gray-800"
              value={categoryId}
              disabled={
                categoryStatus !== "ready" ||
                categories.length === 0
              }
              onChange={(event) => {
                const selectedCategoryId = event.target.value;

                setCategoryId(selectedCategoryId);

                // Commit any search currently entered.
                setDebouncedTerm(searchTerm);
                setDebouncedMode(searchMode);

                // A new category starts at page 1.
                setPage(1);
              }}
            >
              <option value="">
                {t("All categories")}
              </option>

              {categories.map(({ id, category_name }) => (
                <option key={id} value={id}>
                  {category_name}
                </option>
              ))}
            </select>

            <span
              role="status"
              className="text-sm text-gray-600 dark:text-gray-300"
            >
              {categoryStatus === "loading" &&
                t("Loading categories")}

              {categoryStatus === "error" &&
                t("Categories unavailable")}

              {categoryStatus === "ready" &&
                categories.length === 0 &&
                t("No categories")}
            </span>

            <label
              htmlFor="use-case-sort"
              className="text-sm font-medium"
            >
              {t("Sort by")}
            </label>

            <select
              id="use-case-sort"
              className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm dark:border-gray-600 dark:bg-gray-800"
              value={sortOption}
              onChange={(event) =>
                handleSortChange(
                  event.target.value as ExplorerSort,
                )
              }
            >
              <option value="created_at-DESC">
                {t("Newest first")}
              </option>

              <option value="created_at-ASC">
                {t("Oldest first")}
              </option>

              <option value="title-ASC">
                {t("Title A-Z")}
              </option>

              <option value="title-DESC">
                {t("Title Z-A")}
              </option>
            </select>
          </div>

          {/* Loading, error, empty and results states */}
          {loading ? (
            <div
              className="flex justify-center py-20"
              role="status"
              aria-label="Loading use cases"
            >
              <div className="h-10 w-10 animate-spin rounded-full border-4 border-green-200 border-t-green-600" />
            </div>
          ) : resultsError ? (
            <p role="alert" className="py-12 text-center">
              {t("Use cases unavailable")}
            </p>
          ) : usecases.length === 0 ? (
            <div className="flex min-h-[250px] items-center justify-center rounded-2xl border border-dashed border-gray-300 bg-gray-50 px-6 py-12 text-center dark:border-gray-700 dark:bg-gray-800">
              <p className="text-base font-medium text-gray-500 dark:text-gray-400">
                {categoryId
                  ? t("No category results")
                  : debouncedTerm
                    ? t("No results description")
                    : t("No use cases available")}
              </p>
            </div>
          ) : (
            <PreviewComponent
              caseStudies={usecases}
              page={page}
              totalPages={totalPages}
              total={total}
              onPageChange={setPage}
            />
          )}
        </div>
      </main>

      <div className="fixed bottom-4 right-4 z-50">
        <Tooglebutton onValueChange={handleToggle} />
      </div>

      <Footer />
    </div>
  );
};

export default function UseCasesPage() {
  return (
    <Suspense fallback={null}>
      <UseCases />
    </Suspense>
  );
}
