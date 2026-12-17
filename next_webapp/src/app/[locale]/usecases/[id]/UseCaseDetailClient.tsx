"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Link } from "@/i18n-navigation";
import { ArrowLeft, Download } from "lucide-react";
import Image, { type ImageProps } from "next/image";
import NotebookRenderer from "@/components/NotebookRenderer";

const FALLBACK_IMAGE = "/images/category-placeholder.png";

function ImageWithFallback({ src, ...props }: ImageProps) {
  const [imgSrc, setImgSrc] = useState(src || FALLBACK_IMAGE);

  useEffect(() => {
    setImgSrc(src || FALLBACK_IMAGE);
  }, [src]);

  return <Image {...props} src={imgSrc} onError={() => setImgSrc(FALLBACK_IMAGE)} />;
}

const UseCaseDetailClient: React.FC<{ id: string }> = ({ id }) => {
  const [useCase, setUseCase] = useState<any>(null);
  const [tags, setTags] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [metadataError, setMetadataError] = useState(false);
  const [loadedId, setLoadedId] = useState<string | null>(null);

  // Notebook/HTML body — fetched separately from GridFS via the dedicated
  // content route once metadata confirms content_file_id is actually set,
  // never inlined in the GET /api/usecases/[id] envelope.
  const [notebookText, setNotebookText] = useState<string | null>(null);
  const [contentLoading, setContentLoading] = useState(false);
  const [contentFailed, setContentFailed] = useState(false);
  const [contentAttempt, setContentAttempt] = useState(0);

  const retryContent = useCallback(() => {
    setNotebookText(null);
    setContentFailed(false);
    setContentLoading(true);
    setContentAttempt((attempt) => attempt + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setNotFound(false);
    setMetadataError(false);
    setUseCase(null);
    setTags([]);
    setLoadedId(null);
    setNotebookText(null);
    setContentLoading(false);
    setContentFailed(false);

    if (!id) {
      setLoadedId(id);
      setNotFound(true);
      setLoading(false);
      return () => controller.abort();
    }

    fetch(`/api/usecases/${id}`, { signal: controller.signal })
      .then(async (response) => {
        if (controller.signal.aborted) return null;
        if (response.status === 404) {
          setLoadedId(id);
          setNotFound(true);
          return null;
        }
        if (!response.ok) throw new Error(`Metadata request failed (${response.status})`);
        return response.json();
      })
      .then((ucJson) => {
        if (controller.signal.aborted) return;
        if (!ucJson) return;
        if (!ucJson.success || !ucJson.data) {
          setLoadedId(id);
          setNotFound(true);
          return;
        }

        setUseCase(ucJson.data);
        setLoadedId(id);
        // Tags are embedded directly on the Mongo doc now (denormalized),
        // so there's no separate join/lookup call needed here any more.
        setTags((ucJson.data.tags ?? []).map((t: any) => t.name));
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setLoadedId(id);
          setMetadataError(true);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [id]);

  useEffect(() => {
    if (!id || loadedId !== id || !useCase?.content_file_id) return;
    const controller = new AbortController();
    setNotebookText(null);
    setContentFailed(false);
    setContentLoading(true);
    fetch(`/api/usecases/${id}/content`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`Content request failed (${response.status})`);
        return response.text();
      })
      .then((text) => {
        if (controller.signal.aborted) return;
        setNotebookText(text);
        setContentFailed(false);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setNotebookText(null);
          setContentFailed(true);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setContentLoading(false);
      });

    return () => controller.abort();
  }, [id, loadedId, useCase?.content_file_id, contentAttempt]);

  if (loading || loadedId !== id) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-[#f7f9fb] dark:bg-gray-900">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-green-500 border-t-transparent" />
      </main>
    );
  }

  if (metadataError) {
    return (
      <main className="min-h-screen bg-[#f7f9fb] px-6 py-20 dark:bg-gray-900">
        <div className="mx-auto max-w-4xl rounded-3xl bg-white p-10 shadow-sm dark:bg-gray-800">
          <h1 className="text-3xl font-bold text-black dark:text-white">
            Unable to load this use case
          </h1>
          <p className="mt-3 text-gray-600 dark:text-gray-300">
            Please refresh the page and try again.
          </p>
        </div>
      </main>
    );
  }

  if (notFound || loadedId !== id || !useCase) {
    return (
      <main className="min-h-screen bg-[#f7f9fb] px-6 py-20 dark:bg-gray-900">
        <div className="mx-auto max-w-4xl rounded-3xl bg-white p-10 shadow-sm dark:bg-gray-800">
          <h1 className="text-3xl font-bold text-black dark:text-white">
            Use case not found
          </h1>
        </div>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#f7f9fb] px-6 py-12 dark:bg-gray-900">
      <div className="mx-auto max-w-5xl rounded-[28px] border border-gray-200 bg-white p-8 shadow-sm dark:border-gray-700 dark:bg-gray-800 sm:p-10">
        <div className="mb-6 inline-flex items-center rounded-full bg-green-50 px-4 py-1.5 text-sm font-semibold text-green-700 dark:bg-green-900/30 dark:text-green-300">
          Open Data Use Case
        </div>

        <h1 className="mb-4 text-4xl font-bold tracking-tight text-black dark:text-white sm:text-5xl">
          {useCase.title}
        </h1>

        {useCase.description && (
          <p className="mb-6 text-lg text-gray-600 dark:text-gray-300">
            {useCase.description}
          </p>
        )}

        {useCase.created_by_name && (
          <p className="mb-6 text-sm text-gray-500 dark:text-gray-400">
            Created by{" "}
            <span className="font-medium text-gray-700 dark:text-gray-200">
              {useCase.created_by_name}
            </span>
          </p>
        )}

        {tags.length > 0 && (
          <div className="mb-8 flex flex-wrap gap-2">
            {tags.map((tag) => (
              <span
                key={tag}
                className="rounded-full bg-gray-100 px-3 py-1 text-sm text-gray-700 dark:bg-gray-700 dark:text-gray-200"
              >
                {tag}
              </span>
            ))}
          </div>
        )}

        {useCase.cover_img && (
          <div className="relative mb-8 aspect-[16/9] w-full overflow-hidden rounded-2xl shadow-md">
            <ImageWithFallback
              src={useCase.cover_img}
              alt={useCase.title}
              fill
              sizes="(max-width: 768px) 100vw, 1024px"
              className="object-cover"
            />
          </div>
        )}

        {useCase.content_file_id ? (
          contentLoading ? (
            <div className="mb-8 flex items-center justify-center rounded-2xl border border-gray-200 bg-gray-50 p-10 dark:border-gray-700 dark:bg-gray-900">
              <div className="h-6 w-6 animate-spin rounded-full border-4 border-green-500 border-t-transparent" />
            </div>
          ) : notebookText !== null ? (
            // content_type drives rendering directly now — no more
            // JSON.parse-and-see-if-it-throws sniffing.
            useCase.content_type === "html" ? (
              // legacy HTML fallback, unchanged from before — the string is
              // fetched from GridFS now instead of arriving inline, but the
              // srcDoc rendering mechanism (and its opaque-origin semantics)
              // is left exactly as-is.
              <iframe
                srcDoc={notebookText}
                className="mb-8 w-full rounded-2xl border border-gray-200 dark:border-gray-700"
                style={{ height: "80vh", minHeight: "400px" }}
                title={useCase.title}
              />
            ) : (
              <div className="mb-8 rounded-2xl border border-gray-200 bg-white p-6 text-gray-800 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-200 [&_*]:dark:text-gray-200">
                <NotebookRenderer content={notebookText} />
              </div>
            )
          ) : contentFailed ? (
            <div className="mb-8 rounded-2xl border border-gray-200 bg-gray-50 p-6 text-gray-600 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-300">
              <p>Failed to load notebook content.</p>
              <button
                type="button"
                onClick={retryContent}
                className="mt-4 rounded-xl bg-green-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-green-700"
              >
                Retry
              </button>
            </div>
          ) : (
            <div className="mb-8 flex items-center justify-center rounded-2xl border border-gray-200 bg-gray-50 p-10 dark:border-gray-700 dark:bg-gray-900">
              <div className="h-6 w-6 animate-spin rounded-full border-4 border-green-500 border-t-transparent" />
            </div>
          )
        ) : (
          <div className="mb-8 rounded-2xl border border-gray-200 bg-gray-50 p-6 text-gray-600 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-300">
            No notebook content available for this use case.
          </div>
        )}

        <div className="flex flex-wrap gap-3">
          <Link
            href="/usecases"
            className="inline-flex items-center gap-2 rounded-xl border border-gray-200 bg-white px-4 py-2 text-sm font-medium text-green-600 shadow-sm transition hover:bg-gray-50 dark:border-gray-600 dark:bg-gray-700 dark:hover:bg-gray-600"
          >
            <ArrowLeft size={16} />
            Back to use cases
          </Link>

          {useCase.content_file_id && (
            <a
              href={`/api/usecases/${id}/content`}
              download={`${useCase.title}.ipynb`}
              className="inline-flex items-center gap-2 rounded-xl border border-gray-200 bg-white px-4 py-2 text-sm font-medium text-green-600 shadow-sm transition hover:bg-gray-50 dark:border-gray-600 dark:bg-gray-700 dark:hover:bg-gray-600"
            >
              <Download size={16} />
              Download .ipynb
            </a>
          )}
        </div>
      </div>
    </main>
  );
};

export default UseCaseDetailClient;
