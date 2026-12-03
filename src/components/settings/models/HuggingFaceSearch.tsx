import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { ChevronRight, ExternalLink, Loader2, X } from "lucide-react";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  commands,
  type HfRepoFiles,
  type HfRepoResult,
  type ModelInfo,
} from "@/bindings";
import { formatModelSize } from "@/lib/utils/format";
import { useModelStore } from "@/stores/modelStore";
import { cancelDownload, pickModel, usePlace } from "./modelEntries";

/** Wait this long after the last keystroke before asking the Hub. */
const DEBOUNCE_MS = 450;
const MIN_QUERY = 2;

const compact = new Intl.NumberFormat(undefined, { notation: "compact" });

/** The app's entry for a Hub file, once it has been added (any id scheme). */
const findModel = (
  models: ModelInfo[],
  repoId: string,
  filename: string,
): ModelInfo | undefined =>
  models.find(
    (m) =>
      m.filename === filename &&
      typeof m.source === "object" &&
      "HuggingFace" in m.source &&
      m.source.HuggingFace.repo_id === repoId,
  );

/** A converted sibling to suggest for a repo Handy can't load. */
const siblingSuggestion = (repoId: string): string | null => {
  const m = repoId.match(/^(.*?)[-_](ct2|ctranslate2|onnx|hf|transformers)$/i);
  return m ? `${m[1]}-ggml` : null;
};

type SearchState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "error"; error: string }
  | { status: "done"; results: HfRepoResult[] };

/**
 * Models from huggingface.co that transcribe-cpp can run, for the query typed
 * in the Models table. Picking a file adds it to the list and downloads it.
 */
export const HuggingFaceSearch: React.FC<{
  query: string;
  onSearch: (query: string) => void;
}> = ({ query, onSearch }) => {
  const { t } = useTranslation();
  const [state, setState] = useState<SearchState>({ status: "idle" });
  const q = query.trim();

  useEffect(() => {
    if (q.length < MIN_QUERY) {
      setState({ status: "idle" });
      return;
    }
    let stale = false;
    setState({ status: "loading" });
    const timer = setTimeout(async () => {
      try {
        const result = await commands.searchHfModels(q);
        if (stale) return;
        setState(
          result.status === "ok"
            ? { status: "done", results: result.data }
            : { status: "error", error: result.error },
        );
      } catch (e) {
        if (!stale) setState({ status: "error", error: String(e) });
      }
    }, DEBOUNCE_MS);
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [q]);

  if (state.status === "idle") return null;

  return (
    <section className="flex flex-col gap-[2px] px-[6px] pb-[6px]">
      <div className="flex h-[33px] items-center gap-[8px] px-[8px]">
        <span className="font-mono text-[11px] uppercase tracking-wide text-ink-2">
          {t("settings.models.hf.title")}
        </span>
        {state.status === "loading" && (
          <Loader2
            className="size-[12px] animate-spin text-ink-3"
            aria-hidden="true"
          />
        )}
      </div>
      {state.status === "error" && (
        <p className="px-[8px] py-[6px] text-small text-error">
          {t("settings.models.hf.error", { error: state.error })}
        </p>
      )}
      {state.status === "done" && state.results.length === 0 && (
        <p className="px-[8px] py-[6px] text-small text-ink-2">
          {t("settings.models.hf.noResults", { query: q })}
        </p>
      )}
      {state.status === "done" &&
        state.results.map((repo) => (
          <RepoRow key={repo.repo_id} repo={repo} onSearch={onSearch} />
        ))}
      {state.status === "done" && (
        <p className="px-[8px] pt-[6px] text-[11px] text-ink-3">
          {t("settings.models.hf.formats")}
        </p>
      )}
    </section>
  );
};

const RepoRow: React.FC<{
  repo: HfRepoResult;
  onSearch: (query: string) => void;
}> = ({ repo, onSearch }) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<HfRepoFiles | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loadable = repo.files.length > 0 && !repo.restricted;

  const toggle = async () => {
    if (!loadable) return;
    const next = !open;
    setOpen(next);
    if (!next || files) return;
    setError(null);
    const result = await commands.getHfRepoFiles(repo.repo_id);
    if (result.status === "ok") setFiles(result.data);
    else setError(result.error);
  };

  const suggestion = !loadable ? siblingSuggestion(repo.repo_id) : null;

  return (
    <div className="rounded-[7px]">
      <div
        role={loadable ? "button" : undefined}
        tabIndex={loadable ? 0 : undefined}
        aria-expanded={loadable ? open : undefined}
        onClick={toggle}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            void toggle();
          }
        }}
        className={`flex min-h-[40px] items-center gap-[10px] rounded-[7px] px-[8px] py-[6px] ${loadable ? "cursor-pointer hover:bg-wash focus:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary" : ""}`}
      >
        <ChevronRight
          className={`size-[14px] shrink-0 text-ink-3 transition-transform ${open ? "rotate-90" : ""} ${loadable ? "" : "invisible"}`}
          aria-hidden="true"
        />
        <div className="flex min-w-0 flex-1 flex-col">
          <span className="truncate text-sm font-medium text-text">
            {repo.repo_id}
          </span>
          <span className="truncate text-[12px] text-ink-2">
            {repo.restricted
              ? t("settings.models.hf.restricted")
              : loadable
                ? t("settings.models.hf.repoLine", {
                    count: repo.files.length,
                    downloads: compact.format(repo.downloads),
                  })
                : t("settings.models.hf.unsupported", {
                    format:
                      repo.format_hint ?? t("settings.models.hf.unknownFormat"),
                  })}
            {suggestion && (
              <>
                {" "}
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSearch(suggestion);
                  }}
                  className="cursor-pointer text-text underline decoration-line-strong underline-offset-[3px] hover:decoration-text"
                >
                  {t("settings.models.hf.trySibling", { repo: suggestion })}
                </button>
              </>
            )}
          </span>
        </div>
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            void openUrl(`https://huggingface.co/${repo.repo_id}`);
          }}
          title={t("settings.models.hf.openPage")}
          aria-label={t("settings.models.hf.openPage")}
          className="grid size-[24px] shrink-0 cursor-pointer place-items-center rounded-[7px] text-ink-3 hover:bg-line hover:text-text focus:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary"
        >
          <ExternalLink className="size-[13px]" aria-hidden="true" />
        </button>
      </div>
      {open && (
        <div className="ms-[32px] me-[8px] mb-[4px] flex flex-col gap-[2px]">
          {!files && !error && (
            <Loader2
              className="my-[6px] size-[14px] animate-spin text-ink-3"
              aria-hidden="true"
            />
          )}
          {error && <p className="py-[4px] text-small text-error">{error}</p>}
          {files?.files.map((file) => (
            <FileRow
              key={file.filename}
              repoId={files.repo_id}
              revision={files.revision}
              filename={file.filename}
              sizeMb={file.size_mb}
            />
          ))}
        </div>
      )}
    </div>
  );
};

const FileRow: React.FC<{
  repoId: string;
  revision: string;
  filename: string;
  sizeMb: number;
}> = ({ repoId, revision, filename, sizeMb }) => {
  const { t } = useTranslation();
  const model = useModelStore((s) => findModel(s.models, repoId, filename));
  const place = usePlace(model?.id ?? "");
  const percent = useModelStore((s) =>
    model ? (s.downloadProgress[model.id]?.percentage ?? 0) : 0,
  );
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const registered = !!model;

  const download = async () => {
    setError(null);
    if (model) {
      pickModel(model.id);
      return;
    }
    setAdding(true);
    try {
      const result = await commands.addHfModel(
        repoId,
        revision,
        filename,
        sizeMb,
      );
      if (result.status !== "ok") {
        setError(result.error);
        return;
      }
      await useModelStore.getState().loadModels();
      pickModel(result.data.id);
    } finally {
      setAdding(false);
    }
  };

  const action = (() => {
    if (adding) {
      return (
        <Loader2
          className="size-[14px] animate-spin text-ink-3"
          aria-hidden="true"
        />
      );
    }
    if (registered && (place === "downloading" || place === "checking")) {
      return (
        <span className="flex items-center gap-[6px] text-[12px] tabular-nums text-ink-2">
          {place === "checking"
            ? t("onboarding.download.checking")
            : `${Math.round(percent)}%`}
          <button
            type="button"
            onClick={() => cancelDownload(model!.id)}
            aria-label={t("settings.models.cancelDownload", {
              name: model!.name,
            })}
            className="grid size-[22px] cursor-pointer place-items-center rounded-[7px] text-ink-3 hover:bg-line hover:text-text"
          >
            <X className="size-[13px]" aria-hidden="true" />
          </button>
        </span>
      );
    }
    if (registered && place === "active") {
      return (
        <span className="text-[12px] text-ink-2">
          {t("settings.models.hf.inUse")}
        </span>
      );
    }
    if (registered && place === "loading") {
      return (
        <span className="text-[12px] text-ink-2">
          {t("settings.models.loading")}
        </span>
      );
    }
    const label =
      registered && place === "ready"
        ? t("settings.models.hf.use")
        : t("settings.models.download");
    return (
      <button
        type="button"
        onClick={download}
        className="h-[26px] cursor-pointer rounded-[7px] border border-line px-[10px] text-[12px] font-medium text-text hover:border-logo-primary hover:bg-wash focus:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary"
      >
        {label}
      </button>
    );
  })();

  return (
    <div className="flex min-h-[34px] items-center gap-[10px] rounded-[7px] px-[8px] hover:bg-wash">
      <div className="flex min-w-0 flex-1 flex-col">
        <span className="truncate font-mono text-[12px] text-text">
          {filename}
        </span>
        {error && <span className="text-[12px] text-error">{error}</span>}
      </div>
      <span className="shrink-0 text-[12px] tabular-nums text-ink-2">
        {formatModelSize(sizeMb)}
      </span>
      <span className="flex w-[110px] shrink-0 justify-end">{action}</span>
    </div>
  );
};
