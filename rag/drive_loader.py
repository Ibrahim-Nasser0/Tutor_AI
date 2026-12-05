"""Google Drive / Docs / Slides share-link parser, safe downloader, and RAG ingest helper."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, unquote, urlsplit

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from config.settings import SETTINGS
from engine.schemas import normalize_course_code
from rag.schemas import RagDocumentRecord, RagScope
from rag.vector_store import (
    HybridLectureStore,
    RagExternalFetchError,
    RagIngestResult,
    RagNotFoundError,
    RagPayloadTooLargeError,
    RagPermissionError,
    RagQuotaExceededError,
    RagValidationError,
)

ALLOWED_LECTURE_EXTENSIONS = frozenset({".pdf", ".pptx", ".txt", ".md"})
ALLOWED_ENTRY_HOSTS = frozenset(
    {
        "drive.google.com",
        "docs.google.com",
        "drive.usercontent.google.com",
    }
)
VALID_FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")
SLIDES_URL_RE = re.compile(r"/presentation/(?:u/\d+/)?d/([A-Za-z0-9_-]{10,})")
DOCS_URL_RE = re.compile(r"/document/(?:u/\d+/)?d/([A-Za-z0-9_-]{10,})")
SHEETS_URL_RE = re.compile(r"/spreadsheets/(?:u/\d+/)?d/([A-Za-z0-9_-]{10,})")
DRIVE_FOLDER_RE = re.compile(r"/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]{10,})")
DRIVE_FOLDER_PREFIX_RE = re.compile(r"/drive/(?:u/\d+/)?folders/")
DRIVE_FILE_RE = re.compile(r"/file/(?:u/\d+/)?d/([A-Za-z0-9_-]{10,})")
CONTENT_DISP_EXT_RE = re.compile(
    r"""filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;\r\n]+)|filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\r\n]+)""",
    re.IGNORECASE,
)

DOWNLOAD_CHUNK_BYTES = 65536
HTML_PREVIEW_MAX_BYTES = 512 * 1024


class DriveResourceInfo(BaseModel):
    """Normalized Google Drive / Docs / Slides / Folder target parsed from a share URL."""

    file_id: str
    resource_kind: Literal["file", "slides", "docs", "folder"]
    download_url: str
    default_extension: str = ""
    canonical_key: str


class DownloadedDriveFile(BaseModel):
    """Metadata for a lecture file downloaded safely into a temporary directory."""

    file_path: Path
    file_name: str
    resource: DriveResourceInfo
    size_bytes: int


class DriveFolderEntry(BaseModel):
    """Single supported file entry discovered inside a public Google Drive folder."""

    title: str
    share_url: str
    resource: DriveResourceInfo


class DriveFolderListing(BaseModel):
    """Parsed contents of a public Google Drive folder listing page."""

    folder_id: str
    folder_title: str = ""
    entries: list[DriveFolderEntry] = Field(default_factory=list)
    skipped_files: list[dict[str, str]] = Field(default_factory=list)


class RagDriveIngestResult(BaseModel):
    """Backward-compatible single-file or folder Drive ingestion outcome."""

    document: RagDocumentRecord
    deduplicated: bool = False
    documents: list[RagDocumentRecord] = Field(default_factory=list)
    ingested_count: int = 1
    deduplicated_count: int = 0
    skipped_files: list[dict[str, str]] = Field(default_factory=list)
    source_kind: Literal["file", "folder"] = "file"
    folder_title: str | None = None


def normalize_drive_file_name(raw_name: str | None) -> str | None:
    """Clean Swagger placeholders ('string') and local path/URL strings to a plain filename."""
    if raw_name is None:
        return None
    cleaned = raw_name.strip()
    if not cleaned or cleaned.lower() in {"string", "null", "none"}:
        return None
    if cleaned.lower().startswith("file://"):
        cleaned = unquote(urlsplit(cleaned).path or cleaned)
    else:
        cleaned = unquote(cleaned)
    cleaned = cleaned.replace("\\", "/")
    name = PurePosixPath(cleaned).name.strip()
    if not name or name.lower() in {"string", "null", "none"}:
        return None
    return name


def _is_google_download_host(host: str) -> bool:
    clean = host.strip().lower()
    if not clean or clean == "accounts.google.com":
        return False
    return (
        clean == "google.com"
        or clean.endswith(".google.com")
        or clean == "googleusercontent.com"
        or clean.endswith(".googleusercontent.com")
    )


def parse_google_drive_url(raw_url: str) -> DriveResourceInfo:
    """Validate and convert a Google Drive file/folder/Slides/Docs URL."""
    url = (raw_url or "").strip()
    if not url:
        raise RagValidationError("Google Drive URL cannot be empty.")

    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise RagValidationError(
            "Invalid URL format. Provide a valid https://drive.google.com or https://docs.google.com link."
        )

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_ENTRY_HOSTS:
        raise RagValidationError(
            f"Unsupported host '{host}'. Only Google Drive and Google Docs/Slides links are allowed."
        )

    path = parsed.path or ""
    folder_match = DRIVE_FOLDER_RE.search(path)
    if folder_match:
        folder_id = folder_match.group(1)
        return DriveResourceInfo(
            file_id=folder_id,
            resource_kind="folder",
            download_url=f"https://drive.google.com/embeddedfolderview?id={folder_id}",
            default_extension="",
            canonical_key=f"gdrive:folder:{folder_id}",
        )
    if DRIVE_FOLDER_PREFIX_RE.search(path):
        raise RagValidationError(
            "Could not extract a valid Google Drive folder ID from the provided URL."
        )
    if SHEETS_URL_RE.search(path):
        raise RagValidationError(
            "Google Spreadsheets links are not supported as lecture files; use PDF, PPTX, Google Slides, or Google Docs."
        )

    slides_match = SLIDES_URL_RE.search(path)
    if slides_match:
        fid = slides_match.group(1)
        return DriveResourceInfo(
            file_id=fid,
            resource_kind="slides",
            download_url=f"https://docs.google.com/presentation/d/{fid}/export/pptx",
            default_extension=".pptx",
            canonical_key=f"gdrive:slides:{fid}",
        )

    docs_match = DOCS_URL_RE.search(path)
    if docs_match:
        fid = docs_match.group(1)
        return DriveResourceInfo(
            file_id=fid,
            resource_kind="docs",
            download_url=f"https://docs.google.com/document/d/{fid}/export?format=pdf",
            default_extension=".pdf",
            canonical_key=f"gdrive:docs:{fid}",
        )

    file_match = DRIVE_FILE_RE.search(path)
    file_id = file_match.group(1) if file_match else None
    if not file_id:
        qs = parse_qs(parsed.query)
        cand = (qs.get("id") or [""])[0].strip()
        if VALID_FILE_ID_RE.match(cand):
            file_id = cand

    if not file_id or not VALID_FILE_ID_RE.match(file_id):
        raise RagValidationError(
            "Could not extract a valid Google Drive file ID from the provided URL."
        )

    return DriveResourceInfo(
        file_id=file_id,
        resource_kind="file",
        download_url=f"https://drive.google.com/uc?export=download&id={file_id}",
        default_extension="",
        canonical_key=f"gdrive:file:{file_id}",
    )


def _extract_filename_from_headers(headers: httpx.Headers) -> str | None:
    cd = headers.get("content-disposition") or ""
    match = CONTENT_DISP_EXT_RE.search(cd)
    if not match:
        return None
    raw_name = match.group(1) or match.group(2) or match.group(3) or ""
    cleaned = Path(unquote(raw_name.strip().strip('"'))).name
    return cleaned or None


def _extract_virus_scan_confirm_url(html_text: str, base_url: str) -> str | None:
    """Parse Google Drive's large-file virus-scan HTML confirmation form or link."""
    soup = BeautifulSoup(html_text, "html.parser")
    form = soup.find("form", id="download-form") or soup.find("form")
    if form and form.get("action"):
        action = str(form["action"]).strip()
        parsed_action = urlsplit(action)
        if parsed_action.scheme in {"", "https"} and (
            not parsed_action.hostname or _is_google_download_host(parsed_action.hostname)
        ):
            params: dict[str, str] = {}
            for inp in form.find_all("input"):
                name = inp.get("name")
                val = inp.get("value")
                if name and val is not None:
                    params[str(name)] = str(val)
            base_action = (
                action
                if parsed_action.scheme == "https"
                else f"https://drive.usercontent.google.com{action}"
            )
            if params:
                sep = "&" if "?" in base_action else "?"
                return f"{base_action}{sep}{urlencode(params)}"
            return base_action

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if "confirm=" in href and ("export=download" in href or "download?" in href):
            if href.startswith("/"):
                return f"https://drive.google.com{href}"
            parsed_href = urlsplit(href)
            if parsed_href.scheme == "https" and _is_google_download_host(
                parsed_href.hostname or ""
            ):
                return href
    return None


def _resolve_extension(
    *,
    dest: Path,
    override_file_name: str | None,
    header_file_name: str | None,
    default_ext: str,
    content_type: str,
    resource_id: str,
) -> tuple[str, str]:
    """Determine a safe filename + allowed suffix from name, MIME type, or magic bytes."""
    for cand in (override_file_name, header_file_name):
        if cand:
            safe_name = Path(cand).name
            suffix = Path(safe_name).suffix.lower()
            if suffix in ALLOWED_LECTURE_EXTENSIONS:
                return safe_name, suffix

    ct_lower = content_type.split(";")[0].strip().lower()
    inferred_ext = default_ext

    head = b""
    with dest.open("rb") as handle:
        head = handle.read(1024)

    if head.startswith(b"%PDF-") or ct_lower == "application/pdf":
        inferred_ext = ".pdf"
    elif (
        zipfile.is_zipfile(dest)
        or ct_lower
        == "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    ):
        if zipfile.is_zipfile(dest):
            with zipfile.ZipFile(dest) as zf:
                names = set(zf.namelist())
            if "ppt/presentation.xml" in names or any(
                n.startswith("ppt/slides/") for n in names
            ):
                inferred_ext = ".pptx"
        elif ct_lower == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
            inferred_ext = ".pptx"
    elif ct_lower in {"text/plain", "text/markdown"} and inferred_ext not in ALLOWED_LECTURE_EXTENSIONS:
        inferred_ext = ".md" if ct_lower == "text/markdown" else ".txt"
    elif not inferred_ext:
        # Fallback UTF-8 plain-text sniff (reject arbitrary binary blobs)
        if b"\x00" not in head:
            try:
                head.decode("utf-8")
                inferred_ext = ".txt"
            except UnicodeDecodeError:
                pass

    if inferred_ext not in ALLOWED_LECTURE_EXTENSIONS:
        raise RagValidationError(
            "Downloaded Google Drive file is not a supported lecture format (.pdf, .pptx, .txt, .md)."
        )

    base_stem = (
        Path(override_file_name or header_file_name or f"drive_{resource_id}").stem
        or f"drive_{resource_id}"
    )
    return f"{base_stem}{inferred_ext}", inferred_ext


def download_google_drive_file(
    drive_url: str,
    dest_dir: Path,
    *,
    override_file_name: str | None = None,
    max_bytes: int | None = None,
    timeout_seconds: float | None = None,
    http_client: httpx.Client | None = None,
) -> DownloadedDriveFile:
    """Safely download a public Google Drive/Slides/Docs lecture file into dest_dir."""
    resource = parse_google_drive_url(drive_url)
    size_limit = max_bytes if max_bytes is not None else SETTINGS.rag_max_upload_bytes
    timeout = timeout_seconds if timeout_seconds is not None else SETTINGS.rag_llm_timeout_seconds

    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_dest = dest_dir / f"raw_{resource.file_id}.bin"

    client_ctx = (
        nullcontext(http_client)
        if http_client is not None
        else httpx.Client(timeout=timeout, follow_redirects=True)
    )

    try:
        with client_ctx as client:
            current_url = resource.download_url
            header_name: str | None = None
            content_type = ""
            total_written = 0

            for attempt in range(2):
                total_written = 0
                try:
                    stream_ctx = client.stream("GET", current_url, follow_redirects=True)
                except TypeError:
                    stream_ctx = client.stream("GET", current_url)
                with stream_ctx as resp:
                    final_host = (urlsplit(str(resp.url)).hostname or "").lower()
                    if final_host == "accounts.google.com":
                        raise RagValidationError(
                            "ملف Google Drive خاص أو يتطلب تسجيل دخول — اجعل المشاركة (Anyone with the link)."
                        )
                    if final_host and not _is_google_download_host(final_host):
                        raise RagValidationError(
                            f"Blocked unexpected redirect host '{final_host}' while downloading Drive file."
                        )

                    if resp.status_code in {401, 403}:
                        raise RagValidationError(
                            "لا يمكن الوصول إلى ملف Google Drive (صلاحية مرفوضة 401/403) — تأكد من مشاركته للعامة (Anyone with the link)."
                        )
                    if resp.status_code == 404:
                        raise RagValidationError(
                            "ملف Google Drive غير موجود (404) — تحقق من صحة الرابط."
                        )
                    if resp.status_code >= 400:
                        raise RagExternalFetchError(
                            f"Google Drive returned HTTP {resp.status_code}."
                        )

                    content_type = (resp.headers.get("content-type") or "").lower()
                    header_name = _extract_filename_from_headers(resp.headers)

                    if "text/html" in content_type:
                        preview_buf = bytearray()
                        for chunk in resp.iter_bytes(chunk_size=16384):
                            preview_buf.extend(chunk)
                            if len(preview_buf) >= HTML_PREVIEW_MAX_BYTES:
                                break
                        html_text = bytes(preview_buf).decode("utf-8", errors="ignore")
                        confirm_url = _extract_virus_scan_confirm_url(
                            html_text, str(resp.url)
                        )
                        if attempt == 0 and confirm_url:
                            current_url = confirm_url
                            continue
                        raise RagValidationError(
                            "Google Drive returned an HTML page instead of the lecture file. Verify sharing is set to 'Anyone with the link'."
                        )

                    with raw_dest.open("wb") as out:
                        for chunk in resp.iter_bytes(chunk_size=DOWNLOAD_CHUNK_BYTES):
                            if not chunk:
                                continue
                            total_written += len(chunk)
                            if total_written > size_limit:
                                raise RagPayloadTooLargeError(
                                    f"Google Drive file exceeds maximum allowed size ({size_limit // (1024 * 1024)} MB)."
                                )
                            out.write(chunk)
                    break
    except (RagValidationError, RagPayloadTooLargeError, RagExternalFetchError):
        raise
    except httpx.HTTPError as exc:
        raise RagExternalFetchError(
            f"Failed to download Google Drive lecture file: {exc.__class__.__name__}"
        ) from exc

    if total_written == 0:
        raise RagValidationError("Downloaded Google Drive file is empty.")

    final_name, ext = _resolve_extension(
        dest=raw_dest,
        override_file_name=override_file_name,
        header_file_name=header_name,
        default_ext=resource.default_extension,
        content_type=content_type,
        resource_id=resource.file_id,
    )
    final_path = dest_dir / f"drive_{resource.file_id}{ext}"
    if final_path != raw_dest:
        raw_dest.replace(final_path)

    return DownloadedDriveFile(
        file_path=final_path,
        file_name=final_name,
        resource=resource,
        size_bytes=total_written,
    )


def _drive_cache_key(
    *,
    canonical_key: str,
    scope: RagScope,
    owner_id: str,
    course_code: str | None,
) -> str:
    norm_course = normalize_course_code(course_code) if course_code and course_code.strip() else ""
    raw = json.dumps([canonical_key, scope, owner_id.strip(), norm_course], sort_keys=True)
    return "rag:drive_src:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def list_google_drive_folder_entries(
    folder_url: str,
    *,
    filter_file_name: str | None = None,
    max_entries: int | None = None,
    timeout_seconds: float | None = None,
    http_client: httpx.Client | None = None,
) -> DriveFolderListing:
    """List supported lecture files inside a public Google Drive folder URL."""
    resource = parse_google_drive_url(folder_url)
    if resource.resource_kind != "folder":
        raise RagValidationError("Expected a Google Drive folder URL.")

    limit = max_entries if max_entries is not None else SETTINGS.rag_max_personal_docs_per_student
    timeout = timeout_seconds if timeout_seconds is not None else SETTINGS.rag_llm_timeout_seconds
    target_name = normalize_drive_file_name(filter_file_name)

    client_ctx = (
        nullcontext(http_client)
        if http_client is not None
        else httpx.Client(timeout=timeout, follow_redirects=True)
    )
    try:
        with client_ctx as client:
            try:
                resp = client.get(resource.download_url, follow_redirects=True)
            except TypeError:
                resp = client.get(resource.download_url)
    except httpx.HTTPError as exc:
        raise RagExternalFetchError(
            f"Failed to fetch Google Drive folder listing: {exc.__class__.__name__}"
        ) from exc

    final_host = (urlsplit(str(resp.url)).hostname or "").lower()
    if final_host == "accounts.google.com" or resp.status_code in {401, 403}:
        raise RagValidationError(
            "مجلد Google Drive خاص أو يتطلب تسجيل دخول — تأكد من مشاركته للعامة (Anyone with the link)."
        )
    if resp.status_code == 404:
        raise RagValidationError("مجلد Google Drive غير موجود (404) — تحقق من صحة الرابط.")
    if resp.status_code >= 400:
        raise RagExternalFetchError(
            f"Google Drive folder endpoint returned HTTP {resp.status_code}."
        )

    soup = BeautifulSoup(resp.text or "", "html.parser")
    raw_title = soup.title.string.strip() if soup.title and soup.title.string else ""
    folder_title = re.sub(r"\s*-\s*Google Drive$", "", raw_title).strip()

    supported: list[DriveFolderEntry] = []
    skipped: list[dict[str, str]] = []

    for entry_el in soup.select(".flip-entry"):
        anchor = entry_el.find("a", href=True)
        title_el = entry_el.select_one(".flip-entry-title")
        if anchor is None or title_el is None:
            continue
        title = title_el.get_text(" ", strip=True)
        href = str(anchor["href"]).strip()
        if not title or not href:
            continue
        if DRIVE_FOLDER_PREFIX_RE.search(href):
            skipped.append({"file_name": title, "reason": "subfolder_skipped"})
            continue

        try:
            item_res = parse_google_drive_url(href)
        except RagValidationError:
            skipped.append({"file_name": title, "reason": "unsupported_drive_type"})
            continue

        suffix = Path(title).suffix.lower()
        if (
            item_res.resource_kind == "file"
            and suffix
            and suffix not in ALLOWED_LECTURE_EXTENSIONS
        ):
            skipped.append({"file_name": title, "reason": f"unsupported_extension:{suffix}"})
            continue

        supported.append(
            DriveFolderEntry(title=title, share_url=href, resource=item_res)
        )

    if target_name is not None:
        target_low = target_name.lower()
        target_stem_low = Path(target_name).stem.lower()
        matched = [
            e
            for e in supported
            if e.title.lower() == target_low or Path(e.title).stem.lower() == target_stem_low
        ]
        if not matched:
            available = ", ".join(e.title for e in supported[:10]) or "لا توجد ملفات مدعومة"
            raise RagValidationError(
                f"لم يتم العثور على الملف '{target_name}' داخل المجلد '{folder_title or resource.file_id}'. الملفات المتاحة: {available}"
            )
        supported = matched

    if len(supported) > limit:
        for overflow in supported[limit:]:
            skipped.append({"file_name": overflow.title, "reason": "folder_item_limit_reached"})
        supported = supported[:limit]

    if not supported:
        raise RagValidationError(
            "لم يتم العثور على ملفات محاضرات مدعومة (.pdf, .pptx, .txt, .md, Google Slides/Docs) داخل هذا المجلد."
        )

    return DriveFolderListing(
        folder_id=resource.file_id,
        folder_title=folder_title,
        entries=supported,
        skipped_files=skipped,
    )


def _ingest_single_drive_resource(
    *,
    store: HybridLectureStore,
    resource: DriveResourceInfo,
    drive_url: str,
    scope: RagScope,
    owner_id: str,
    course_code: str | None,
    override_file_name: str | None,
    is_admin: bool,
    refresh: bool,
    max_bytes: int | None,
    http_client: httpx.Client | None,
) -> RagIngestResult:
    cache_key = _drive_cache_key(
        canonical_key=resource.canonical_key,
        scope=scope,
        owner_id=owner_id,
        course_code=course_code,
    )
    if not refresh:
        cached = store.get_cache(cache_key)
        if cached and cached.get("document_id"):
            try:
                existing_doc = store.get_document(
                    str(cached["document_id"]), requester_id=owner_id
                )
                return RagIngestResult(document=existing_doc, deduplicated=True)
            except (RagNotFoundError, RagPermissionError):
                pass

    with tempfile.TemporaryDirectory() as tmp_dir:
        downloaded = download_google_drive_file(
            drive_url,
            Path(tmp_dir),
            override_file_name=override_file_name,
            max_bytes=max_bytes,
            http_client=http_client,
        )
        result = store.ingest_file(
            file_path=downloaded.file_path,
            scope=scope,
            owner_id=owner_id,
            course_code=course_code,
            display_file_name=downloaded.file_name,
            is_admin=is_admin,
        )

    store.set_cache(
        cache_key,
        "drive_source",
        {
            "document_id": result.document.document_id,
            "canonical_key": resource.canonical_key,
        },
    )
    return result


def ingest_drive_url_into_store(
    *,
    store: HybridLectureStore,
    drive_url: str,
    scope: RagScope,
    owner_id: str,
    course_code: str | None = None,
    override_file_name: str | None = None,
    is_admin: bool = False,
    refresh: bool = False,
    max_bytes: int | None = None,
    http_client: httpx.Client | None = None,
) -> RagDriveIngestResult:
    """Download and ingest a Google Drive file, Docs, Slides, or public Folder into HybridLectureStore."""
    if scope == "official" and not is_admin:
        raise RagPermissionError("Only admins may ingest official course lectures.")

    resource = parse_google_drive_url(drive_url)
    cleaned_owner = owner_id.strip()
    if not cleaned_owner:
        raise RagValidationError("owner_id cannot be blank.")

    cleaned_override = normalize_drive_file_name(override_file_name)

    if resource.resource_kind != "folder":
        res = _ingest_single_drive_resource(
            store=store,
            resource=resource,
            drive_url=drive_url,
            scope=scope,
            owner_id=cleaned_owner,
            course_code=course_code,
            override_file_name=cleaned_override,
            is_admin=is_admin,
            refresh=refresh,
            max_bytes=max_bytes,
            http_client=http_client,
        )
        return RagDriveIngestResult(
            document=res.document,
            deduplicated=res.deduplicated,
            documents=[res.document],
            ingested_count=0 if res.deduplicated else 1,
            deduplicated_count=1 if res.deduplicated else 0,
            skipped_files=[],
            source_kind="file",
        )

    listing = list_google_drive_folder_entries(
        drive_url,
        filter_file_name=cleaned_override,
        http_client=http_client,
    )
    docs: list[RagDocumentRecord] = []
    skipped = list(listing.skipped_files)
    new_count = 0
    dedup_count = 0

    for entry in listing.entries:
        try:
            item_res = _ingest_single_drive_resource(
                store=store,
                resource=entry.resource,
                drive_url=entry.share_url,
                scope=scope,
                owner_id=cleaned_owner,
                course_code=course_code,
                override_file_name=entry.title,
                is_admin=is_admin,
                refresh=refresh,
                max_bytes=max_bytes,
                http_client=http_client,
            )
            docs.append(item_res.document)
            if item_res.deduplicated:
                dedup_count += 1
            else:
                new_count += 1
        except (RagPermissionError, RagQuotaExceededError):
            raise
        except RagValidationError as exc:
            skipped.append({"file_name": entry.title, "reason": str(exc)})

    if not docs:
        raise RagValidationError(
            "تعذر استخراج نص قابل للفهرسة من ملفات هذا المجلد (قد تكون ملفات مصورة بدون نص)."
        )

    return RagDriveIngestResult(
        document=docs[0],
        deduplicated=(new_count == 0 and dedup_count > 0),
        documents=docs,
        ingested_count=new_count,
        deduplicated_count=dedup_count,
        skipped_files=skipped,
        source_kind="folder",
        folder_title=listing.folder_title or None,
    )
