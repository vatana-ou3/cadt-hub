"""Central configuration: paths and pipeline parameters."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Raw inputs (read-only). Each export = moodle_courses.json + downloads/.
MOODLE_DIR = ROOT / "moodle_data"
MOODLE_JSON = MOODLE_DIR / "moodle_courses.json"
PRIMARY_CONTRIBUTOR = "vatana"                     # owner of the export in moodle_data/
CONTRIBUTORS_DIR = MOODLE_DIR / "contributors"     # friends' exports: contributors/<name>/

# Generated artifacts
DATA_DIR = ROOT / "data"
CONTRIB_DIR = DATA_DIR / "contrib"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
DOCS_JSONL = PROCESSED_DIR / "docs.jsonl"
CHUNKS_JSONL = PROCESSED_DIR / "chunks.jsonl"
LINKS_JSONL = PROCESSED_DIR / "links.jsonl"
INGEST_REPORT = PROCESSED_DIR / "ingest_report.json"
DATA_CARD = DATA_DIR / "DATA_CARD.md"

# --- Ingest -----------------------------------------------------------------
# File types we extract text from (lower-case extensions).
TEXT_EXTS = {".pdf", ".pptx", ".ppt", ".docx", ".ipynb", ".xlsx",
             ".txt", ".csv", ".rmd", ".md", ".r", ".py"}
MEDIA_EXTS = {".mp4", ".flv", ".mp3", ".avi", ".mov", ".png", ".jpg", ".jpeg", ".gif"}
ARCHIVE_EXTS = {".zip"}

# Zip members: skip tool/hidden folders and oversized members.
ZIP_SKIP_DIR_PARTS = {"__macosx", ".rproj.user", ".git", "node_modules", ".ipynb_checkpoints"}
ZIP_MAX_MEMBER_BYTES = 50 * 1024 * 1024

# Moodle modules without files that are still worth indexing as "pages"
# (title + course only). Attendance and forums are skipped as noise.
MOODLE_PAGE_TYPES = {"assign", "quiz", "url", "hvp", "pdfannotator", "page", "book", "lesson"}

# Spreadsheet / CSV extraction caps
SHEET_MAX_ROWS = 60
CSV_MAX_LINES = 60

# Header/footer stripping: a short line repeated on >= this fraction of pages
BOILERPLATE_MIN_UNITS = 5
BOILERPLATE_FRACTION = 0.5
BOILERPLATE_MAX_LEN = 80

# Scanned-PDF detection: average extracted chars per page below this
MIN_CHARS_PER_PAGE = 30

# Near-duplicate detection (MinHash over word shingles)
SHINGLE_SIZE = 5
MINHASH_PERMS = 128
MINHASH_SEED = 13
DUP_JACCARD = 0.9          # >= this -> duplicate, dropped from the index
NEAR_DUP_JACCARD = 0.5     # >= this -> reported as near-duplicate, kept
MIN_SHINGLES_FOR_NEAR_DUP = 20
# Same folder + same file name, different format ("Lab 06.Rmd" vs its rendered
# "Lab 06.pdf"): rendered output lowers the overlap, so a lower bar applies.
SAME_NAME_JACCARD = 0.3

# Chunking (passages for retrieval)
CHUNK_WORDS = 300
CHUNK_OVERLAP = 50
