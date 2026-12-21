# Pagination and Filtering

## Cursor Pagination
List endpoints such as `GET /v1/runs` use opaque cursor pagination instead of numeric offsets. Pass `limit` (default 25, maximum 100) and `cursor` from the previous response's `next_cursor` field.

## Sorting and Filters
Runs can be filtered by `dataset`, `git_sha`, and `status` (`passed` or `failed`). Ordering defaults to newest-first using the `created_at` UTC timestamp.

## Consistency Guarantee
Cursor snapshots prevent duplicate or skipped records while new evaluation runs are inserted concurrently during active pagination.
