# chronokv-server playground design

Reading this as: a developer console for engineers evaluating a self-hosted KV-native RAG server, in a dark, plain, instrument-panel style, dial ENERGY 1 / RHYTHM 1 / MOTION 1.

Direction source: the brief, SPEC.md section 2.5 and PLAN.md section 9 (dark mode, vanilla HTML/CSS/JS, no build step). No DESIGN.md existed before this one and the owner could not be asked, so these are the dials R-37 allows. Delivered file: `web/index.html`, served at `/` by `src/chronokv_server/api/web.py`.

## Job of the screen

The evaluator's loop is: ingest a document, query it, edit a paragraph, patch it, query again. The one decision the screen supports is "did the patch re-encode only what changed, and did the query take the path I expected". The answer plus its telemetry is therefore the focal point; collections, documents and the patch editor are tools around it.

## What is shown and where it comes from

Every number on the page is a field of an API response or text the user typed. Telemetry values are printed as returned (for example `864.2098749987781 ms`, `452384 B`). The only derived text is a MiB tooltip on byte counts, the locale date for `updated_at`, and `score` shown to 4 decimals with the raw value in its tooltip.

| UI element | Source |
| --- | --- |
| Header row | `GET /v1/health`: status, model_id, device, collections_count, pages_count, ram_cache_bytes, mock_mode |
| Collection rows | `GET /v1/collections`: name or collection_id, doc_count, page_count |
| Document rows | `GET /v1/collections/{col}/documents`: title, doc_id, page_count, kv_bytes, updated_at |
| Page strip | one cell per page, `page_count` cells; a cell is filled when `chronokv_citations` has that `doc_id` and `page_idx` |
| Patch readout | `PUT` result: pages_total, pages_encoded, pages_updated, pages_reused, pages_deleted, elapsed_ms |
| Telemetry | `chronokv_telemetry`: execution_path, mode, bridge_ratio, pages_selected, pages_available, ttft_ms, decode_ms, total_ms, tokens_generated, kv_bytes_loaded; plus `finish_reason` from the choice |
| Citations | `chronokv_citations`: title, page_idx, score, text_preview |

Fields the brief names that the API does not have:
- `update_ms`: the API returns `elapsed_ms` on the patch result, so the UI shows `elapsed_ms`.
- `pages_reused` on a query: it exists only on ingest and patch results. Query telemetry has `kv_bytes_loaded` instead.
- Document text: no endpoint returns it. The editor is filled only from text this page ingested or patched (`.txt`, `.md`, pasted). For PDFs and documents from earlier sessions the editor is empty and says why.
- Which pages changed in a patch: the result carries counts only, so the readout draws a reused/encoded proportion bar and never marks page positions.
- Deleting a collection: no route, so no control.

## Tokens

All colors are CSS variables in `:root`. Contrast was computed with `.claude/skills/antislop-human/contrast-check.py`.

| Token | Value | Use | Reason |
| --- | --- | --- | --- |
| --bg | #121417 | page, inputs, answer well | near-black with a slight cool cast; inputs sit darker than panels so they read as wells |
| --surface | #1a1d21 | query panel, document cards | the query panel is the only large raised surface, which makes it the focal block |
| --raised | #252a30 | buttons, selected collection | one step above surface |
| --line | #333a42 | hairlines between sections | separators only, never the sole boundary of a control |
| --line-strong | #78818c | control borders | 4.67:1 on bg, 4.28:1 on surface (needs 3:1) |
| --text | #e8eaed | body | 15.31:1 on bg |
| --muted | #a3abb5 | labels, field names | 7.29:1 on surface, 5.02:1 on the hover fill |
| --accent | #e8a93c | Run query, execution_path value, cited cells, encoded share of the patch bar, focus ring, mock_mode chip | amber is unrelated to the blue-purple default, and it is used only where the eye should land |
| --danger | #ff9f97 on #2a1918 | error boxes, Delete | 8.52:1 |

Palette count: neutrals, one accent, one error color. Dark only, no toggle (R-21): the audience reads token streams and server telemetry next to terminals, and PLAN section 9 specifies dark. A toggle would have to be verified in two themes for no user need.

Type: `system-ui` for prose, `ui-monospace` for every value that is data (telemetry, ids, counts, the wordmark). Reason: the page is a self-hosted console that must work with no network, so it ships no font files; monospace on data keeps digits aligned across rows. No large monospace headings (the wordmark is 17px).

Shape: radius 2px (page cells, bars), 4px (controls), 6px (panels, dialog). No pills. Shadows: none; elevation is a surface step. No gradients, glass, glow, grid or illustration.

Identity motif: the page strip. One small rectangle per 256-token page, hollow by default, filled amber when a query cited it. It appears under every document and is the same unit the telemetry counts in.

## Layout

Design Read dials: ENERGY 1 (plain console), RHYTHM 1 (one grid, uniform panels, deliberate for a tool), MOTION 1 (hover color change only, 120ms, disabled under `prefers-reduced-motion`).

Desktop (at least 1100px): three columns, 296px / flexible / 392px.
- Left: Collections (list, collapsible Create form), then Documents (cards, collapsible Add a document).
- Center: Query panel on the raised surface. Order inside: form, mock-mode notice, Answer, Telemetry, Citations.
- Right: Live patch, separated by a hairline.

DOM order equals visual order on both breakpoints (collections, documents, query, patch), so Tab follows what the eye sees.

Mobile (390px): one column in the same order. Collapsible Create and Add sections keep Documents short so the Query panel starts after about one screen. Tap targets are 44px or more (measured, see Gate), segmented mode control fills the width, parameters are a 2x2 grid.

Headings: one `h1` (the wordmark, health values sit to its right as a meta row), `h2` per panel, `h3` inside the query panel. Counts are inside the heading text ("Documents in spec (3)"). No subtitle, eyebrow or kicker anywhere.

## Components and states

Health (header)
- loading: "Checking /v1/health"
- ok: key/value row, Refresh button; `mock_mode true` is outlined in accent
- error: message plus Retry; Run query disables with the reason beside it

Collection list
- loading, empty ("No collections yet. Create one below, then add a document to it."), error with Retry, populated
- selected: accent border, raised fill, bold, `aria-pressed="true"` (not color alone)
- create: client check for empty id or `/`; server 409 gets its own next step

Document card
- title, Edit, Delete; meta row (doc_id when it differs from title, page count, kv_bytes, updated_at); page strip with an `aria-label` listing cited pages
- empty ("No documents here yet. Upload a file or paste text below. A query against an empty collection still runs and reports pages_available 0."), loading, error with Retry
- Delete opens a `dialog` naming the document and the three stores it is removed from; Escape and Cancel close it

Add a document: segmented Upload file / Paste text. Upload accepts `.txt,.md,.pdf`. Busy state changes the button label and disables it. Errors keep the server text and add a next action by status (409 delete first or change doc_id, 415 file types, 422, 404, 500, network).

Query
- Disabled Run query shows the reason next to it (no collection, server unreachable).
- Client validation mirrors the server: temperature at least 0, top_p above 0 and at most 1, max_tokens and top_k whole numbers at least 1, non-empty question.
- idle: placeholder text in the answer well
- loading: status "Waiting for the first token" (stream) or "Waiting for the full response"; Stop enabled, Run disabled
- streaming: `fetch` plus a stream reader, buffered across chunk boundaries; text appended as it arrives; status "Streaming"
- done: status "Done", telemetry grid, citations list
- stopped: "Stopped. Telemetry is sent only with the final chunk, so none is shown for this run." Telemetry and citations show why they are empty.
- error: status "Failed" plus the error box; a stream that ends without the final telemetry chunk is an error, and the partial answer stays visible
- `pages_available` 0: a note under the telemetry says the model ran with no retrieved context
- `include_citations` off: the citations area says so
- execution_path is the largest text in the telemetry block with a one-line meaning beside the value, keyed by the three honest values
- Citation rows are buttons: click expands the preview, outlines the cited cell in the document strip and scrolls that document into view

Live patch
- no document: fields and Patch disabled, reason beside the button
- document with known text: editor filled, note says where the text came from
- document without known text (PDF, earlier session): editor empty, note says the API does not return text
- empty content: validation message
- success: sentence "Encoded X of N pages in Y ms. Reused Z pages." from the real fields, a reused/encoded proportion bar (only drawn when reused plus encoded equals total), the six fields with their API names, and a Run the query again button
- error: same error box as everywhere

## Motion

Hover and active color changes only, 120ms, removed under `prefers-reduced-motion: reduce`. Streaming text is content, not animation. No loops, no spinners.

## Decision log (R-31)

- Query panel on a raised surface and amber Run button: it is the one thing the evaluator repeats.
- Amber only on action, result and focus: one accent used at the key moments, not on every button.
- Light-filled selected segment instead of amber: keeps the accent count low and the selection readable without color.
- Monospace for data, system sans for prose: aligned digits, zero font bytes.
- Page strip instead of a chart: the unit is the page, and the cited pages are known exactly; a chart would need a question the API cannot answer.
- Proportion bar for the patch instead of marking pages: the result has counts, not positions.
- Details elements for Create and Add: keep mobile order equal to DOM order without a long form in front of the Query panel.
- No title or icon assets: the product name is set as text (R-23). No icons are used.
- Native `dialog` for delete: Escape and focus handling come from the platform.

## Verification environment

`.venv/bin/chronokv-server serve --model qwen3_8b --data-dir ./data --host 127.0.0.1 --port 8000 --mock`, headless Chrome 158 driven over the DevTools protocol (viewport override 1440x900 and 390x844 mobile) for clicks, console capture and screenshots. One extra shot (`00-cli-1440.png`) was taken with `--screenshot --window-size`. Screenshots are in `design/shots/`.

## Antislop Delivery Gate

Mode: DURING (applied while writing). Evidence is from the run recorded in `docs/notes/LOG.md`.

Block 1, Hard Gate
- R-02 PASS: grepping `web/index.html` and this file for the em dash code point (U+2014) returns 0 in both.
- R-03 PASS: at 390px `scrollWidth` 390 equals `innerWidth` 390 and no element extends past it; zero controls under 44x44 (measured with getBoundingClientRect).
- R-17 PASS: every figure is an API field or user input; the only constants in the page are default form values (0, 1, 128, 8) that match the server defaults in `schemas.py`.
- R-18 PASS: no testimonials, people or avatars.
- R-23 PASS: no logo, avatar or image; the name is text.
- R-24 PASS: no navigation links exist; the only anchors-like controls are buttons with real handlers.
- R-25 PASS: all text pairs run through contrast-check.py, lowest 5.02:1 (muted on hover fill); non-text borders 4.28:1 or better.
- R-26 PASS: click-through below, every control produced its effect.
- R-27 PASS: empty, loading and error states exist for health, collections, documents, query, telemetry, citations and patch (see the state list; shots 01, 02, 03, 05, 08, 11).
- R-28 PASS: no FAQ.
- R-32 PASS: Tab order walked with real key events (28 stops reached in the last run, none with outline-style `none`; radio and checkbox inputs are covered by the same `:focus-visible` rule but were not counted separately); Enter and Space activate buttons natively; Escape closes the delete dialog (verified); Ctrl or Cmd+Enter submits the question (verified).
- R-33 PASS: no patch scripts in the repo; the page is written directly.
- R-34 PASS: one theme shipped, no toggle.
- R-35 PASS with one defect: ran against a live mock server and clicked every control, including temperature 0.8 with top_p 0.9, a system instruction, and the doc_id and title overrides on upload and paste (request body checked: temperature 0.8, top_p 0.9, roles system and user). The Stop control works as a client abort but wedges the server, see the open issue below; console had no exceptions, only the browser's own network log lines for the deliberate 409, 415 and offline requests.
- R-36 PASS: no performance, security or compliance claims; the mock_mode notice states a fact from the health response.
- R-37 PASS: direction is this file plus the brief; dials declared.
- R-38 PASS: no fabricated content; placeholders are labelled by what goes there (for example "e.g. handbook" for collection_id).
- R-39 PASS: pointer and not-allowed cursors verified by computed style; native buttons, selects, summary and dialog; every field has a visible label (the system instruction textarea has a screen-reader label inside a visible summary); icon-only controls do not exist; hover, active and disabled states differ in more than color (disabled is dashed and transparent); `lang`, `title`, `main`, `header`, one `h1`, no zoom blocking.
- R-40 PASS: no images, no third-party scripts; no performance figure reported (not measured).

Block 2, Purpose-Gate
- R-01 PASS: no gradients or glows; amber is a flat accent with a stated purpose.
- R-04 PASS: no icons.
- R-06 PASS: reasons written under Tokens; no uppercase tracked labels.
- R-07 PASS: no background pattern.
- R-08 PASS: no arrows.
- R-09 PASS: the only badge-like element is the `mock_mode true` outline, a real health value.
- R-10 PASS: no blur.
- R-12 PASS: no shadows.
- R-13 PASS: no glow; the focus ring is the only outline accent.
- R-14 PASS: no feature cards; document cards hold real rows.
- R-19 PASS: MOTION 1, hover only.
- R-22 PASS: no illustrations.

Block 3, Liveliness
- Dials set: yes (ENERGY 1 / RHYTHM 1 / MOTION 1).
- Consistent with dials: yes, one grid and uniform panels, hover-only motion.
- One focal point per screen: yes, the raised Query panel with amber Run query and the execution_path value.
- Structural whitespace: yes, 28 to 36px gaps between columns and panels, hairlines between answer, telemetry and citations.
- One deliberate accent: yes, amber.
- Identity motif: yes, the page strip.
- Design Read declared: yes, top of this file.

Block 4, Craftsmanship
- C-1 PASS: decision log above.
- C-2 PASS: no dead controls.
- C-3 PASS: only sections the API content needs.
- C-4 PASS with one defect: states, mobile and keyboard checked. Stop aborts the fetch and, because of a server-side lock leak (open issue below), every later query hangs until the server restarts.
- C-5 PASS: no unsupported claims.
- R-05 PASS: tool layout built around the ingest, query, patch loop; no landing template.
- R-11 PASS: radii 2/4/6, no pills.
- R-15 PASS: buttons say the action: Run query, Live Patch, Upload to collection, Ingest text, Create collection.
- R-16 PASS: no buzzwords.
- R-20 PASS: amber plus page strip plus monospace data; it would not pass for another product.
- R-21 PASS: dark with a stated reason.
- R-29 PASS: neutrals, one accent, one error color.
- R-30 PASS: not a copy of a named product.
- R-31 PASS: decision log.
- web-heading-rules self-check PASS: no `.sub`, `.subtitle`, `.lede`, `.lead`, `.tagline`, `.eyebrow` or `.kicker` classes; no heading with a smaller line attached; counts live inside heading text.
- antislop-code PASS: two comments in the script, each states a constraint (why editor text is local, why fields are not reloaded); no banners, narration or emoji.

Open issue found during the click-through, outside this design's scope: aborting a streaming `POST /v1/chat/completions` leaves `LiveRAGEngine._lock` held, so the next query hangs until the server restarts. The Stop button and a tab close both trigger it. Repro and numbers are in `docs/notes/LOG.md`.
