# B3 — Investigate Empty Admin Activity History

## 1. Problem

The Admin Activity History endpoint reads activity records from the MongoDB
`Log` collection, filtering for:

- `source: "middleware"`
- a non-null `user_id`
- write methods (`POST`, `PUT`, `PATCH`, `DELETE`) by default

However, the middleware originally emitted request information using
`console.info()` only. Console output does not create MongoDB `Log` documents.

## 2. Root cause

The application already has a Winston logger and a MongoDB database transport.

The logger in `src/utils/logger.ts` conditionally enables the database transport
when `process.env.NEXT_RUNTIME !== 'edge'`. Its comments explicitly state that
Edge middleware keeps console logging only.

The middleware was using the default Edge runtime. As a result, its console
messages were not reaching the MongoDB transport, while the Activity History
endpoint was querying MongoDB for records with `source: "middleware"`.

This explains the mismatch between visible middleware console messages and
an empty Activity History result.

## 3. Smallest safe repair implemented

File changed: `next_webapp/src/middleware.ts`

1. Set the middleware runtime to `nodejs` in the exported configuration.
2. Import the existing Winston logger.
3. Keep the early console request log, but remove unverified user identity
   headers from it.
4. After JWT verification succeeds, log authenticated write requests through
   Winston with:
   - `source: "middleware"`
   - the HTTP method
   - the pathname (without query parameters)
   - IP address and user agent
   - the verified JWT `userId`
   - the verified JWT role name
5. Do not persist unauthenticated requests or GET requests as activity records.

The login implementation sets the JWT `userId` to `String(userData._id)`.
This is compatible with the MongoDB ObjectId handling in the existing database
transport.

No changes were made to the Activity History API or the database transport.

## 4. Security and privacy considerations

Incoming `x-user-id` and `x-user-role` headers are not trusted before token
verification. The persisted identity now comes from the verified JWT payload.

Query parameters are not stored in the activity URL. This avoids retaining
potentially sensitive values in query strings when the Activity History
interface only needs the pathname to format the action.

The middleware records authenticated write requests, not confirmed successful
business operations. It runs before the downstream API handler completes, so
the activity record represents an authenticated write request rather than
proof that the operation succeeded.

## 5. Existing persistence behaviour and limitations

The existing `DatabaseTransport` buffers log entries and flushes when either
20 entries have accumulated or its 10-second interval runs.

It calls `dbConnect()` and persists batches using `Log.insertMany()`.

The transport catches flush errors and writes them to the console. It does not
currently retry a failed batch. These are existing transport behaviours and
were not changed as part of B3.

Because persistence is buffered, records may not appear immediately in
Activity History.

## 6. Tests and verification

### Focused regression tests

New file: `next_webapp/src/__tests__/middleware.test.ts`

The five tests verify:

- A valid JWT causes an activity log call using the verified user ID.
- GET requests are not persisted as activity records.
- An invalid JWT signature does not create an activity log.
- A request without a JWT does not create an activity log.
- Middleware configuration selects the Node.js runtime.

Result: **5 tests passed**.

### Related existing tests

Ran the middleware regression tests, database transport tests, and Admin Logs
API tests together.

Result: **3 test suites passed; 24 tests passed**.

### Full Jest suite

The full test run reported:

- 25 test suites passed.
- 5 test suites failed.
- 286 individual tests passed.
- 4 individual tests failed.

The failures were outside the B3 middleware change:

- Three suites could not resolve the existing `@/library/supabaseClient` module.
- One Admin category CRUD test found duplicate `Transport` text in the mobile
  and desktop layouts.
- Three login API tests returned HTTP 500 instead of their expected responses.

The full suite therefore remains non-green. These unrelated failures were not
modified as part of B3.

### TypeScript check

`npx tsc --noEmit` could not run because the installed TypeScript compiler is
5.8.3 while `tsconfig.json` specifies `ignoreDeprecations: "6.0"`.

This is a pre-existing project configuration/toolchain mismatch and was not
changed as part of B3.

## 7. Development database verification still required

The repository contains `next_webapp/.env.example`, which declares
`MONGODB_URI`, but no active `.env` file was present in the checked locations.

The `next_webapp/docker-compose.yml` file defines only the web service; it does
not start a MongoDB service.

The README instructs developers to obtain the required environment values from
a team lead or mentor.

Therefore, a live development-database reproduction and persistence check
could not be completed during this investigation. It must be verified using an
approved development MongoDB connection, not a production database.

Suggested verification once development credentials are provided:

1. Start the application with the approved development environment.
2. Sign in using a development account.
3. Perform one authenticated write action through a protected API route.
4. Allow the database transport's batch flush interval to complete.
5. Check the development `logs` collection for a record with
   `source: "middleware"`, the expected method and pathname, and the
   authenticated user's ObjectId.
6. Open Admin Activity History and confirm that the action is displayed.

## 8. Scope

This repair reuses the existing logger and persistence transport. It does not
redesign the application-wide logging pipeline, add a new database transport,
change activity-history query behaviour, or address unrelated test failures.
