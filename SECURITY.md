# Security policy

Report suspected vulnerabilities privately through [GitHub Security Advisories](https://github.com/arastuthakur/dibidb/security/advisories/new). Include the affected version and enough context to triage the issue. Keep credentials and personal data out of the report.

Run DiBiDB with a dedicated service account, a private data directory, and one server process per data directory. Use a strong `DIBIDB_API_KEY` with any proxy or remote access and terminate traffic over HTTPS. Restrict inbound traffic and configure rate limits at the proxy. Treat a token as a server-wide credential and rotate it if exposed. Back up the data directory and test restores.

The library is an in-memory vector store with local snapshots. The REST server serializes collection operations in one process. Plan capacity for vectors and index training in memory and use a separate instance per trust boundary. Keep local snapshots and backups under operator control.
