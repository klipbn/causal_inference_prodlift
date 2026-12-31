# Security

Report suspected vulnerabilities privately to the maintainer through GitHub
private vulnerability reporting when available. Include the affected version,
operating system and a minimal example with generated data. Keep sensitive
reports, logs, credentials and local paths out of public issues.

## Running locally

* Give the stdio MCP server one trusted client and dedicated local directories.
  It can read every CSV and Parquet file under the data root and create Markdown
  and HTML files under the report root. Keep both trees under operator control.
  Do not allow other users to move or modify directories during a session.
  Restart after changing roots. Limit input size and process resources separately.
* Share reports and journals deliberately. They may contain questions, group
  names, estimates, settings and fingerprints. Treat SDK logs as sensitive.
  Avoid debug logging on real data.
* SQL identifiers are restricted. The optional `where` expression is raw SQL.
  Only supply reviewed application code there. Bind user values in the database
  client and use a read-only connection.
* Use trusted estimators and local data. Do not deserialize models from others
  or load untrusted image files in the analysis process.

See the [security review](docs/evidence/security.md) for tested versions,
dependency advisories and source provenance.
