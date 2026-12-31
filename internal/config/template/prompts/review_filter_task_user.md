### Review Candidates ({{header}})

### Diffs of Commented Files
{{diff}}

### Candidate Review Comments
```json
{{comments}}
```

### Strict Rules
- For each unchanged candidate, emit only `{"source_ids": ["c-N"]}`. Its fields are preserved verbatim.
- Include `path`, `start_line`, `end_line`, `category`, `severity`, and `content` only for same-file merges of 2+ candidates or concrete edits to one finding.
- Call `submit_final_comments` once with the curated final review.
