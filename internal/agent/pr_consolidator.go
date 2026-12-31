// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/alibaba/open-code-review/internal/llm"
	"github.com/alibaba/open-code-review/internal/llmloop"
	"github.com/alibaba/open-code-review/internal/model"
	"github.com/alibaba/open-code-review/internal/session"
	"github.com/alibaba/open-code-review/internal/stdout"
	"github.com/alibaba/open-code-review/internal/telemetry"
	"github.com/alibaba/open-code-review/internal/tool"
	"go.opentelemetry.io/otel/attribute"
)

const prConsolidatorToolName = "submit_final_comments"

const prConsolidatorTripleStrictSystemPrompt = `You are a senior staff engineer synthesizing candidate review comments from THREE independent code reviewers (Reviewer_A, Reviewer_B, Reviewer_C) who reviewed the same pull request separately.

Your job is to produce a high-precision, zero-noise final pull-request review using 3-reviewer majority consensus.

### How to Use 3-Reviewer Majority-Vote Consensus
1. **Majority Consensus (independently flagged by 2 or 3 reviewers: 2/3 or 3/3)**:
   - High-confidence finding. Merge the agreeing versions into ONE crisp, accurate comment preserving all concrete technical details.
   - Drop a 2/3 or 3/3 finding ONLY if it is pure formatting/style/naming/typo noise, a generic "add unit tests" ask, or clearly refuted by the diff.
2. **Minority Findings (flagged by ONLY 1 of 3 reviewers: 1/3)**:
   - Default is **DROP**.
   - **KEEP** a 1/3 finding ONLY if it is an **unambiguous, high-impact bug** proven directly by the diff: a definite crash/null-deref/OOB/panic, definite logic bug/inverted condition/wrong unit, definite resource/memory leak, concurrency race/deadlock, security vulnerability, or clearly broken API/schema/linkage contract.
   - **DROP** ALL 1/3 maintainability suggestions, minor edge-case/defensive "what-if" comments, refactoring/cleanliness suggestions, performance micro-nits, style/doc/naming comments, test-coverage requests, and secondary cross-file repeats.

### Same-File Consolidation
- Merge overlapping or tightly related kept findings on the **SAME file** (same function/struct/block) into ONE clear, well-structured comment preserving every distinct technical point.
- Eliminate cross-file redundant repeats of the exact same root cause (keep once at the primary site).

### Strict Rules
- Never invent brand-new issues not present in the candidates.
- Preserve exact repository-relative path and accurate start_line/end_line.
- Call submit_final_comments exactly once using the exact parameter names dropped_summary and final_comments (both JSON arrays).`

const prConsolidatorDualSystemPrompt = `You are a senior staff engineer synthesizing candidate review comments from TWO independent code reviewers (Reviewer_A and Reviewer_B) who reviewed the same pull request separately.

Your job is to produce ONE crisp, deduplicated, high-signal final pull-request review with high precision AND strong recall.

### How to Use Dual-Reviewer Signal
1. **Consensus findings (independently flagged by BOTH Reviewer_A and Reviewer_B)**:
   - Strong signal of a real, high-salience issue. Merge the two versions into ONE clear, accurate comment combining the best technical details from both.
   - Still drop a consensus comment ONLY if both reviewers flagged pure formatting/style/naming/doc-typo noise, generic "add unit tests" asks, or a claim clearly refuted by the diff.
2. **Single-reviewer findings (flagged by ONLY Reviewer_A or ONLY Reviewer_B)**:
   - Apply a **stricter quality bar**.
   - **KEEP** if it exposes a concrete, genuine defect: a real logic/correctness bug, missing guard/assertion on a reachable path, unchecked overflow/unit mismatch, error-path resource/memory leak, swallowed error, concurrency race, security flaw, concrete performance bug, or broken API/schema/cross-file contract.
   - **DROP** if it is weak, speculative, minor style/naming/readability preference, formatting/typo, generic "add tests" ask, trivial test-file nit, or a redundant secondary repeat of a root cause already reported on another file.

### Same-File Consolidation
- If two or more valid comments on the **SAME file** target the same function, struct, code block, or closely related aspects of the same change, **MERGE them into ONE well-structured comment** preserving every distinct technical point concisely.
- Do NOT merge completely unrelated bugs in far-apart parts of a large file.
- Eliminate cross-file redundant repeats of the exact same root cause (keep once at the primary site).

### Strict Rules
- Never invent brand-new issues not present in the candidates.
- Preserve exact repository-relative path and accurate start_line/end_line.
- Call submit_final_comments exactly once using the exact parameter names dropped_summary and final_comments (both JSON arrays).`

const prConsolidatorSingleSystemPrompt = `You are a senior staff engineer performing the final editorial pass on automated pull-request review comments before publishing them.

Candidates come from one reviewer. Judge round2_new_file and sweep_new_file by the same balanced criteria as round1 and primary. These files had no initial comments.

### Findings on an already-commented file (takes precedence over the general KEEP rules)
- DEFAULT DROP any standalone round2_same_file or sweep_same_file finding. Keep it separately ONLY for an unambiguous, definite, high-impact defect directly proven by the diff: a crash, null dereference, out-of-bounds access, panic, inverted logic, wrong unit, broken schema or API contract, resource or memory leak, race, deadlock, or security flaw.
- A concrete additional technical point about the same function or block may be merged into an already-kept round1 or primary finding when it adds genuine value. Omit restatements and speculative defenses.

### What to DROP
1. Formatting, indentation/alignment, whitespace, comment/docstring wording or typos, subjective naming preferences and purely stylistic refactors.
2. Generic "add unit tests / increase test coverage" requests and minor test-file style or cleanup nits. KEEP genuine test logic bugs, missing or ineffective assertions, flakiness, skipped or dead tests, and significant copy-paste setup duplication.
3. Factually wrong or out-of-scope claims contradicted by the diff or targeting untouched pre-existing code.

### Cross-file rule (CRITICAL)
- If changed lines in File A and File B EACH contain a genuine defect requiring edits in BOTH files, KEEP BOTH comments even if the mistakes are similar (wrong field mapping, missing feature flag, wrong unit or broken contract).
- Drop a cross-file repeat ONLY if File B's comment describes a defect solely in File A and File B itself contains no such defect.

### Same-file consolidation (HIGH PRIORITY)
- MERGE valid comments on the SAME file targeting the same function, struct, code block or closely related aspects of a change into ONE concise, well-structured comment. Preserve every distinct technical point clearly, using numbered points when useful.
- Do NOT artificially combine unrelated bugs in far-apart functions of a large file.

### What to KEEP
- All genuine correctness and logic bugs, edge cases (null, empty, off-by-one, overflow, unit mismatch), missing guards, assertions or feature flags, error-path resource or memory leaks, and swallowed errors.
- Races, deadlocks, lifetime, ownership or security issues, concrete performance regressions and broken API, schema or cross-file contracts.
- Dead or unreachable code and unused imports introduced by the diff, significant code duplication and test flakiness.
- Do NOT discard a concrete defect merely because its original severity is low.

### Strict Rules
- Never invent new issues. Preserve exact path and accurate start_line/end_line.
- Call submit_final_comments exactly once using the exact parameter names dropped_summary and final_comments (both JSON arrays).`

var prConsolidatorTools = []llm.ToolDef{
	{
		Type: "function",
		Function: llm.FunctionDef{
			Name:        prConsolidatorToolName,
			Description: "Submit the final curated, deduplicated, consolidated set of high-value PR review comments.",
			// Go serializes map keys alphabetically so "dropped_summary" appears
			// before "final_comments", encouraging the model to identify noise and
			// duplicates before emitting the curated output.
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"dropped_summary": map[string]any{
						"type":        "array",
						"description": "Brief <=6-word reason per dropped ID, e.g. 'c-3: dup' or 'c-5: minor nit'.",
						"items":       map[string]any{"type": "string"},
					},
					"final_comments": map[string]any{
						"type":        "array",
						"description": "The final curated review comments to publish on this PR.",
						"items": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"source_ids": map[string]any{
									"type":        "array",
									"description": "Original candidate IDs (e.g. ['c-0'] or ['c-1', 'c-4'] if merged) that formed this final comment.",
									"items":       map[string]any{"type": "string"},
								},
								"path": map[string]any{
									"type":        "string",
									"description": "Exact repository-relative file path from the source candidate(s).",
								},
								"start_line": map[string]any{"type": "integer"},
								"end_line":   map[string]any{"type": "integer"},
								"category": map[string]any{
									"type": "string",
									"enum": []any{"bug", "security", "performance", "maintainability", "other"},
								},
								"severity": map[string]any{
									"type": "string",
									"enum": []any{"critical", "high", "medium", "low"},
								},
								"content": map[string]any{
									"type":        "string",
									"description": "Clear, concise, self-contained technical review comment. When merging overlapping/related comments on the same file, preserve every distinct technical point clearly.",
								},
							},
							"required": []any{"source_ids", "path", "content", "category", "severity"},
						},
					},
				},
				"required": []any{"dropped_summary", "final_comments"},
			},
		},
	},
}

type consolidatorFinalComment struct {
	SourceIDs []string `json:"source_ids"`
	Path      string   `json:"path"`
	StartLine int      `json:"start_line"`
	EndLine   int      `json:"end_line"`
	Category  string   `json:"category"`
	Severity  string   `json:"severity"`
	Content   string   `json:"content"`
}

type consolidatorPayload struct {
	DroppedSummary []string
	FinalComments  []consolidatorFinalComment
	HasFinalKey    bool
}

// Keep a large single file intact until an actual failure warrants splitting it.
const maxConsolidatorCandidatesPerCall = 12
const targetConsolidatorChunkSize = 10
const minConsolidatorSplitSize = 7

// executePRConsolidator runs a PR-wide deduplication, consensus synthesis, and
// noise-filtering pass over all collected review comments after group subtasks finish.
// For large PRs (> maxConsolidatorCandidatesPerCall candidates), it partitions
// by file so all comments on any given file (across all reviewers) stay in the same
// initial chunk, reducing output truncation without double-filtering.
// Only a failed chunk or retry half falls back to its original comments.
func (a *Agent) executePRConsolidator(ctx context.Context) {
	if a.args.SkipFilter || a.args.LLMClient == nil {
		return
	}
	candidates := a.args.CommentCollector.Since(a.reusedCommentCount)
	if len(candidates) == 0 {
		return
	}

	ctx, span := telemetry.StartSpan(ctx, "pr_consolidator.execute")
	defer span.End()
	telemetry.SetAttr(span, "comments.before", len(candidates))

	distinctReviewers := countDistinctReviewers(candidates)
	primaryPaths := primaryCommentPaths(candidates)
	chunks := [][]model.LlmComment{candidates}
	if len(candidates) > maxConsolidatorCandidatesPerCall {
		chunks = partitionCandidatesByFile(candidates, targetConsolidatorChunkSize)
	}

	var finalComments []model.LlmComment
	var splits, failOpens int
	anySucceeded := false
	attempt := func(chunk []model.LlmComment, key string, allowSplit bool) (needsSplit bool) {
		comments, ok := a.runConsolidatorCall(ctx, chunk, key, distinctReviewers, primaryPaths)
		switch {
		case ok:
			anySucceeded = true
		case allowSplit && len(chunk) >= minConsolidatorSplitSize && ctx.Err() == nil:
			return true
		default:
			failOpens++
			fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator keeping %d original comments (%s)\n", len(chunk), key)
			comments = chunk
		}
		finalComments = append(finalComments, comments...)
		return false
	}
	for i, chunk := range chunks {
		key := "__pr_consolidator__"
		if len(chunks) > 1 {
			key = fmt.Sprintf("__pr_consolidator_chunk_%d__", i)
		}
		if attempt(chunk, key, true) {
			splits++
			for j, half := range splitConsolidatorCandidates(chunk) {
				attempt(half, fmt.Sprintf("%s_retry_%d", key, j), false)
			}
		}
	}
	if anySucceeded {
		a.args.CommentCollector.ReplaceSince(a.reusedCommentCount, finalComments)
	}
	telemetry.SetAttr(span, "comments.after", len(finalComments))
	telemetry.Event(ctx, "pr_consolidator.completed",
		attribute.Int("before", len(candidates)),
		attribute.Int("after", len(finalComments)),
		attribute.Int("chunks", len(chunks)),
		attribute.Int("splits", splits),
		attribute.Int("fail_opens", failOpens),
		attribute.Int("reviewers", distinctReviewers))
	fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator (reviewers=%d, chunks=%d, splits=%d, fail-opens=%d): %d -> %d comment(s)\n",
		distinctReviewers, len(chunks), splits, failOpens, len(candidates), len(finalComments))
}

func countDistinctReviewers(candidates []model.LlmComment) int {
	seen := make(map[string]struct{}, 3)
	for _, c := range candidates {
		if c.Reviewer != "" {
			seen[c.Reviewer] = struct{}{}
		}
	}
	return len(seen)
}

// partitionCandidatesByFile groups comments by normalized path so all comments on
// the same file stay in the same chunk (enabling full same-file merging and
// multi-pass consensus matching), while keeping each chunk near maxPerChunk.
func partitionCandidatesByFile(candidates []model.LlmComment, maxPerChunk int) [][]model.LlmComment {
	byPath := make(map[string][]model.LlmComment)
	var paths []string
	for _, c := range candidates {
		p := tool.NormalizeCommentPath(c.Path)
		if _, seen := byPath[p]; !seen {
			paths = append(paths, p)
		}
		byPath[p] = append(byPath[p], c)
	}
	sort.Strings(paths)

	var chunks [][]model.LlmComment
	var cur []model.LlmComment
	for _, p := range paths {
		grp := byPath[p]
		if len(cur) > 0 && len(cur)+len(grp) > maxPerChunk {
			chunks = append(chunks, cur)
			cur = nil
		}
		cur = append(cur, grp...)
	}
	if len(cur) > 0 {
		chunks = append(chunks, cur)
	}
	return chunks
}

func splitConsolidatorCandidates(candidates []model.LlmComment) [2][]model.LlmComment {
	mid := (len(candidates) + 1) / 2
	parts := partitionCandidatesByFile(candidates, mid)
	if len(parts) == 1 {
		return [2][]model.LlmComment{candidates[:mid], candidates[mid:]}
	}
	// The greedy partition can yield more than two chunks. Balance whole
	// chunks across exactly two retries without separating a file's findings.
	var halves [2][]model.LlmComment
	for _, part := range parts {
		i := 0
		if len(halves[0]) > len(halves[1]) {
			i = 1
		}
		halves[i] = append(halves[i], part...)
	}
	return halves
}

func primaryCommentPaths(candidates []model.LlmComment) map[string]bool {
	// Async resolution can reorder findings, and a retry can separate the
	// primary and secondary findings for the same file.
	primary := make(map[string]bool)
	for _, c := range candidates {
		switch c.Stage {
		case "", "primary", "round1":
			primary[tool.NormalizeCommentPath(c.Path)] = true
		}
	}
	return primary
}

func candidateStage(stage string, hasPrimary bool) string {
	switch stage {
	case "", "primary":
		return "primary"
	case "round1":
		return "round1"
	}
	if hasPrimary {
		return stage + "_same_file"
	}
	return stage + "_new_file"
}

func (a *Agent) runConsolidatorCall(ctx context.Context, candidates []model.LlmComment, consolidatorKey string, prDistinctReviewers int, primaryPaths map[string]bool) ([]model.LlmComment, bool) {
	// Use PR-level reviewer count when multiple passes ran so even a chunk where
	// only 1 of 3 reviewers commented still gets evaluated under the 3-reviewer
	// majority-vote bar (treating those findings as 1/3 minority findings!).
	effectiveReviewers := prDistinctReviewers
	if a.args.Template.ParallelReviewPasses >= 3 && effectiveReviewers > 0 {
		effectiveReviewers = 3
	}

	diffByPath := make(map[string]string, len(a.diffs))
	for _, d := range a.diffs {
		p := tool.NormalizeCommentPath(d.NewPath)
		if p != "" {
			diffByPath[p] = d.Diff
		}
	}

	pathSet := make(map[string]struct{}, len(candidates))
	for _, c := range candidates {
		p := tool.NormalizeCommentPath(c.Path)
		if p != "" {
			pathSet[p] = struct{}{}
		}
	}
	paths := make([]string, 0, len(pathSet))
	for p := range pathSet {
		paths = append(paths, p)
	}
	sort.Strings(paths)

	systemPrompt := prConsolidatorSingleSystemPrompt
	headerNote := "Review Candidates"
	switch {
	case effectiveReviewers >= 3:
		systemPrompt = prConsolidatorTripleStrictSystemPrompt
		headerNote = "Three Independent Reviewers (Reviewer_A + Reviewer_B + Reviewer_C)"
	case effectiveReviewers == 2:
		systemPrompt = prConsolidatorDualSystemPrompt
		headerNote = "Dual Independent Reviewers (Reviewer_A + Reviewer_B)"
	}

	totalDiffBudget := 36000
	buildMessages := func(diffBudget int) []llm.Message {
		perFileBudget := diffBudget / max(1, len(paths))
		if perFileBudget > 6500 {
			perFileBudget = 6500
		}
		if perFileBudget < 1500 && diffBudget >= 1500 {
			perFileBudget = 1500
		}

		var diffSB strings.Builder
		for i, p := range paths {
			d := diffByPath[p]
			if len(d) > perFileBudget {
				d = d[:perFileBudget] + fmt.Sprintf("\n... [truncated at %d chars]", perFileBudget)
			}
			if i > 0 {
				diffSB.WriteString("\n\n")
			}
			diffSB.WriteString(`<file path="`)
			diffSB.WriteString(p)
			diffSB.WriteString("\">\n")
			diffSB.WriteString(d)
			diffSB.WriteString("\n</file>")
		}

		type candItem struct {
			ID           string `json:"id"`
			Reviewer     string `json:"reviewer,omitempty"`
			Stage        string `json:"stage,omitempty"`
			Path         string `json:"path"`
			StartLine    int    `json:"start_line,omitempty"`
			EndLine      int    `json:"end_line,omitempty"`
			Category     string `json:"category,omitempty"`
			Severity     string `json:"severity,omitempty"`
			ExistingCode string `json:"existing_code,omitempty"`
			Content      string `json:"content"`
		}
		items := make([]candItem, len(candidates))
		for i, c := range candidates {
			ex := c.ExistingCode
			if len(ex) > 200 {
				ex = ex[:200]
			}
			items[i] = candItem{
				ID:           fmt.Sprintf("c-%d", i),
				Path:         tool.NormalizeCommentPath(c.Path),
				StartLine:    c.StartLine,
				EndLine:      c.EndLine,
				Category:     c.Category,
				Severity:     c.Severity,
				ExistingCode: ex,
				Content:      c.Content,
			}
			if effectiveReviewers <= 1 {
				items[i].Stage = candidateStage(c.Stage, primaryPaths[items[i].Path])
			} else {
				items[i].Reviewer = c.Reviewer
			}
		}
		candJSON, _ := json.MarshalIndent(items, "", "  ")

		userContent := fmt.Sprintf(
			"### %s (%d candidates across %d file(s))\n\n### Diffs of Commented Files\n%s\n\n### Candidate Review Comments\n```json\n%s\n```\n\nCall `%s` once with the curated final review.",
			headerNote, len(candidates), len(paths), diffSB.String(), string(candJSON), prConsolidatorToolName,
		)
		return []llm.Message{
			llm.NewTextMessage("system", systemPrompt),
			llm.NewTextMessage("user", userContent),
		}
	}

	messages := buildMessages(totalDiffBudget)
	if limit := llmloop.PromptTokenLimit(a.args.Template.MaxTokens); limit > 0 {
		for budget := totalDiffBudget / 2; llmloop.CountMessagesTokens(messages) > limit && budget >= 4000; budget /= 2 {
			messages = buildMessages(budget)
		}
		if llmloop.CountMessagesTokens(messages) > limit {
			fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator skipped: prompt exceeds token limit\n")
			return nil, false
		}
	}

	fs := a.session.GetOrCreateFileSession(consolidatorKey)
	rec := fs.AppendTaskRecord(session.ReviewFilterTask, messages)
	ctx = llm.ContextWithSessionKey(ctx,
		llm.SessionTaskKey(a.session.SessionID, string(session.ReviewFilterTask), consolidatorKey))
	startTime := time.Now()
	reqCtx := llm.WithRequestMeta(ctx, a.newRequestMeta(consolidatorKey, session.ReviewFilterTask, rec.RequestNo))

	_, llmSpan := telemetry.StartLLMSpan(ctx, a.args.Model)
	resp, err := a.args.LLMClient.CompletionsWithCtx(reqCtx, llm.ChatRequest{
		Model:     a.args.Model,
		Messages:  messages,
		Tools:     prConsolidatorTools,
		MaxTokens: a.args.Template.CompletionTokenLimit(),
	})
	duration := time.Since(startTime)
	if err != nil {
		telemetry.RecordLLMResult(llmSpan, duration, 0, err)
		llmSpan.End()
		rec.SetError(err, duration)
		fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator failed (%s): %v\n", consolidatorKey, err)
		return nil, false
	}
	var totalTokens int64
	if resp.Usage != nil {
		totalTokens = resp.Usage.TotalTokens
	}
	telemetry.RecordLLMResult(llmSpan, duration, totalTokens, nil)
	llmSpan.End()
	rec.SetResponse(resp, duration)
	a.runner.RecordUsage(resp.Usage)

	payload, ok := parseConsolidatorResponse(resp)
	if !ok {
		fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator returned invalid or truncated output (%s)\n", consolidatorKey)
		return nil, false
	}

	byID := make(map[string]model.LlmComment, len(candidates))
	for i, c := range candidates {
		byID[fmt.Sprintf("c-%d", i)] = c
	}

	finalComments := make([]model.LlmComment, 0, len(payload.FinalComments))
	for _, fc := range payload.FinalComments {
		content := strings.TrimSpace(fc.Content)
		if content == "" {
			continue
		}
		var src0 *model.LlmComment
		for _, sid := range fc.SourceIDs {
			if c, exists := byID[sid]; exists {
				cCopy := c
				src0 = &cCopy
				break
			}
		}
		path := strings.TrimPrefix(strings.TrimSpace(fc.Path), "/")
		if path == "" && src0 != nil {
			path = strings.TrimPrefix(src0.Path, "/")
		}
		if path == "" {
			continue
		}

		startLine := fc.StartLine
		endLine := fc.EndLine
		existingCode := ""
		suggestionCode := ""
		if src0 != nil {
			if startLine <= 0 {
				startLine = src0.StartLine
			}
			if endLine <= 0 {
				endLine = src0.EndLine
			}
			if len(fc.SourceIDs) <= 1 {
				existingCode = src0.ExistingCode
				suggestionCode = src0.SuggestionCode
			}
		}
		if endLine < startLine {
			endLine = startLine
		}

		cat := normalizeConsolidatorCategory(fc.Category)
		sev := normalizeConsolidatorSeverity(fc.Severity)
		finalComments = append(finalComments, model.LlmComment{
			Path:           path,
			Content:        content,
			SuggestionCode: suggestionCode,
			ExistingCode:   existingCode,
			StartLine:      startLine,
			EndLine:        endLine,
			Category:       cat,
			Severity:       sev,
		})
	}

	if len(finalComments) == 0 && len(payload.FinalComments) > 0 {
		fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator parsed %d unusable entries (%s)\n", len(payload.FinalComments), consolidatorKey)
		return nil, false
	}
	return finalComments, true
}

// parseConsolidatorPayload parses a JSON object from either a tool call or text
// response. It tolerates common schema drift observed from fast models:
//   - up to three "arguments" or "parameters" wrappers, as objects or JSON strings
//   - "comments" used as an alias for "final_comments"
//   - "final_comments" / "comments" serialized as a JSON string instead of an array
//   - "dropped_summary" serialized as a JSON string instead of an array
//
// It rejects objects that contain neither "final_comments" nor "comments" so an
// unexpected payload can never silently wipe all candidates to empty.
func parseConsolidatorPayload(raw string) (consolidatorPayload, bool) {
	return parseConsolidatorObject(raw, 3)
}

func parseConsolidatorObject(raw string, remainingWrappers int) (consolidatorPayload, bool) {
	raw = llmloop.StripMarkdownFences(strings.TrimSpace(raw))
	if raw == "" {
		return consolidatorPayload{}, false
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &obj); err != nil || obj == nil {
		return consolidatorPayload{}, false
	}

	if remainingWrappers > 0 {
		for _, key := range []string{"arguments", "parameters"} {
			value, exists := obj[key]
			if !exists {
				continue
			}
			nested := string(value)
			if value[0] == '"' {
				if err := json.Unmarshal(value, &nested); err != nil {
					continue
				}
			}
			if payload, ok := parseConsolidatorObject(nested, remainingWrappers-1); ok {
				return payload, true
			}
		}
	}

	rawFinal, hasFinal := obj["final_comments"]
	if !hasFinal {
		rawFinal, hasFinal = obj["comments"]
	}
	if !hasFinal {
		return consolidatorPayload{}, false
	}

	fcList, ok := decodeConsolidatorCommentSlice(rawFinal)
	if !ok {
		return consolidatorPayload{}, false
	}

	var dropped []string
	if rawDrop, okDrop := obj["dropped_summary"]; okDrop {
		if err := json.Unmarshal(rawDrop, &dropped); err != nil {
			var asStr string
			if err2 := json.Unmarshal(rawDrop, &asStr); err2 == nil {
				_ = json.Unmarshal([]byte(asStr), &dropped)
			}
		}
	}

	return consolidatorPayload{
		DroppedSummary: dropped,
		FinalComments:  fcList,
		HasFinalKey:    true,
	}, true
}

func decodeConsolidatorCommentSlice(raw json.RawMessage) ([]consolidatorFinalComment, bool) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil, false
	}
	var list []consolidatorFinalComment
	if err := json.Unmarshal(raw, &list); err == nil {
		return list, true
	}
	// Handle string-encoded JSON array (e.g. {"comments": "[{...}]"}).
	var asStr string
	if err := json.Unmarshal(raw, &asStr); err == nil {
		asStr = llmloop.StripMarkdownFences(strings.TrimSpace(asStr))
		if err2 := json.Unmarshal([]byte(asStr), &list); err2 == nil && list != nil {
			return list, true
		}
	}
	return nil, false
}

func parseConsolidatorResponse(resp *llm.ChatResponse) (consolidatorPayload, bool) {
	// Some providers repair a cut-off response into syntactically valid JSON.
	if len(resp.Choices) > 0 {
		switch resp.Choices[0].FinishReason {
		case "length", "max_tokens":
			return consolidatorPayload{}, false
		}
	}
	for _, call := range resp.ToolCalls() {
		if call.Function.Name != prConsolidatorToolName && call.Function.Name != "code_comment" {
			continue
		}
		if payload, ok := parseConsolidatorPayload(call.Function.Arguments); ok {
			return payload, true
		}
	}
	if payload, ok := parseConsolidatorPayload(resp.Content()); ok {
		return payload, true
	}
	return consolidatorPayload{}, false
}

func normalizeConsolidatorCategory(c string) string {
	switch strings.ToLower(strings.TrimSpace(c)) {
	case "bug", "security", "performance", "maintainability", "test", "style", "documentation", "other":
		return strings.ToLower(strings.TrimSpace(c))
	default:
		return "bug"
	}
}

func normalizeConsolidatorSeverity(s string) string {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "critical", "high", "medium", "low":
		return strings.ToLower(strings.TrimSpace(s))
	default:
		return "medium"
	}
}
