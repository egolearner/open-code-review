// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"path"
	"slices"
	"strings"
	"time"

	"github.com/alibaba/open-code-review/internal/llm"
	"github.com/alibaba/open-code-review/internal/llmloop"
	"github.com/alibaba/open-code-review/internal/model"
	"github.com/alibaba/open-code-review/internal/session"
	"github.com/alibaba/open-code-review/internal/stdout"
	"github.com/alibaba/open-code-review/internal/telemetry"

	"go.opentelemetry.io/otel/attribute"
)

const prConsolidatorToolName = "submit_final_comments"

const (
	// Keep a large single file intact until a failed call warrants splitting it.
	maxConsolidatorCandidatesPerCall = 12
	targetConsolidatorChunkSize      = 10
	minConsolidatorSplitSize         = 7
)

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
									"enum": []any{"bug", "security", "performance", "maintainability", "test", "style", "documentation", "other"},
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

func (a *Agent) executePRConsolidator(ctx context.Context) bool {
	ctx, span := telemetry.StartSpan(ctx, "review_filter.execute")
	defer span.End()
	if a.args.SkipFilter {
		telemetry.SetAttr(span, "skipped", true)
		fmt.Fprintln(stdout.Writer(), "[ocr] PR consolidator skipped (--no-filter)")
		return false
	}
	task := a.args.Template.ReviewFilterTask
	if a.args.LLMClient == nil || task == nil || len(task.Messages) == 0 {
		return false
	}
	candidates := a.args.CommentCollector.Since(a.reusedCommentCount)
	if len(candidates) == 0 {
		return false
	}
	telemetry.SetAttr(span, "comments.before", len(candidates))

	primaryPaths := primaryCommentPaths(candidates)
	chunks := [][]model.LlmComment{candidates}
	if len(candidates) > maxConsolidatorCandidatesPerCall {
		chunks = partitionCandidatesByFile(candidates, targetConsolidatorChunkSize)
	}
	var final []model.LlmComment
	var splits, failOpens int
	anySucceeded := false
	attempt := func(chunk []model.LlmComment, key string, allowSplit bool) (needsSplit bool) {
		comments, ok := a.runConsolidatorCall(ctx, chunk, key, primaryPaths)
		switch {
		case ok:
			anySucceeded = true
		case allowSplit && len(chunk) >= minConsolidatorSplitSize && ctx.Err() == nil:
			return true
		default:
			failOpens++
			comments = chunk
		}
		final = append(final, comments...)
		return false
	}
	for i, chunk := range chunks {
		if ctx.Err() != nil {
			return false
		}
		key := "__pr_consolidator__"
		if len(chunks) > 1 {
			key = fmt.Sprintf("__pr_consolidator_chunk_%d__", i)
		}
		if attempt(chunk, key, true) {
			splits++
			for j, half := range splitConsolidatorCandidates(chunk) {
				if ctx.Err() != nil {
					return false
				}
				attempt(half, fmt.Sprintf("%s_retry_%d", key, j), false)
			}
		}
	}
	if ctx.Err() != nil {
		return false
	}
	telemetry.SetAttr(span, "comments.after", len(final))
	telemetry.SetAttr(span, "comments.filtered", len(candidates)-len(final))
	telemetry.Event(ctx, "pr_consolidator.completed",
		attribute.Int("before", len(candidates)),
		attribute.Int("after", len(final)),
		attribute.Int("chunks", len(chunks)),
		attribute.Int("splits", splits),
		attribute.Int("fail_opens", failOpens))
	fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator (chunks=%d, splits=%d, fail-opens=%d): %d -> %d comment(s)\n",
		len(chunks), splits, failOpens, len(candidates), len(final))
	if anySucceeded {
		a.args.CommentCollector.ReplaceSince(a.reusedCommentCount, final)
	}
	return anySucceeded
}

func consolidatorPath(p string) string {
	return strings.TrimPrefix(path.Clean(strings.ReplaceAll(p, "\\", "/")), "/")
}

func partitionCandidatesByFile(candidates []model.LlmComment, maxPerChunk int) [][]model.LlmComment {
	byPath := make(map[string][]model.LlmComment)
	for _, c := range candidates {
		p := consolidatorPath(c.Path)
		byPath[p] = append(byPath[p], c)
	}

	var chunks [][]model.LlmComment
	var cur []model.LlmComment
	for _, p := range slices.Sorted(maps.Keys(byPath)) {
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
			primary[consolidatorPath(c.Path)] = true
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

func clipConsolidatorText(s string, limit int) string {
	n := 0
	for i := range s {
		if n == limit {
			return s[:i]
		}
		n++
	}
	return s
}

func consolidatorCommentsJSON(candidates []model.LlmComment, primaryPaths map[string]bool) string {
	type candItem struct {
		ID           string `json:"id"`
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
		p := consolidatorPath(c.Path)
		items[i] = candItem{
			ID:           fmt.Sprintf("c-%d", i),
			Stage:        candidateStage(c.Stage, primaryPaths[p]),
			Path:         p,
			StartLine:    c.StartLine,
			EndLine:      c.EndLine,
			Category:     c.Category,
			Severity:     c.Severity,
			ExistingCode: clipConsolidatorText(c.ExistingCode, 200),
			Content:      c.Content,
		}
	}
	data, _ := json.MarshalIndent(items, "", "  ")
	return string(data)
}

func (a *Agent) consolidatorMessages(candidates []model.LlmComment, primaryPaths map[string]bool) []llm.Message {
	paths := make(map[string]bool)
	for _, c := range candidates {
		paths[consolidatorPath(c.Path)] = true
	}
	diffs := make([]model.Diff, 0, len(paths))
	for _, p := range slices.Sorted(maps.Keys(paths)) {
		d := model.Diff{NewPath: p}
		if source := a.findDiff(p); source != nil {
			d.Diff = source.Diff
		}
		diffs = append(diffs, d)
	}

	header := fmt.Sprintf("%d candidate(s) across %d file(s)", len(candidates), len(paths))
	comments := consolidatorCommentsJSON(candidates, primaryPaths)
	limit := llmloop.PromptTokenLimit(a.args.Template.MaxTokens)
	const minChars = 1500
	budget := max(minChars, min(6500, 36000/max(1, len(paths))))
	for {
		compact := slices.Clone(diffs)
		for i, d := range compact {
			if clipped := clipConsolidatorText(d.Diff, budget); len(clipped) < len(d.Diff) {
				compact[i].Diff = clipped + fmt.Sprintf("\n... [truncated at %d chars]", budget)
			}
		}
		replacer := strings.NewReplacer(
			"{{header}}", header,
			"{{diff}}", buildConcatenatedDiffs(compact),
			"{{comments}}", comments,
		)
		var messages []llm.Message
		for _, m := range a.args.Template.ReviewFilterTask.Messages {
			messages = append(messages, llm.NewTextMessage(m.Role, replacer.Replace(m.Content)))
		}
		if limit <= 0 || llmloop.CountMessagesTokens(messages) <= limit {
			return messages
		}
		if budget <= minChars {
			return nil
		}
		budget = max(minChars, budget/2)
	}
}

func (a *Agent) runConsolidatorCall(ctx context.Context, candidates []model.LlmComment, key string, primaryPaths map[string]bool) ([]model.LlmComment, bool) {
	messages := a.consolidatorMessages(candidates, primaryPaths)
	if messages == nil {
		fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator prompt exceeds token limit (%s)\n", key)
		return nil, false
	}
	fs := a.session.GetOrCreateFileSession(key)
	rec := fs.AppendTaskRecord(session.ReviewFilterTask, messages)
	ctx = llm.ContextWithSessionKey(ctx,
		llm.SessionTaskKey(a.session.SessionID, string(session.ReviewFilterTask), key))
	startTime := time.Now()
	reqCtx := llm.WithRequestMeta(ctx, a.newRequestMeta(key, session.ReviewFilterTask, rec.RequestNo))

	reqCtx, llmSpan := telemetry.StartLLMSpan(reqCtx, a.args.Model)
	resp, err := a.args.LLMClient.CompletionsWithCtx(reqCtx, llm.ChatRequest{
		Model:     a.args.Model,
		Messages:  messages,
		Tools:     prConsolidatorTools,
		MaxTokens: a.args.Template.CompletionTokenLimit(),
	})
	duration := time.Since(startTime)
	if err == nil && resp == nil {
		err = fmt.Errorf("empty response")
	}
	if err != nil {
		telemetry.RecordLLMResult(llmSpan, duration, 0, err)
		llmSpan.End()
		rec.SetError(err, duration)
		fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator failed (%s): %v\n", key, err)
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
		fmt.Fprintf(stdout.Writer(), "[ocr] PR consolidator returned invalid or truncated output (%s)\n", key)
		return nil, false
	}

	return resolveConsolidatedComments(payload.FinalComments, candidates)
}

func resolveConsolidatedComments(final []consolidatorFinalComment, candidates []model.LlmComment) ([]model.LlmComment, bool) {
	byID := make(map[string]model.LlmComment, len(candidates))
	paths := make(map[string]string)
	for i, c := range candidates {
		byID[fmt.Sprintf("c-%d", i)] = c
		paths[consolidatorPath(c.Path)] = c.Path
	}

	out := make([]model.LlmComment, 0, len(final))
	for _, fc := range final {
		var source model.LlmComment
		for _, id := range fc.SourceIDs {
			if c, ok := byID[id]; ok {
				source = c
				break
			}
		}
		p := fc.Path
		if _, exists := paths[p]; !exists {
			p = strings.TrimSpace(p)
			if p == "" {
				p = source.Path
			}
		}
		// A rewritten path must never move a finding into a reused file or another chunk.
		original := paths[consolidatorPath(p)]
		content := strings.TrimSpace(fc.Content)
		if original == "" || content == "" || (source.Path != "" && original != source.Path) {
			return nil, false
		}
		if fc.StartLine <= 0 {
			fc.StartLine = source.StartLine
		}
		if fc.EndLine <= 0 {
			fc.EndLine = source.EndLine
		}
		c := model.LlmComment{
			Path:      original,
			Content:   content,
			StartLine: fc.StartLine,
			EndLine:   max(fc.StartLine, fc.EndLine),
			Category:  normalizeConsolidatorCategory(fc.Category),
			Severity:  normalizeConsolidatorSeverity(fc.Severity),
		}
		if len(fc.SourceIDs) == 1 {
			c.ExistingCode = source.ExistingCode
			c.SuggestionCode = source.SuggestionCode
		}
		out = append(out, c)
	}
	return out, true
}

type consolidatorPayload struct {
	FinalComments  []consolidatorFinalComment
	DroppedSummary []string
}

func unwrapConsolidatorJSON(raw json.RawMessage) []byte {
	if len(raw) > 0 && raw[0] == '"' {
		var s string
		if json.Unmarshal(raw, &s) == nil {
			return []byte(llmloop.StripMarkdownFences(strings.TrimSpace(s)))
		}
	}
	return raw
}

func parseConsolidatorPayload(raw string) (consolidatorPayload, bool) {
	return parseConsolidatorObject([]byte(llmloop.StripMarkdownFences(strings.TrimSpace(raw))), 3)
}

func parseConsolidatorObject(raw []byte, depth int) (consolidatorPayload, bool) {
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil {
		return consolidatorPayload{}, false
	}
	if depth > 0 {
		for _, key := range []string{"arguments", "parameters"} {
			if nested, exists := obj[key]; exists {
				if payload, ok := parseConsolidatorObject(unwrapConsolidatorJSON(nested), depth-1); ok {
					return payload, true
				}
			}
		}
	}
	var payload consolidatorPayload
	final, ok := obj["final_comments"]
	if !ok {
		final = obj["comments"]
	}
	// Only an explicit empty array may drop the entire chunk.
	if json.Unmarshal(unwrapConsolidatorJSON(final), &payload.FinalComments) != nil || payload.FinalComments == nil {
		return consolidatorPayload{}, false
	}
	if dropped, ok := obj["dropped_summary"]; ok {
		_ = json.Unmarshal(unwrapConsolidatorJSON(dropped), &payload.DroppedSummary)
	}
	return payload, true
}

func parseConsolidatorResponse(resp *llm.ChatResponse) (consolidatorPayload, bool) {
	// Some providers repair a cut-off response into syntactically valid JSON.
	if resp == nil || len(resp.Choices) == 0 {
		return consolidatorPayload{}, false
	}
	switch resp.Choices[0].FinishReason {
	case "length", "max_tokens":
		return consolidatorPayload{}, false
	}
	for _, call := range resp.ToolCalls() {
		if call.Function.Name != prConsolidatorToolName && call.Function.Name != "code_comment" {
			continue
		}
		if payload, ok := parseConsolidatorPayload(call.Function.Arguments); ok {
			return payload, true
		}
	}
	return parseConsolidatorPayload(resp.Content())
}

func normalizeConsolidatorCategory(c string) string {
	c = strings.ToLower(strings.TrimSpace(c))
	switch c {
	case "bug", "security", "performance", "maintainability", "test", "style", "documentation", "other":
		return c
	default:
		return "bug"
	}
}

func normalizeConsolidatorSeverity(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	switch s {
	case "critical", "high", "medium", "low":
		return s
	default:
		return "medium"
	}
}
