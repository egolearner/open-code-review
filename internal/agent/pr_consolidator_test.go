// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/alibaba/open-code-review/internal/config/template"
	"github.com/alibaba/open-code-review/internal/llm"
	"github.com/alibaba/open-code-review/internal/model"
	"github.com/alibaba/open-code-review/internal/tool"
)

type stubConsolidatorLLM struct {
	resp      *llm.ChatResponse
	responses []*llm.ChatResponse
	err       error
	reqs      []llm.ChatRequest
}

func (s *stubConsolidatorLLM) CompletionsWithCtx(_ context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
	s.reqs = append(s.reqs, req)
	if s.err != nil {
		return nil, s.err
	}
	if len(s.reqs) <= len(s.responses) {
		return s.responses[len(s.reqs)-1], nil
	}
	return s.resp, nil
}

func newConsolidatorTestAgent(t *testing.T, client llm.LLMClient, skipFilter bool, diffs []model.Diff, cmts []model.LlmComment) *Agent {
	t.Helper()
	collector := tool.NewCommentCollector()
	for _, c := range cmts {
		collector.Add(c)
	}
	a := New(Args{
		RepoDir:          t.TempDir(),
		LLMClient:        client,
		Model:            "test-model",
		Template:         template.Template{MaxTokens: 200000, MaxCompletionTokens: 4096},
		CommentCollector: collector,
		SkipFilter:       skipFilter,
	})
	a.diffs = diffs
	return a
}

func TestParseConsolidatorWrappers(t *testing.T) {
	const payload = `{"final_comments":[{"path":"a.go","content":"missing guard"}],"dropped_summary":["c-2: dup"]}`
	for _, tc := range []struct {
		name, raw string
		valid     bool
	}{
		{"arguments object", `{"arguments":` + payload + `}`, true},
		{"arguments string", fmt.Sprintf(`{"arguments":%q}`, payload), true},
		{"parameters object", `{"parameters":` + payload + `}`, true},
		{"parameters string", fmt.Sprintf(`{"parameters":%q}`, payload), true},
		{"three layers", fmt.Sprintf(`{"arguments":{"parameters":{"arguments":%q}}}`, payload), true},
		{"four layers", `{"parameters":{"arguments":{"parameters":{"arguments":` + payload + `}}}}`, false},
		{"prefer inner payload", `{"comments":[],"arguments":` + payload + `}`, true},
		{"truncated string", `{"arguments":"{\"final_comments\":["}`, false},
		{"encoded null", `{"parameters":{"comments":"null"}}`, false},
		{"missing final key", `{"arguments":{"dropped_summary":[]}}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := parseConsolidatorPayload(tc.raw)
			if ok != tc.valid {
				t.Fatalf("ok=%t, want %t, payload=%+v", ok, tc.valid, got)
			}
			if ok && (!got.HasFinalKey || len(got.FinalComments) != 1 || got.FinalComments[0].Content != "missing guard" ||
				!slices.Equal(got.DroppedSummary, []string{"c-2: dup"})) {
				t.Fatalf("lost nested payload: %+v", got)
			}
		})
	}
}

func consolidatorReply(raw string) *llm.ChatResponse {
	return &llm.ChatResponse{
		Choices: []llm.Choice{{Message: llm.ResponseMessage{Content: &raw}}},
		Usage:   &llm.UsageInfo{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
	}
}

type testCandidate struct{ Stage, Reviewer, Path, Content string }

func requestedCandidates(t *testing.T, req llm.ChatRequest) []testCandidate {
	t.Helper()
	_, raw, ok := strings.Cut(req.Messages[1].ExtractText(), "```json\n")
	if !ok {
		t.Fatal("missing candidate payload")
	}
	raw, _, _ = strings.Cut(raw, "\n```")
	var items []testCandidate
	if err := json.Unmarshal([]byte(raw), &items); err != nil {
		t.Fatalf("candidate payload: %s, err=%v", raw, err)
	}
	return items
}

func TestPRConsolidatorChunkThreshold(t *testing.T) {
	for _, tc := range []struct {
		name        string
		files, want []int
	}{
		{"at threshold", []int{6, 6}, []int{12}},
		{"over threshold", []int{5, 5, 1, 2}, []int{10, 3}},
		{"keep file intact", []int{6, 5, 2}, []int{6, 7}},
		{"large single file", []int{15}, []int{15}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var candidates []model.LlmComment
			for i, n := range tc.files {
				for range n {
					candidates = append(candidates, model.LlmComment{Path: fmt.Sprintf("%d.go", i), Content: "raw"})
				}
			}
			stub := &stubConsolidatorLLM{resp: consolidatorReply(`{"final_comments":[]}`)}
			a := newConsolidatorTestAgent(t, stub, false, nil, candidates)
			a.executePRConsolidator(t.Context())
			var sizes []int
			for _, req := range stub.reqs {
				sizes = append(sizes, len(requestedCandidates(t, req)))
			}
			if !slices.Equal(sizes, tc.want) || a.args.CommentCollector.Snapshot() != 0 {
				t.Fatalf("chunks=%v want=%v, expected all candidates dropped", sizes, tc.want)
			}
		})
	}
}

func TestPRConsolidatorSplitRetry(t *testing.T) {
	truncated := consolidatorReply(`{"final_comments":[`)
	length := consolidatorReply(`{"final_comments":[]}`)
	length.Choices[0].FinishReason = "length"
	left := consolidatorReply(`{"final_comments":[{"source_ids":["c-0"],"content":"left"}]}`)
	right := consolidatorReply(`{"parameters":{"comments":[{"source_ids":["c-0"],"content":"right"}]}}`)
	for _, tc := range []struct {
		name      string
		count     int
		responses []*llm.ChatResponse
		wantSizes []int
		wantKept  int
	}{
		{"large file", 15, []*llm.ChatResponse{truncated, left, right}, []int{15, 8, 7}, 2},
		{"length finish", 7, []*llm.ChatResponse{length, left, right}, []int{7, 4, 3}, 2},
		{"one half still fails", 14, []*llm.ChatResponse{truncated, left, truncated}, []int{14, 7, 7}, 8},
		{"both halves fail", 14, []*llm.ChatResponse{truncated, truncated, truncated}, []int{14, 7, 7}, 14},
		{"no split at six", 6, []*llm.ChatResponse{truncated}, []int{6}, 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			candidates := make([]model.LlmComment, tc.count)
			for i := range candidates {
				candidates[i] = model.LlmComment{Path: "a.go", Stage: "round2", StartLine: i + 1, Content: fmt.Sprintf("raw-%d", i)}
			}
			candidates[0].Stage = "round1"
			stub := &stubConsolidatorLLM{responses: tc.responses, resp: truncated}
			a := newConsolidatorTestAgent(t, stub, false, nil, candidates)
			a.executePRConsolidator(t.Context())
			var sizes []int
			for i, req := range stub.reqs {
				items := requestedCandidates(t, req)
				sizes = append(sizes, len(items))
				if i == 2 && items[0].Stage != "round2_same_file" {
					t.Fatalf("lost primary file on retry: %+v", items[0])
				}
			}
			if !slices.Equal(sizes, tc.wantSizes) || a.runner.TotalTokensUsed() != int64(15*len(tc.wantSizes)) {
				t.Fatalf("calls=%v want=%v, tokens=%d", sizes, tc.wantSizes, a.runner.TotalTokensUsed())
			}
			got := a.args.CommentCollector.Comments()
			if len(got) != tc.wantKept {
				t.Fatalf("kept=%d want=%d", len(got), tc.wantKept)
			}
			switch tc.wantKept {
			case 2:
				if got[0].Content != "left" || got[1].Content != "right" || got[1].StartLine != tc.wantSizes[1]+1 {
					t.Fatalf("wrong retry results or local source IDs: %+v", got)
				}
			case 8:
				if got[0].Content != "left" || !slices.Equal(got[1:], candidates[7:]) {
					t.Fatalf("expected only the second half to fall back: %+v", got)
				}
			default:
				if !slices.Equal(got, candidates) {
					t.Fatalf("lost raw candidates: %+v", got)
				}
			}
		})
	}
}

func TestPRConsolidatorSplitPrefersFileBoundaries(t *testing.T) {
	var candidates []model.LlmComment
	for i := range 4 {
		for _, path := range []string{"a.go", "b.go", "c.go"} {
			candidates = append(candidates, model.LlmComment{Path: path, Content: fmt.Sprintf("%s-%d", path, i)})
		}
	}
	stub := &stubConsolidatorLLM{
		responses: []*llm.ChatResponse{consolidatorReply(`{"comments":[`)},
		resp:      consolidatorReply(`{"comments":[]}`),
	}
	a := newConsolidatorTestAgent(t, stub, false, nil, candidates)
	a.executePRConsolidator(t.Context())
	if len(stub.reqs) != 3 || a.args.CommentCollector.Snapshot() != 0 {
		t.Fatalf("expected two successful retries, calls=%d", len(stub.reqs))
	}
	files := make(map[string]int)
	seen := make(map[string]bool)
	for i, req := range stub.reqs[1:] {
		for _, item := range requestedCandidates(t, req) {
			if j, ok := files[item.Path]; ok && i != j {
				t.Fatalf("split file %s across retries", item.Path)
			}
			files[item.Path] = i
			if seen[item.Content] {
				t.Fatalf("repeated candidate %q", item.Content)
			}
			seen[item.Content] = true
		}
	}
	if len(seen) != len(candidates) {
		t.Fatalf("retried %d of %d candidates", len(seen), len(candidates))
	}
}

func TestPRConsolidatorSingleTrackStages(t *testing.T) {
	candidates := []model.LlmComment{
		{Path: "/a.go", Stage: "sweep"},
		{Path: "b.go", Stage: "sweep", StartLine: 12, Content: "missing guard"},
		{Path: "./a.go", Stage: "primary"},
		{Path: "c.go", Stage: "round2"},
		{Path: "c.go", Stage: "round1"},
		{Path: "d.go", Stage: "round2"},
		{Path: "e.go"},
		{Path: "e.go", Stage: "sweep"},
	}
	want := []string{"sweep_same_file", "sweep_new_file", "primary", "round2_same_file", "round1", "round2_new_file", "primary", "sweep_same_file"}
	content := `{"dropped_summary":[],"final_comments":[{"source_ids":["c-1"],"path":"b.go","content":"missing guard","severity":"low","category":"bug"}]}`
	stub := &stubConsolidatorLLM{resp: &llm.ChatResponse{Choices: []llm.Choice{{Message: llm.ResponseMessage{Content: &content}}}}}
	a := newConsolidatorTestAgent(t, stub, false, nil, candidates)
	a.executePRConsolidator(t.Context())
	if len(stub.reqs) != 1 || stub.reqs[0].Messages[0].ExtractText() != prConsolidatorSingleSystemPrompt {
		t.Fatal("expected one single-reviewer editorial pass")
	}
	items := requestedCandidates(t, stub.reqs[0])
	if len(items) != len(want) {
		t.Fatalf("candidate count=%d want=%d", len(items), len(want))
	}
	for i, item := range items {
		if item.Stage != want[i] || item.Reviewer != "" {
			t.Errorf("candidate %d = %+v, want only stage %s", i, item, want[i])
		}
	}
	got := a.args.CommentCollector.Comments()
	if len(got) != 1 || got[0].Path != "b.go" || got[0].StartLine != 12 || got[0].Severity != "low" {
		t.Fatalf("consolidated comments = %+v", got)
	}
}

func TestPRConsolidatorPreservesReusedPrefix(t *testing.T) {
	content := `{"final_comments":[]}`
	stub := &stubConsolidatorLLM{resp: &llm.ChatResponse{Choices: []llm.Choice{{Message: llm.ResponseMessage{Content: &content}}}}}
	a := newConsolidatorTestAgent(t, stub, false, nil, []model.LlmComment{
		{Path: "cached.go", Content: "parent finding"},
		{Path: "fresh.go", Content: "style"},
	})
	a.reusedCommentCount = 1
	a.executePRConsolidator(t.Context())
	if len(stub.reqs) != 1 || strings.Contains(stub.reqs[0].Messages[1].ExtractText(), "cached.go") {
		t.Fatal("expected only fresh candidates in the consolidation prompt")
	}
	if got := a.args.CommentCollector.Comments(); len(got) != 1 || got[0].Content != "parent finding" {
		t.Fatalf("expected reused comment to survive, got %+v", got)
	}
}

func TestPRConsolidator_MergeAndDrop(t *testing.T) {
	rawArgs := map[string]any{
		"dropped_summary": []string{"c-2: formatting nit"},
		"final_comments": []map[string]any{
			{
				"source_ids": []string{"c-0", "c-1"},
				"path":       "a.go",
				"start_line": 10,
				"end_line":   20,
				"category":   "bug",
				"severity":   "high",
				"content":    "Merged two related issues in foo().",
			},
			{
				"source_ids": []string{"c-3"},
				"path":       "b.go",
				"category":   "security",
				"severity":   "critical",
				"content":    "Unsanitized SQL query.",
			},
		},
	}
	argBytes, _ := json.Marshal(rawArgs)
	resp := &llm.ChatResponse{
		Choices: []llm.Choice{{
			Message: llm.ResponseMessage{
				Role: "assistant",
				ToolCalls: []llm.ToolCall{{
					ID:   "tc-1",
					Type: "function",
					Function: llm.FunctionCall{
						Name:      prConsolidatorToolName,
						Arguments: string(argBytes),
					},
				}},
			},
		}},
		Usage: &llm.UsageInfo{PromptTokens: 100, CompletionTokens: 50, TotalTokens: 150},
	}
	stub := &stubConsolidatorLLM{resp: resp}
	a := newConsolidatorTestAgent(t, stub, false,
		[]model.Diff{{NewPath: "a.go", Diff: "@@ -1 +1 @@\n+x"}, {NewPath: "b.go", Diff: "@@ -1 +1 @@\n+y"}},
		[]model.LlmComment{
			{Path: "a.go", StartLine: 10, EndLine: 12, Content: "issue 1", ExistingCode: "orig1", SuggestionCode: "fix1", Reviewer: "Reviewer_A"},
			{Path: "a.go", StartLine: 15, EndLine: 20, Content: "issue 2", Reviewer: "Reviewer_B"},
			{Path: "a.go", StartLine: 30, EndLine: 31, Content: "indent nit", Category: "style", Reviewer: "Reviewer_A"},
			{Path: "b.go", StartLine: 42, EndLine: 45, Content: "sql injection", ExistingCode: "db.Exec(q)", SuggestionCode: "db.Exec(stmt, arg)", Reviewer: "Reviewer_B"},
		},
	)

	a.executePRConsolidator(context.Background())

	got := a.args.CommentCollector.Comments()
	if len(got) != 2 {
		t.Fatalf("expected 2 consolidated comments, got %d", len(got))
	}
	if !strings.Contains(stub.reqs[0].Messages[0].ExtractText(), "TWO independent code reviewers") {
		t.Fatalf("expected dual-reviewer prompt when both Reviewer_A and Reviewer_B present")
	}
	if got[0].Path != "a.go" || got[0].StartLine != 10 || got[0].EndLine != 20 || got[0].SuggestionCode != "" {
		t.Fatalf("unexpected merged comment: %+v", got[0])
	}
	if got[1].Path != "b.go" || got[1].StartLine != 42 || got[1].EndLine != 45 || got[1].ExistingCode != "db.Exec(q)" || got[1].SuggestionCode != "db.Exec(stmt, arg)" {
		t.Fatalf("expected single kept comment to preserve line/code metadata, got %+v", got[1])
	}
	if a.runner.TotalTokensUsed() != 150 {
		t.Fatalf("expected 150 recorded tokens, got %d", a.runner.TotalTokensUsed())
	}
}

func TestPRConsolidator_StringEncodedCommentsAlias(t *testing.T) {
	inner, _ := json.Marshal([]map[string]any{
		{"path": "foo.rs", "content": "Unit mismatch in timestamp", "category": "bug", "severity": "high"},
	})
	argBytes, _ := json.Marshal(map[string]any{"comments": string(inner)})
	resp := &llm.ChatResponse{
		Choices: []llm.Choice{{
			Message: llm.ResponseMessage{
				Role: "assistant",
				ToolCalls: []llm.ToolCall{{
					ID:   "tc-1",
					Type: "function",
					Function: llm.FunctionCall{
						Name:      prConsolidatorToolName,
						Arguments: string(argBytes),
					},
				}},
			},
		}},
	}
	stub := &stubConsolidatorLLM{resp: resp}
	a := newConsolidatorTestAgent(t, stub, false,
		[]model.Diff{{NewPath: "foo.rs", Diff: "+x"}},
		[]model.LlmComment{{Path: "foo.rs", StartLine: 10, EndLine: 12, Content: "raw bug"}},
	)
	a.executePRConsolidator(context.Background())
	got := a.args.CommentCollector.Comments()
	if len(got) != 1 || got[0].Content != "Unit mismatch in timestamp" {
		t.Fatalf("expected string-encoded comments alias to parse cleanly, got %+v", got)
	}
}

func TestPRConsolidator_MissingKeyFailsOpen(t *testing.T) {
	resp := &llm.ChatResponse{
		Choices: []llm.Choice{{
			Message: llm.ResponseMessage{
				Role: "assistant",
				ToolCalls: []llm.ToolCall{{
					ID:   "tc-1",
					Type: "function",
					Function: llm.FunctionCall{
						Name:      prConsolidatorToolName,
						Arguments: `{"unexpected_key": []}`,
					},
				}},
			},
		}},
	}
	stub := &stubConsolidatorLLM{resp: resp}
	a := newConsolidatorTestAgent(t, stub, false,
		[]model.Diff{{NewPath: "a.go", Diff: "+x"}},
		[]model.LlmComment{{Path: "a.go", StartLine: 1, EndLine: 1, Content: "real bug"}},
	)
	a.executePRConsolidator(context.Background())
	if got := a.args.CommentCollector.Comments(); len(got) != 1 || got[0].Content != "real bug" {
		t.Fatalf("expected missing schema key to fail open and preserve original comments, got %+v", got)
	}
}

func TestPRConsolidator_FailsOpenOnError(t *testing.T) {
	stub := &stubConsolidatorLLM{err: errors.New("boom")}
	a := newConsolidatorTestAgent(t, stub, false,
		[]model.Diff{{NewPath: "a.go", Diff: "+x"}},
		[]model.LlmComment{{Path: "a.go", StartLine: 1, EndLine: 1, Content: "real bug"}},
	)
	a.executePRConsolidator(context.Background())
	if got := a.args.CommentCollector.Comments(); len(got) != 1 || got[0].Content != "real bug" {
		t.Fatalf("expected fail-open preservation, got %+v", got)
	}
}

func TestPRConsolidator_SkipsWhenSkipFilter(t *testing.T) {
	stub := &stubConsolidatorLLM{err: errors.New("should not be called")}
	a := newConsolidatorTestAgent(t, stub, true,
		[]model.Diff{{NewPath: "a.go", Diff: "+x"}},
		[]model.LlmComment{{Path: "a.go", StartLine: 1, EndLine: 1, Content: "real bug"}},
	)
	a.executePRConsolidator(context.Background())
	if len(stub.reqs) != 0 {
		t.Fatalf("expected 0 LLM calls when SkipFilter=true, got %d", len(stub.reqs))
	}
}

func TestPartitionCandidatesByFile(t *testing.T) {
	var cmts []model.LlmComment
	for i := 0; i < 15; i++ {
		cmts = append(cmts, model.LlmComment{Path: "a.go", Content: "a"})
	}
	for i := 0; i < 15; i++ {
		cmts = append(cmts, model.LlmComment{Path: "b.go", Content: "b"})
	}
	for i := 0; i < 5; i++ {
		cmts = append(cmts, model.LlmComment{Path: "c.go", Content: "c"})
	}
	chunks := partitionCandidatesByFile(cmts, 26)
	if len(chunks) != 2 {
		t.Fatalf("expected 2 file-preserving chunks, got %d", len(chunks))
	}
	if len(chunks[0]) != 15 || len(chunks[1]) != 20 {
		t.Fatalf("unexpected chunk sizes: %d, %d", len(chunks[0]), len(chunks[1]))
	}
}

func TestPRConsolidator_TripleMajorityPrompt(t *testing.T) {
	argBytes, _ := json.Marshal(map[string]any{
		"dropped_summary": []string{"c-2: 1/3 minor nit"},
		"final_comments": []map[string]any{
			{"source_ids": []string{"c-0", "c-1"}, "path": "a.go", "start_line": 10, "end_line": 12, "category": "bug", "severity": "high", "content": "Real bug agreed by A and B."},
		},
	})
	resp := &llm.ChatResponse{
		Choices: []llm.Choice{{
			Message: llm.ResponseMessage{
				Role: "assistant",
				ToolCalls: []llm.ToolCall{{
					ID: "tc-1", Type: "function",
					Function: llm.FunctionCall{Name: prConsolidatorToolName, Arguments: string(argBytes)},
				}},
			},
		}},
	}
	stub := &stubConsolidatorLLM{resp: resp}
	a := newConsolidatorTestAgent(t, stub, false,
		[]model.Diff{{NewPath: "a.go", Diff: "+x"}},
		[]model.LlmComment{
			{Path: "a.go", StartLine: 10, EndLine: 12, Content: "bug", Reviewer: "Reviewer_A"},
			{Path: "a.go", StartLine: 10, EndLine: 12, Content: "bug", Reviewer: "Reviewer_B"},
			{Path: "a.go", StartLine: 20, EndLine: 20, Content: "minor nit", Reviewer: "Reviewer_C"},
		},
	)
	a.args.Template.ParallelReviewPasses = 3
	a.executePRConsolidator(context.Background())
	if !strings.Contains(stub.reqs[0].Messages[0].ExtractText(), "THREE independent code reviewers") {
		t.Fatalf("expected triple majority-vote prompt")
	}
	if got := a.args.CommentCollector.Comments(); len(got) != 1 {
		t.Fatalf("expected 1 comment, got %d", len(got))
	}
}
