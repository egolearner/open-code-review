// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/alibaba/open-code-review/internal/config/template"
	"github.com/alibaba/open-code-review/internal/llm"
	"github.com/alibaba/open-code-review/internal/llmloop"
	"github.com/alibaba/open-code-review/internal/model"
	"github.com/alibaba/open-code-review/internal/session"
	"github.com/alibaba/open-code-review/internal/tool"
)

type consolidatorClient func(context.Context, llm.ChatRequest) (*llm.ChatResponse, error)

func (f consolidatorClient) CompletionsWithCtx(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
	return f(ctx, req)
}

func newConsolidatorAgent(t *testing.T, client llm.LLMClient) *Agent {
	t.Helper()
	a := newManifestFlowAgentWithClient(t, nil, nil, client)
	a.args.Template.ReviewFilterTask = &template.LlmConversation{Messages: []template.ChatMessage{
		{Role: "system", Content: "custom {{header}}"},
		{Role: "user", Content: "{{diff}}\n{{comments}}"},
	}}
	return a
}

func consolidatorReply(body string) *llm.ChatResponse {
	return &llm.ChatResponse{
		Choices: []llm.Choice{{Message: llm.ResponseMessage{Content: &body}}},
		Usage:   &llm.UsageInfo{PromptTokens: 5, CompletionTokens: 2},
	}
}

func TestConsolidatorStages(t *testing.T) {
	comments := []model.LlmComment{
		{Path: "./a.go", Stage: "round2"},
		{Path: "b.go", Stage: "round2"},
		{Path: "a.go", Stage: "round1"},
		{Path: "c.go"},
		{Path: "d.go", Stage: "primary"},
	}
	data, err := json.Marshal(comments)
	if err != nil || strings.Contains(string(data), "round") || strings.Contains(string(data), "primary") {
		t.Fatalf("stage leaked into review: %s, %v", data, err)
	}
	var items []struct{ Stage string }
	raw := consolidatorCommentsJSON(comments, primaryCommentPaths(comments))
	if err := json.Unmarshal([]byte(raw), &items); err != nil {
		t.Fatal(err)
	}
	want := []string{"round2_same_file", "round2_new_file", "round1", "primary", "primary"}
	if len(items) != len(want) {
		t.Fatalf("items = %v", items)
	}
	for i, stage := range want {
		if items[i].Stage != stage {
			t.Errorf("stage[%d] = %q, want %q", i, items[i].Stage, stage)
		}
	}
}

func TestParseConsolidatorPayload(t *testing.T) {
	nested := `{"arguments":{"parameters":"{\"arguments\":{\"comments\":\"[{\\\"content\\\":\\\"issue\\\"}]\",\"dropped_summary\":\"[\\\"c-1: dup\\\"]\"}}"}}`
	payload, ok := parseConsolidatorPayload("```json\n" + nested + "\n```")
	if !ok || len(payload.FinalComments) != 1 || payload.FinalComments[0].Content != "issue" || !slices.Equal(payload.DroppedSummary, []string{"c-1: dup"}) {
		t.Fatalf("nested payload = %+v, ok = %t", payload, ok)
	}
	for _, raw := range []string{"", "[]", "null", "{}", `{"dropped_summary":[]}`, `{"comments":null}`,
		`{"final_comments":"null"}`, `{"final_comments":{}}`, `{"final_comments":[`, `{"parameters":` + nested + `}`} {
		if _, ok := parseConsolidatorPayload(raw); ok {
			t.Errorf("accepted invalid payload: %s", raw)
		}
	}
	for _, raw := range []string{`{"comments":[]}`, `{"parameters":{"final_comments":"[]"}}`} {
		if p, ok := parseConsolidatorPayload(raw); !ok || len(p.FinalComments) != 0 {
			t.Errorf("rejected explicit empty result: %s", raw)
		}
	}
}

func TestParseConsolidatorResponse(t *testing.T) {
	resp := consolidatorReply(`{"final_comments":[]}`)
	choice := &resp.Choices[0]
	choice.Message.ToolCalls = []llm.ToolCall{
		{Function: llm.FunctionCall{Name: "unrelated", Arguments: `{"comments":[]}`}},
		{Function: llm.FunctionCall{Name: "code_comment", Arguments: `{"comments":[{"path":"a.go","content":"issue"}]}`}},
	}
	if p, ok := parseConsolidatorResponse(resp); !ok || len(p.FinalComments) != 1 {
		t.Fatalf("tool response = %+v, ok = %t", p, ok)
	}
	for _, reason := range []string{"length", "max_tokens"} {
		choice.FinishReason = reason
		if _, ok := parseConsolidatorResponse(resp); ok {
			t.Fatalf("accepted truncated output: %s", reason)
		}
	}
}

func TestResolveConsolidatedComments(t *testing.T) {
	candidates := []model.LlmComment{
		{Path: "a.go", ExistingCode: "old", SuggestionCode: "new", StartLine: 7, EndLine: 9},
		{Path: "a.go", StartLine: 12},
		{Path: "b.go"},
	}
	final := []consolidatorFinalComment{
		{SourceIDs: []string{"c-0"}, Content: " issue ", Category: " Test ", Severity: "High"},
		{SourceIDs: []string{"c-0", "c-1"}, Path: "/a.go", Content: "combined", StartLine: 11, EndLine: 10},
	}
	got, ok := resolveConsolidatedComments(final, candidates)
	want := []model.LlmComment{
		{Path: "a.go", Content: "issue", ExistingCode: "old", SuggestionCode: "new", StartLine: 7, EndLine: 9, Category: "test", Severity: "high"},
		{Path: "a.go", Content: "combined", StartLine: 11, EndLine: 11, Category: "bug", Severity: "medium"},
	}
	if !ok || !slices.Equal(got, want) {
		t.Fatalf("resolved = %+v, ok = %t", got, ok)
	}
	for _, bad := range []consolidatorFinalComment{
		{Path: "a.go", Content: " "},
		{Path: "cached.go", Content: "outside chunk"},
		{Path: "b.go", SourceIDs: []string{"c-0"}, Content: "wrong subject"},
	} {
		if _, ok := resolveConsolidatedComments([]consolidatorFinalComment{bad}, candidates); ok {
			t.Fatalf("accepted %+v", bad)
		}
	}
}

func TestConsolidatorFileBoundaries(t *testing.T) {
	var comments []model.LlmComment
	for range 5 {
		for _, path := range []string{"c.go", "b.go", "a.go"} {
			comments = append(comments, model.LlmComment{Path: path})
		}
	}
	chunks := partitionCandidatesByFile(comments, 10)
	if len(chunks) != 2 || len(chunks[0]) != 10 || len(chunks[1]) != 5 {
		t.Fatalf("chunks = %v", chunks)
	}
	halves := splitConsolidatorCandidates(comments)
	seen := make(map[string]int)
	for i, half := range halves {
		for _, c := range half {
			if prev, exists := seen[c.Path]; exists && prev != i {
				t.Fatalf("split file %s", c.Path)
			}
			seen[c.Path] = i
		}
	}
	if len(seen) != 3 || len(halves[0])+len(halves[1]) != len(comments) || len(halves[1]) == 0 {
		t.Fatalf("halves = %v", halves)
	}
}

func TestConsolidatorSplitRetry(t *testing.T) {
	var keys []string
	var a *Agent
	client := consolidatorClient(func(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
		meta, ok := llm.RequestMetaFromContext(ctx)
		if !ok || llm.SessionKeyFromContext(ctx) != llm.SessionTaskKey(a.session.SessionID, string(session.ReviewFilterTask), meta.FilePath) {
			t.Fatalf("missing session identity: %+v", meta)
		}
		keys = append(keys, meta.FilePath)
		switch len(keys) {
		case 1, 2:
			return consolidatorReply(`{"dropped_summary":[]}`), nil
		case 3:
			prompt := req.Messages[1].ExtractText()
			if strings.Count(prompt, "round2_same_file") != 7 || strings.Contains(prompt, "round1") {
				t.Fatalf("retry lost first-round provenance: %s", prompt)
			}
		}
		return consolidatorReply(`{"final_comments":[]}`), nil
	})
	a = newConsolidatorAgent(t, client)
	for i := range 14 {
		stage := "round2"
		if i == 0 {
			stage = "round1"
		}
		a.args.CommentCollector.Add(model.LlmComment{Path: "a.go", Content: fmt.Sprint(i), Stage: stage})
	}
	a.args.CommentCollector.Add(model.LlmComment{Path: "b.go", Content: "drop"})
	before := a.args.CommentCollector.Comments()
	a.executePRConsolidator(context.Background())
	want := []string{"__pr_consolidator_chunk_0__", "__pr_consolidator_chunk_0___retry_0", "__pr_consolidator_chunk_0___retry_1", "__pr_consolidator_chunk_1__"}
	if !slices.Equal(keys, want) || a.TotalTokensUsed() != 28 {
		t.Fatalf("keys = %v, tokens = %d", keys, a.TotalTokensUsed())
	}
	if got := a.args.CommentCollector.Comments(); !slices.Equal(got, before[:7]) {
		t.Fatalf("expected only the failed half, got %v", got)
	}
}

func TestConsolidatorThresholds(t *testing.T) {
	for _, tc := range []struct{ size, calls int }{{6, 1}, {7, 3}, {12, 3}, {13, 4}} {
		client := &filterRequestCaptureClient{err: context.DeadlineExceeded}
		a := newConsolidatorAgent(t, client)
		for i := range tc.size {
			a.args.CommentCollector.Add(model.LlmComment{Path: fmt.Sprintf("%d.go", i), Content: "keep"})
		}
		before := a.args.CommentCollector.Comments()
		if a.executePRConsolidator(context.Background()) || client.calls != tc.calls || !slices.Equal(before, a.args.CommentCollector.Comments()) {
			t.Errorf("size %d: calls = %d, want %d, comments = %v", tc.size, client.calls, tc.calls, a.args.CommentCollector.Comments())
		}
	}
}

func TestConsolidatorPromptBudget(t *testing.T) {
	client := &filterRequestCaptureClient{}
	a := newConsolidatorAgent(t, client)
	a.diffs = []model.Diff{{NewPath: "a.go", Diff: strings.Repeat("+x\n", 3000)}, {NewPath: "other.go", Diff: "unrelated"}}
	c := model.LlmComment{Path: "a.go", ExistingCode: strings.Repeat("z", 201), Content: "{{diff}}"}
	a.args.CommentCollector.Add(c)
	msgs := a.consolidatorMessages([]model.LlmComment{c}, nil)
	body := msgs[1].ExtractText()
	if msgs[0].ExtractText() != "custom 1 candidate(s) across 1 file(s)" || !strings.Contains(body, "6500 chars") ||
		strings.Contains(body, "unrelated") || strings.Contains(body, c.ExistingCode) || !strings.Contains(body, "{{diff}}") {
		t.Fatalf("unexpected prompt: %s", body)
	}
	a.args.Template.MaxTokens = llmloop.CountMessagesTokens(msgs)
	a.executePRConsolidator(context.Background())
	if client.calls != 1 || llmloop.CountMessagesTokens(client.request.Messages) > llmloop.PromptTokenLimit(a.args.Template.MaxTokens) {
		t.Fatalf("prompt did not shrink to fit, calls = %d", client.calls)
	}
	a.args.Template.MaxTokens = 10
	a.executePRConsolidator(context.Background())
	if client.calls != 1 || a.args.CommentCollector.Snapshot() != 1 {
		t.Fatal("oversized prompt should preserve its candidates without a request")
	}
}

func TestConsolidatorCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls := 0
	a := newConsolidatorAgent(t, consolidatorClient(func(context.Context, llm.ChatRequest) (*llm.ChatResponse, error) {
		calls++
		cancel()
		return consolidatorReply(`{"final_comments":[]}`), nil
	}))
	for i := range 13 {
		a.args.CommentCollector.Add(model.LlmComment{Path: fmt.Sprintf("%d.go", i), Content: "keep"})
	}
	if a.executePRConsolidator(ctx) || calls != 1 || a.args.CommentCollector.Snapshot() != 13 {
		t.Fatal("cancellation should stop further calls and preserve the original findings")
	}
}

func TestConsolidatorResumeCheckpoints(t *testing.T) {
	setTestHome(t, t.TempDir())
	repo := t.TempDir()
	diffs := []model.Diff{
		{NewPath: "cached.go", OldPath: "cached.go", Diff: "+cached", Insertions: 1},
		{NewPath: "a.go", OldPath: "a.go", Diff: "+first", Insertions: 1},
		{NewPath: "b.go", OldPath: "b.go", Diff: "+second", Insertions: 1},
		{NewPath: "bad.go", OldPath: "bad.go", Diff: "+failed", Insertions: 1},
	}
	fp := func(i int) string { return reviewItemFingerprint(session.ReviewModeRange, diffs[i]) }
	cached := model.LlmComment{Path: "cached.go", Content: "reused"}
	resume := &session.ResumeState{SessionID: "parent", Items: map[string]session.ResumeItem{
		fp(0): {Fingerprint: fp(0), FilePath: cached.Path, Comments: []model.LlmComment{cached}},
	}}
	filter := &filterRequestCaptureClient{response: consolidatorReply(`{"final_comments":[{"path":"a.go","content":"merged","category":"bug","severity":"high"}]}`)}
	client := consolidatorClient(func(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
		meta, ok := llm.RequestMetaFromContext(ctx)
		if !ok {
			return nil, fmt.Errorf("missing request identity")
		}
		if meta.TaskType == string(session.ReviewFilterTask) {
			return filter.CompletionsWithCtx(ctx, req)
		}
		switch meta.FilePath {
		case "a.go":
			return (&fakeCommentAndDoneClient{path: "a.go"}).CompletionsWithCtx(ctx, req)
		case "b.go":
			// A finding before the round limit still earns a completed checkpoint.
			return codeCommentResponse("b.go"), nil
		default:
			return nil, fmt.Errorf("failed group %s", meta.FilePath)
		}
	})
	collector := tool.NewCommentCollector()
	reg := tool.NewRegistry()
	reg.Register(&tool.CodeCommentProvider{Collector: collector})
	a := New(Args{
		RepoDir:    repo,
		From:       "main",
		To:         "feature",
		ReviewMode: session.ReviewModeRange,
		Resume:     resume,
		Model:      "test",
		Session: session.New(repo, "feature", "test", session.SessionOptions{
			ReviewMode:  session.ReviewModeRange,
			Operation:   session.OperationReview,
			ResumedFrom: resume.SessionID,
		}),
		LLMClient:         client,
		CommentCollector:  collector,
		CommentWorkerPool: NewCommentWorkerPool(2),
		Tools:             reg,
		MainToolDefs: []llm.ToolDef{
			{Type: "function", Function: llm.FunctionDef{Name: "code_comment"}},
			{Type: "function", Function: llm.FunctionDef{Name: "task_done"}},
		},
		Template: template.Template{
			MaxTokens: 100000, MaxToolRequestTimes: 2, MaxReviewRounds: 2,
			MainTask:         template.LlmConversation{Messages: []template.ChatMessage{{Role: "user", Content: "{{diffs}}"}}},
			ReviewFilterTask: &template.LlmConversation{Messages: []template.ChatMessage{{Role: "user", Content: "{{diff}}\n{{comments}}"}}},
		},
	})
	a.diffs = diffs
	seedParentManifest(t, a, fp(0))
	comments, err := a.dispatchSubtasks(context.Background())
	if err != nil || filter.calls != 1 || len(comments) != 2 || comments[0] != cached || comments[1].Content != "merged" {
		t.Fatalf("dispatch = %v, err = %v, filter calls = %d", comments, err, filter.calls)
	}
	prompt := filter.request.Messages[0].ExtractText()
	if strings.Contains(prompt, "cached.go") || !strings.Contains(prompt, "round2_same_file") || !strings.Contains(prompt, "b.go") {
		t.Fatalf("unexpected candidates: %s", prompt)
	}
	finishManifestFlow(t, a)
	state, err := session.LoadResumeState(repo, a.session.SessionID)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range [][]model.LlmComment{{cached}, comments[1:], nil} {
		item, ok := state.ReusableItem(fp(i))
		if !ok || !slices.Equal(item.Comments, want) {
			t.Errorf("file %d: reusable = %t, comments = %+v", i, ok, item.Comments)
		}
	}
	if _, ok := state.Item(fp(3)); ok {
		t.Error("failed file acquired a checkpoint")
	}
	file, err := session.SessionFilePath(repo, a.session.SessionID)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(file)
	if err != nil || strings.Count(string(data), `"type":"review_item_done"`) != 4 {
		t.Fatalf("expected two recovery and two final checkpoints, err = %v", err)
	}
}
