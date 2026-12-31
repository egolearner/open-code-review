// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package reviewtask

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/alibaba/open-code-review/internal/llm"
	"github.com/alibaba/open-code-review/internal/tool"
)

func TestInContextSweep(t *testing.T) {
	primary := codeCommentResponse("initial", "")
	primary.Choices[0].Message.ToolCalls = append(primary.ToolCalls(), taskDoneResponse().ToolCalls()...)
	client := &fakeClient{responses: []*llm.ChatResponse{
		fileReadToolCallResponse("first", "{}"),
		primary,
		fileReadToolCallResponse("allowed", "{}"),
		fileReadToolCallResponse("blocked", "{}"),
		codeCommentResponse("missed", ""),
		taskDoneResponse(),
	}}
	deps := newTestDeps(client)
	deps.Template.InContextSweep = true
	deps.Template.SweepMaxToolCalls = 1
	deps.CommentWorkerPool = NewCommentWorkerPool(1)
	deps.Tools.Register(&tool.CodeCommentProvider{Collector: deps.CommentCollector})
	deps.MainToolDefs = append(deps.MainToolDefs, llm.ToolDef{Type: "function", Function: llm.FunctionDef{Name: "code_comment"}})
	r := NewRunner(deps)
	ctx := WithGroupFiles(t.Context(), []string{"covered.go", "uncovered.go", "other.go"})
	ctx = WithReviewStage(ctx, "primary")
	msgs := []llm.Message{llm.NewTextMessage("user", "review")}
	done, stop, err := r.RunMainTask(ctx, msgs, "covered.go")
	if err != nil || !done || stop != StopNone || len(client.requests) != 6 {
		t.Fatalf("done=%v stop=%v err=%v requests=%d", done, stop, err, len(client.requests))
	}
	warm := client.requests[2]
	if warm.SessionID != client.requests[0].SessionID || client.sessionKeys[0] != client.sessionKeys[2] ||
		len(warm.Messages) < 4 || warm.Messages[2].ExtractText() != "package main\n" {
		t.Fatal("sweep lost the original conversation or file read")
	}
	prompt := warm.Messages[len(warm.Messages)-1].ExtractText()
	for _, want := range []string{"<review_files>", "uncovered.go", "other.go", "at most 1", "code_comment", "task_done"} {
		if !strings.Contains(prompt, want) {
			t.Errorf("missing %q in sweep prompt: %s", want, prompt)
		}
	}
	if strings.Contains(prompt, `"covered.go"`) {
		t.Errorf("primary worker had not drained: %s", prompt)
	}
	last := client.requests[4].Messages
	if !strings.HasPrefix(last[len(last)-1].ExtractText(), "Sweep tool budget reached.") || r.ToolCalls()["file_read"] != 2 {
		t.Fatalf("unexpected budget result: %s, calls=%v", last[len(last)-1].ExtractText(), r.ToolCalls())
	}
	got := r.CollectPendingComments()
	if len(got) != 2 || got[0].Stage != "primary" || got[1].Stage != "sweep" || r.isInSweepStage("covered.go") {
		t.Fatalf("sweep stages or cleanup incorrect: %+v", got)
	}
	raw, err := json.Marshal(got)
	if err != nil || strings.Contains(string(raw), "sweep") || strings.Contains(string(raw), "primary") {
		t.Fatalf("internal stages leaked: %s, err=%v", raw, err)
	}
}

func TestSweepGates(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
		rounds  int
		files   []string
	}{
		{"disabled", false, 1, []string{"a.go"}},
		{"scan", true, 1, nil},
		{"empty group", true, 1, []string{}},
		{"multiple rounds", true, 2, []string{"a.go"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := &fakeClient{responses: []*llm.ChatResponse{taskDoneResponse()}}
			deps := newTestDeps(client)
			deps.Template.InContextSweep = tc.enabled
			deps.Template.MaxReviewRounds = tc.rounds
			ctx := t.Context()
			if tc.files != nil {
				ctx = WithGroupFiles(ctx, tc.files)
			}
			done, stop, err := NewRunner(deps).RunMainTask(ctx, nil, "a.go")
			if err != nil || !done || stop != StopNone || len(client.requests) != 1 {
				t.Fatalf("done=%v stop=%v err=%v requests=%d", done, stop, err, len(client.requests))
			}
		})
	}
}

func TestSweepGraceRoundFinishes(t *testing.T) {
	client := &fakeClient{responses: []*llm.ChatResponse{fileReadToolCallResponse("read", "{}"), taskDoneResponse()}}
	deps := newTestDeps(client)
	deps.Template.InContextSweep = true
	deps.Template.MaxToolRequestTimes = 1
	ctx := WithGroupFiles(t.Context(), []string{"main.go"})
	done, stop, err := NewRunner(deps).RunMainTask(ctx, nil, "main.go")
	if !done || err != nil || stop != StopMaxRounds || len(client.requests) != 2 {
		t.Fatalf("done=%v stop=%v err=%v requests=%d", done, stop, err, len(client.requests))
	}
}

type sweepClient struct{}

func (sweepClient) CompletionsWithCtx(_ context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
	switch len(req.Messages) {
	case 1:
		return taskDoneResponse(), nil
	case 3, 5:
		return fileReadToolCallResponse("lookup", "{}"), nil
	case 7:
		if !strings.HasPrefix(req.Messages[6].ExtractText(), "Sweep tool budget reached.") {
			return nil, fmt.Errorf("missing budget warning")
		}
		return taskDoneResponse(), nil
	default:
		return nil, fmt.Errorf("unexpected turn")
	}
}

func TestConcurrentSweepBudgets(t *testing.T) {
	for _, limit := range []int{0, 1} {
		deps := newTestDeps(sweepClient{})
		deps.Template.InContextSweep = true
		deps.Template.SweepMaxToolCalls = limit
		r := NewRunner(deps)
		const groups = 12
		var wg sync.WaitGroup
		for i := range groups {
			wg.Go(func() {
				key := fmt.Sprintf("group-%d", i)
				ctx := WithGroupFiles(t.Context(), []string{key})
				for range 2 {
					done, stop, err := r.RunMainTask(ctx, []llm.Message{llm.NewTextMessage("user", "review")}, key)
					if !done || err != nil || stop != StopNone {
						t.Errorf("%s: done=%v stop=%v err=%v", key, done, stop, err)
					}
				}
			})
		}
		wg.Wait()
		if got := r.ToolCalls()["file_read"]; got != int64(limit*groups*2) || len(r.sweeps) != 0 {
			t.Fatalf("limit=%d reads=%d remaining=%d", limit, got, len(r.sweeps))
		}
	}
}
