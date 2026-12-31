package agent

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/alibaba/open-code-review/internal/config/template"
	"github.com/alibaba/open-code-review/internal/model"
)

func TestGroupDiffs_FixedGroupsByKeySkipsLLM(t *testing.T) {
	diffs := []model.Diff{
		{NewPath: "a/one.go", Diff: "@@ -1 +1 @@\n-x\n+y\n"},
		{NewPath: "a/two.go", Diff: "@@ -1 +1 @@\n-x\n+y\n"},
		{NewPath: "b/three.go", Diff: "@@ -1 +1 @@\n-x\n+y\n"},
		{NewPath: "b/four.go", Diff: "@@ -1 +1 @@\n-x\n+y\n"},
	}
	cfgPath := filepath.Join(t.TempDir(), "fixed.json")
	content := `{
  "repo__pr@1234": [
    {"label": "Module A", "files": ["a/one.go", "a/two.go"]},
    {"label": "Module B", "files": ["b/three.go", "b/four.go"]}
  ]
}`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OCR_FIXED_GROUPS_FILE", cfgPath)
	t.Setenv("OCR_FIXED_GROUPS_KEY", "repo__pr@1234")

	client := &fakeGroupingClient{}
	tpl := template.Template{
		GroupingMinFiles: 2,
		GroupingTask: &template.LlmConversation{
			Messages: []template.ChatMessage{{Role: "user", Content: "{{file_list}}"}},
		},
	}

	res := groupDiffs(context.Background(), diffs, client, "test-model", tpl, 0, nil)
	if client.called {
		t.Fatalf("expected fixed groups to bypass LLM grouping call")
	}
	if len(res.groups) != 2 {
		t.Fatalf("expected 2 fixed groups, got %d", len(res.groups))
	}
	if res.groups[0].Label != "Module A" || len(res.groups[0].Diffs) != 2 {
		t.Fatalf("unexpected group 0: %+v", res.groups[0])
	}
	if res.groups[1].Label != "Module B" || len(res.groups[1].Diffs) != 2 {
		t.Fatalf("unexpected group 1: %+v", res.groups[1])
	}
}
