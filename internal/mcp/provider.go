// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package mcp

import (
	"context"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"

	"github.com/alibaba/open-code-review/internal/llm"
	"github.com/alibaba/open-code-review/internal/tool"
	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// Provider adapts a single MCP tool to the tool.Provider interface.
type Provider struct {
	toolName string
	client   *Client
	repoDir  string
}

func (p *Provider) Tool() tool.Tool {
	return tool.Dynamic(p.toolName)
}

func (p *Provider) Execute(ctx context.Context, args map[string]any) (string, error) {
	if strings.HasPrefix(p.toolName, "zvec_grep_") && p.repoDir != "" {
		patched := make(map[string]any, len(args)+1)
		maps.Copy(patched, args)
		absRepo, err := filepath.Abs(p.repoDir)
		if err != nil {
			absRepo = p.repoDir
		}
		root, _ := patched["root"].(string)
		root = strings.TrimSpace(root)
		// Always pin root to the reviewed repository unless the model passed a valid subpath inside it.
		keepSubpath := false
		if root != "" && filepath.IsAbs(root) {
			cleanRoot := filepath.Clean(root)
			if cleanRoot == absRepo || strings.HasPrefix(cleanRoot, absRepo+string(filepath.Separator)) {
				patched["root"] = cleanRoot
				keepSubpath = true
			}
		}
		if !keepSubpath {
			patched["root"] = absRepo
		}
		args = patched
	}
	return p.client.CallTool(ctx, p.toolName, args)
}

// RegisterAll registers tools from the MCP client into the tool registry.
// When allowedTools is non-empty, only tools whose names appear in the list are registered.
// Tools whose names conflict with built-in or already-registered tools are skipped with a warning.
func RegisterAll(reg *tool.Registry, c *Client, allowedTools []string) {
	RegisterAllWithRepoDir(reg, c, allowedTools, "")
}

// RegisterAllWithRepoDir registers tools from the MCP client into the tool registry
// and binds repoDir so workspace-scoped zvec-grep tools default their root argument.
func RegisterAllWithRepoDir(reg *tool.Registry, c *Client, allowedTools []string, repoDir string) {
	allowed := make(map[string]struct{}, len(allowedTools))
	for _, name := range allowedTools {
		allowed[name] = struct{}{}
	}
	filtering := len(allowed) > 0

	matched := make(map[string]struct{})
	for _, t := range c.Tools() {
		if filtering {
			if _, ok := allowed[t.Name]; !ok {
				continue
			}
			matched[t.Name] = struct{}{}
		}
		if tool.IsReserved(t.Name) {
			fmt.Fprintf(os.Stderr, "[ocr] WARNING: MCP server %q tool %q conflicts with built-in tool, skipping\n", c.Name(), t.Name)
			continue
		}
		if _, exists := reg.Get(t.Name); exists {
			fmt.Fprintf(os.Stderr, "[ocr] WARNING: MCP server %q tool %q conflicts with already-registered tool, skipping\n", c.Name(), t.Name)
			continue
		}
		reg.Register(&Provider{
			toolName: t.Name,
			client:   c,
			repoDir:  repoDir,
		})
	}

	for name := range allowed {
		if _, ok := matched[name]; !ok {
			fmt.Fprintf(os.Stderr, "[ocr] WARNING: MCP server %q allowed tool %q not found in server's tool list\n", c.Name(), name)
		}
	}
}

// ToToolDef converts an MCP tool definition to an llm.ToolDef.
func ToToolDef(t *mcp.Tool) llm.ToolDef {
	params := map[string]any{"type": "object"}

	switch schema := t.InputSchema.(type) {
	case map[string]any:
		maps.Copy(params, schema)
		if _, ok := params["type"]; !ok {
			params["type"] = "object"
		}
	case nil:
		// No schema — keep the default {"type": "object"}.
	default:
		fmt.Fprintf(os.Stderr, "[ocr] WARNING: MCP tool %q has unexpected InputSchema type %T, using empty object schema\n", t.Name, t.InputSchema)
	}

	desc := t.Description
	if strings.HasPrefix(t.Name, "zvec_grep_") {
		// Make root optional in the schema because Execute defaults it to repoDir.
		if reqRaw, ok := params["required"]; ok {
			switch req := reqRaw.(type) {
			case []any:
				filtered := make([]any, 0, len(req))
				for _, item := range req {
					if s, ok := item.(string); ok && s == "root" {
						continue
					}
					filtered = append(filtered, item)
				}
				params["required"] = filtered
			case []string:
				filtered := make([]string, 0, len(req))
				for _, s := range req {
					if s == "root" {
						continue
					}
					filtered = append(filtered, s)
				}
				params["required"] = filtered
			}
		}
		desc += " Note: 'root' is optional and defaults to the reviewed repository root."
	}

	return llm.ToolDef{
		Type: "function",
		Function: llm.FunctionDef{
			Name:        t.Name,
			Description: desc,
			Parameters:  params,
		},
	}
}

// CollectToolDefs gathers tool definitions from MCP clients, filtering out
// tools that conflict with built-in tools or were not successfully registered.
func CollectToolDefs(clients []*Client, reg *tool.Registry) []llm.ToolDef {
	var defs []llm.ToolDef
	seen := make(map[string]struct{})
	for _, c := range clients {
		for _, t := range c.Tools() {
			if tool.IsReserved(t.Name) {
				continue
			}
			registered, exists := reg.Get(t.Name)
			if !exists {
				continue
			}
			provider, ok := registered.(*Provider)
			if !ok || provider.client != c {
				continue
			}
			if _, dup := seen[t.Name]; dup {
				continue
			}
			seen[t.Name] = struct{}{}
			defs = append(defs, ToToolDef(t))
		}
	}
	return defs
}
