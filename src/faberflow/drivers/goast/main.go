// Command faberflow-goast parses Go source from stdin with go/parser and emits
// a JSON description of top-level declarations with byte-offset spans.
// All mutation happens on the Python side via span splicing + gofmt.
package main

import (
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/scanner"
	"go/token"
	"io"
	"os"
	"strconv"
	"strings"
)

type importSpec struct {
	Name  string `json:"name"`
	Path  string `json:"path"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

type importDecl struct {
	Start  int `json:"start"`
	End    int `json:"end"`
	Lparen int `json:"lparen"`
	Rparen int `json:"rparen"`
}

type decl struct {
	Kind       string   `json:"kind"`
	Name       string   `json:"name"`
	Recv       string   `json:"recv"`
	Start      int      `json:"start"`
	End        int      `json:"end"`
	NodeStart  int      `json:"node_start"`
	HeaderEnd  int      `json:"header_end"`
	Grouped    bool     `json:"grouped"`
	GroupStart int      `json:"group_start"`
	GroupEnd   int      `json:"group_end"`
	Exported   bool     `json:"exported"`
	CaseIDs    []string `json:"case_ids,omitempty"`
	Expected   string   `json:"expected,omitempty"`
}

func literalString(expr ast.Expr) string {
	lit, ok := expr.(*ast.BasicLit)
	if !ok || lit.Kind != token.STRING {
		return ""
	}
	value, _ := strconv.Unquote(lit.Value)
	return value
}

// Only certify the simple, directly checked Go idiom. Tables, helper-based
// assertions and more complex control flow require independent human judgment.
func directExpected(body *ast.BlockStmt) string {
	if body == nil || len(body.List) == 0 {
		return ""
	}
	guard, ok := body.List[len(body.List)-1].(*ast.IfStmt)
	if !ok || guard.Else != nil || len(guard.Body.List) != 1 {
		return ""
	}
	comparison, ok := guard.Cond.(*ast.BinaryExpr)
	if !ok || comparison.Op != token.NEQ {
		return ""
	}
	literal, ok := comparison.Y.(*ast.BasicLit)
	if !ok {
		return ""
	}
	stmt, ok := guard.Body.List[0].(*ast.ExprStmt)
	if !ok {
		return ""
	}
	call, ok := stmt.X.(*ast.CallExpr)
	if !ok {
		return ""
	}
	method, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return ""
	}
	switch method.Sel.Name {
	case "Error", "Errorf", "Fatal", "Fatalf":
		return literal.Value
	}
	return ""
}

func testCases(body *ast.BlockStmt, item *decl) {
	ast.Inspect(body, func(node ast.Node) bool {
		switch n := node.(type) {
		case *ast.CallExpr:
			method, ok := n.Fun.(*ast.SelectorExpr)
			if !ok || method.Sel.Name != "Run" || len(n.Args) != 2 {
				break
			}
			id := literalString(n.Args[0])
			if id == "" {
				break
			}
			item.CaseIDs = append(item.CaseIDs, id)
			if fn, ok := n.Args[1].(*ast.FuncLit); ok && len(body.List) == 1 {
				item.Expected = directExpected(fn.Body)
			}
		case *ast.KeyValueExpr:
			key, ok := n.Key.(*ast.Ident)
			if ok && (key.Name == "name" || key.Name == "Name") {
				if id := literalString(n.Value); id != "" {
					item.CaseIDs = append(item.CaseIDs, id)
				}
			}
		}
		return true
	})
}

type parseError struct {
	Line    int    `json:"line"`
	Column  int    `json:"column"`
	Message string `json:"message"`
}

type result struct {
	Package      string       `json:"package"`
	PackageStart int          `json:"package_start"`
	PackageEnd   int          `json:"package_end"`
	Imports      []importSpec `json:"imports"`
	ImportDecls  []importDecl `json:"import_decls"`
	Decls        []decl       `json:"decls"`
	Errors       []parseError `json:"errors"`
}

func recvName(expr ast.Expr) string {
	switch e := expr.(type) {
	case *ast.StarExpr:
		return recvName(e.X)
	case *ast.IndexExpr:
		return recvName(e.X)
	case *ast.IndexListExpr:
		return recvName(e.X)
	case *ast.Ident:
		return e.Name
	}
	return ""
}

func main() {
	src, err := io.ReadAll(os.Stdin)
	if err != nil {
		os.Exit(2)
	}
	filename := "input.go"
	if len(os.Args) > 1 {
		filename = os.Args[1]
	}
	fset := token.NewFileSet()
	file, perr := parser.ParseFile(fset, filename, src, parser.ParseComments|parser.AllErrors)
	off := func(p token.Pos) int { return fset.Position(p).Offset }
	res := result{Imports: []importSpec{}, ImportDecls: []importDecl{}, Decls: []decl{}, Errors: []parseError{}}

	if perr != nil {
		if list, ok := perr.(scanner.ErrorList); ok {
			for _, e := range list {
				res.Errors = append(res.Errors, parseError{e.Pos.Line, e.Pos.Column, e.Msg})
			}
		} else {
			res.Errors = append(res.Errors, parseError{0, 0, perr.Error()})
		}
	}
	if file == nil || file.Name == nil {
		_ = json.NewEncoder(os.Stdout).Encode(res)
		return
	}

	res.Package = file.Name.Name
	res.PackageStart = off(file.Package)
	if file.Doc != nil {
		res.PackageStart = off(file.Doc.Pos())
	}
	res.PackageEnd = off(file.Name.End())

	for _, d := range file.Decls {
		switch d := d.(type) {
		case *ast.FuncDecl:
			start := off(d.Pos())
			if d.Doc != nil {
				start = off(d.Doc.Pos())
			}
			item := decl{Kind: "func", Name: d.Name.Name, Start: start, End: off(d.End()), NodeStart: off(d.Pos()), Exported: d.Name.IsExported()}
			item.HeaderEnd = item.End
			if d.Body != nil {
				item.HeaderEnd = off(d.Body.Lbrace)
				if strings.HasPrefix(d.Name.Name, "Test") {
					testCases(d.Body, &item)
				}
			}
			if d.Recv != nil && len(d.Recv.List) > 0 {
				item.Kind = "method"
				item.Recv = recvName(d.Recv.List[0].Type)
			}
			res.Decls = append(res.Decls, item)
		case *ast.GenDecl:
			declStart := off(d.Pos())
			if d.Doc != nil {
				declStart = off(d.Doc.Pos())
			}
			grouped := d.Lparen.IsValid()
			if d.Tok == token.IMPORT {
				idecl := importDecl{Start: declStart, End: off(d.End()), Lparen: -1, Rparen: -1}
				if grouped {
					idecl.Lparen = off(d.Lparen)
					idecl.Rparen = off(d.Rparen)
				}
				res.ImportDecls = append(res.ImportDecls, idecl)
				for _, s := range d.Specs {
					is := s.(*ast.ImportSpec)
					name := ""
					if is.Name != nil {
						name = is.Name.Name
					}
					res.Imports = append(res.Imports, importSpec{name, strings.Trim(is.Path.Value, "\"`"), off(is.Pos()), off(is.End())})
				}
				continue
			}
			kind := strings.ToLower(d.Tok.String())
			for _, s := range d.Specs {
				specStart, specEnd := declStart, off(d.End())
				var names []*ast.Ident
				switch sp := s.(type) {
				case *ast.TypeSpec:
					names = []*ast.Ident{sp.Name}
					if grouped {
						specStart, specEnd = off(sp.Pos()), off(sp.End())
						if sp.Doc != nil {
							specStart = off(sp.Doc.Pos())
						}
					}
				case *ast.ValueSpec:
					names = sp.Names
					if grouped {
						specStart, specEnd = off(sp.Pos()), off(sp.End())
						if sp.Doc != nil {
							specStart = off(sp.Doc.Pos())
						}
					}
				}
				for _, n := range names {
					res.Decls = append(res.Decls, decl{
						Kind: kind, Name: n.Name, Start: specStart, End: specEnd, NodeStart: specStart,
						HeaderEnd: specEnd, Grouped: grouped, GroupStart: declStart, GroupEnd: off(d.End()),
						Exported: n.IsExported(),
					})
				}
			}
		}
	}
	_ = json.NewEncoder(os.Stdout).Encode(res)
}
