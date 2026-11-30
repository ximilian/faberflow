// Command faberflow-ktast parses Kotlin source with the Kotlin compiler's own
// PSI parser and emits a JSON description of declarations with byte-offset
// spans. All mutation happens on the Python side by span splicing.
//
// Written in Java (not Kotlin) so the JDK alone builds it: no kotlinc needed.
//
// Protocol (one request per line on stdin, one JSON document per line on
// stdout, so the JVM start-up cost is paid once per driver):
//   request:  <base64 file path> TAB <base64 utf-8 source>
//   response: {"ok": true, ...} | {"ok": false, "error": "..."}
// Offsets are UTF-8 byte offsets, matching Python's `source.encode()`.
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import org.jetbrains.kotlin.cli.common.CLIConfigurationKeys;
import org.jetbrains.kotlin.cli.common.messages.MessageCollector;
import org.jetbrains.kotlin.cli.jvm.compiler.EnvironmentConfigFiles;
import org.jetbrains.kotlin.cli.jvm.compiler.KotlinCoreEnvironment;
import org.jetbrains.kotlin.com.intellij.openapi.util.Disposer;
import org.jetbrains.kotlin.com.intellij.psi.PsiComment;
import org.jetbrains.kotlin.com.intellij.psi.PsiElement;
import org.jetbrains.kotlin.com.intellij.psi.PsiErrorElement;
import org.jetbrains.kotlin.com.intellij.psi.PsiWhiteSpace;
import org.jetbrains.kotlin.com.intellij.psi.util.PsiTreeUtil;
import org.jetbrains.kotlin.config.CommonConfigurationKeys;
import org.jetbrains.kotlin.config.CompilerConfiguration;
import org.jetbrains.kotlin.kdoc.psi.api.KDoc;
import org.jetbrains.kotlin.lexer.KtTokens;
import org.jetbrains.kotlin.psi.KtAnnotationEntry;
import org.jetbrains.kotlin.psi.KtBlockExpression;
import org.jetbrains.kotlin.psi.KtCallExpression;
import org.jetbrains.kotlin.psi.KtClassBody;
import org.jetbrains.kotlin.psi.KtClassOrObject;
import org.jetbrains.kotlin.psi.KtDeclaration;
import org.jetbrains.kotlin.psi.KtExpression;
import org.jetbrains.kotlin.psi.KtFile;
import org.jetbrains.kotlin.psi.KtImportDirective;
import org.jetbrains.kotlin.psi.KtNamedFunction;
import org.jetbrains.kotlin.psi.KtPackageDirective;
import org.jetbrains.kotlin.psi.KtProperty;
import org.jetbrains.kotlin.psi.KtPsiFactory;
import org.jetbrains.kotlin.psi.KtStringTemplateExpression;
import org.jetbrains.kotlin.psi.KtConstantExpression;
import org.jetbrains.kotlin.psi.KtTypeAlias;
import org.jetbrains.kotlin.psi.KtValueArgument;

public final class KtAst {
    private final KtPsiFactory factory;
    private int[] byteOffsets = new int[0];

    private KtAst() {
        CompilerConfiguration config = new CompilerConfiguration();
        config.put(CommonConfigurationKeys.MODULE_NAME, "ktast");
        config.put(
            CLIConfigurationKeys.MESSAGE_COLLECTOR_KEY,
            MessageCollector.Companion.getNONE());
        KotlinCoreEnvironment env =
            KotlinCoreEnvironment.createForProduction(
                Disposer.newDisposable(),
                config,
                EnvironmentConfigFiles.JVM_CONFIG_FILES);
        factory = new KtPsiFactory(env.getProject(), false);
    }

    public static void main(String[] args) throws Exception {
        System.setProperty("idea.io.use.nio2", "true");
        PrintStream out =
            new PrintStream(System.out, false, StandardCharsets.UTF_8);
        // Anything the parser prints must not corrupt the protocol stream.
        System.setOut(System.err);
        KtAst ast = new KtAst();
        BufferedReader in =
            new BufferedReader(
                new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        while ((line = in.readLine()) != null) {
            String response;
            try {
                String[] parts = line.split("\t", -1);
                String path = decode(parts[0]);
                String source = decode(parts[1]);
                response = ast.describe(path, source);
            } catch (Throwable t) {
                response =
                    "{\"ok\":false,\"error\":" + quote(String.valueOf(t)) + "}";
            }
            out.print(response);
            out.print('\n');
            out.flush();
        }
    }

    private static String decode(String value) {
        return new String(Base64.getDecoder().decode(value), StandardCharsets.UTF_8);
    }

    private String describe(String path, String source) {
        // Normalise like Python's universal newlines would not: keep text as is.
        KtFile file = factory.createFile(path, source);
        computeByteOffsets(source);
        StringBuilder sb = new StringBuilder("{\"ok\":true");

        KtPackageDirective pkg = file.getPackageDirective();
        sb.append(",\"package\":");
        if (pkg != null && pkg.getPackageKeyword() != null) {
            sb.append("{\"name\":").append(quote(pkg.getQualifiedName()));
            span(sb, pkg);
            sb.append('}');
        } else {
            sb.append("null");
        }

        sb.append(",\"imports\":[");
        boolean first = true;
        for (KtImportDirective imp : file.getImportDirectives()) {
            if (!first) sb.append(',');
            first = false;
            String importPath =
                imp.getImportedFqName() == null
                    ? ""
                    : imp.getImportedFqName().asString();
            sb.append("{\"path\":").append(quote(importPath));
            sb.append(",\"alias\":")
                .append(quote(imp.getAliasName() == null ? "" : imp.getAliasName()));
            sb.append(",\"star\":").append(imp.isAllUnder());
            span(sb, imp);
            sb.append('}');
        }
        sb.append(']');

        sb.append(",\"decls\":[");
        List<String> decls = new ArrayList<>();
        for (KtDeclaration decl : file.getDeclarations()) {
            collect(decl, "", decls);
        }
        sb.append(String.join(",", decls)).append(']');

        sb.append(",\"errors\":[");
        first = true;
        for (PsiErrorElement err :
            PsiTreeUtil.findChildrenOfType(file, PsiErrorElement.class)) {
            if (!first) sb.append(',');
            first = false;
            int offset = err.getTextRange().getStartOffset();
            int[] lc = lineColumn(source, offset);
            sb.append("{\"line\":").append(lc[0]);
            sb.append(",\"column\":").append(lc[1]);
            sb.append(",\"message\":").append(quote(err.getErrorDescription()));
            sb.append('}');
        }
        sb.append("]}");
        return sb.toString();
    }

    private void collect(KtDeclaration decl, String parent, List<String> out) {
        String kind;
        if (decl instanceof KtNamedFunction) {
            kind = "fun";
        } else if (decl instanceof KtProperty) {
            kind = "property";
        } else if (decl instanceof KtTypeAlias) {
            kind = "typealias";
        } else if (decl instanceof KtClassOrObject) {
            KtClassOrObject c = (KtClassOrObject) decl;
            kind = classKind(c);
        } else {
            // init blocks, secondary constructors, destructuring: not units
            return;
        }
        String name = decl.getName();
        if (name == null) {
            name = "Companion".equals(kind) ? "Companion" : "";
        }
        if ("companion".equals(kind) && (decl.getName() == null)) {
            name = "Companion";
        }
        if (name.isEmpty()) {
            return;
        }

        StringBuilder sb = new StringBuilder("{");
        sb.append("\"kind\":").append(quote(kind));
        sb.append(",\"name\":").append(quote(name));
        sb.append(",\"parent\":").append(quote(parent));
        int start = decl.getTextRange().getStartOffset();
        int end = decl.getTextRange().getEndOffset();
        int nodeStart = nodeStart(decl);
        sb.append(",\"start\":").append(b(start));
        sb.append(",\"end\":").append(b(end));
        sb.append(",\"node_start\":").append(b(nodeStart));
        sb.append(",\"header_end\":").append(b(headerEnd(decl)));
        sb.append(",\"public\":").append(isPublic(decl));
        sb.append(",\"private\":")
            .append(decl.hasModifier(KtTokens.PRIVATE_KEYWORD));
        sb.append(",\"abstract\":").append(isAbstract(decl));

        int bodyStart = -1;
        String body = "none";
        if (decl instanceof KtNamedFunction) {
            KtNamedFunction fn = (KtNamedFunction) decl;
            KtExpression be = fn.getBodyExpression();
            if (be != null) {
                body = fn.hasBlockBody() ? "block" : "expression";
                bodyStart = fn.hasBlockBody()
                    ? be.getTextRange().getStartOffset()
                    : fn.getEqualsToken().getTextRange().getStartOffset();
                sb.append(",\"body_start\":").append(b(bodyStart));
                sb.append(",\"body_end\":").append(b(be.getTextRange().getEndOffset()));
                sb.append(",\"body_text\":").append(quote(body(fn, be)));
            }
        }
        sb.append(",\"body\":").append(quote(body));

        if (decl instanceof KtClassOrObject) {
            KtClassBody cb = ((KtClassOrObject) decl).getBody();
            if (cb != null) {
                PsiElement rbrace = cb.getRBrace();
                PsiElement lbrace = cb.getLBrace();
                if (lbrace != null && rbrace != null) {
                    sb.append(",\"class_open\":")
                        .append(b(lbrace.getTextRange().getStartOffset()));
                    sb.append(",\"class_close\":")
                        .append(b(rbrace.getTextRange().getStartOffset()));
                }
            }
        }

        sb.append(",\"annotations\":[");
        boolean first = true;
        for (KtAnnotationEntry a : decl.getAnnotationEntries()) {
            if (!first) sb.append(',');
            first = false;
            sb.append("{\"name\":")
                .append(quote(a.getShortName() == null ? "" : a.getShortName().asString()));
            sb.append(",\"args\":[");
            boolean firstArg = true;
            for (org.jetbrains.kotlin.psi.ValueArgument arg : a.getValueArguments()) {
                if (!firstArg) sb.append(',');
                firstArg = false;
                String literal = literal(arg.getArgumentExpression());
                sb.append(literal == null ? "null" : quote(literal));
            }
            sb.append("]}");
        }
        sb.append(']');

        if (decl instanceof KtNamedFunction) {
            String expected = expectedLiteral((KtNamedFunction) decl);
            if (expected != null) {
                sb.append(",\"expected\":").append(quote(expected));
            }
        }
        sb.append('}');
        out.add(sb.toString());

        if (decl instanceof KtClassOrObject) {
            KtClassOrObject c = (KtClassOrObject) decl;
            String qualified = parent.isEmpty() ? name : parent + "." + name;
            for (KtDeclaration member : c.getDeclarations()) {
                collect(member, qualified, out);
            }
        }
    }

    private static String classKind(KtClassOrObject c) {
        if (c instanceof org.jetbrains.kotlin.psi.KtObjectDeclaration) {
            return ((org.jetbrains.kotlin.psi.KtObjectDeclaration) c).isCompanion()
                ? "companion"
                : "object";
        }
        org.jetbrains.kotlin.psi.KtClass k = (org.jetbrains.kotlin.psi.KtClass) c;
        if (k.isInterface()) return "interface";
        if (k.isEnum()) return "enum";
        if (k.isAnnotation()) return "annotation";
        return "class";
    }

    private static boolean isPublic(KtDeclaration decl) {
        return !(decl.hasModifier(KtTokens.PRIVATE_KEYWORD)
            || decl.hasModifier(KtTokens.PROTECTED_KEYWORD)
            || decl.hasModifier(KtTokens.INTERNAL_KEYWORD));
    }

    private static boolean isAbstract(KtDeclaration decl) {
        return decl.hasModifier(KtTokens.ABSTRACT_KEYWORD);
    }

    // First token that is not part of the leading KDoc or a comment: the
    // declaration proper (its modifiers and annotations included).
    private int nodeStart(KtDeclaration decl) {
        for (PsiElement child = decl.getFirstChild();
            child != null;
            child = child.getNextSibling()) {
            if (child instanceof KDoc
                || child instanceof PsiWhiteSpace
                || child instanceof PsiComment) {
                continue;
            }
            return child.getTextRange().getStartOffset();
        }
        return decl.getTextRange().getStartOffset();
    }

    // Offset where the signature ends and the implementation starts.
    private int headerEnd(KtDeclaration decl) {
        int end = decl.getTextRange().getEndOffset();
        if (decl instanceof KtNamedFunction) {
            KtNamedFunction fn = (KtNamedFunction) decl;
            KtExpression be = fn.getBodyExpression();
            if (be == null) return end;
            return fn.hasBlockBody()
                ? be.getTextRange().getStartOffset()
                : fn.getEqualsToken().getTextRange().getStartOffset();
        }
        if (decl instanceof KtProperty) {
            KtProperty p = (KtProperty) decl;
            int cut = end;
            if (p.getEqualsToken() != null) {
                cut = Math.min(cut, p.getEqualsToken().getTextRange().getStartOffset());
            }
            if (p.getDelegate() != null) {
                cut = Math.min(cut, p.getDelegate().getTextRange().getStartOffset());
            }
            for (org.jetbrains.kotlin.psi.KtPropertyAccessor acc : p.getAccessors()) {
                cut = Math.min(cut, acc.getTextRange().getStartOffset());
            }
            return cut;
        }
        if (decl instanceof KtClassOrObject) {
            KtClassBody cb = ((KtClassOrObject) decl).getBody();
            return cb == null ? end : cb.getTextRange().getStartOffset();
        }
        return end;
    }

    // Text of a function body with whitespace removed, for stub checks.
    private static String body(KtNamedFunction fn, KtExpression be) {
        String text = be.getText();
        if (fn.hasBlockBody()
            && be instanceof KtBlockExpression
            && text.length() >= 2
            && text.endsWith("}")) {
            text = text.substring(1, text.length() - 1);
        }
        return text.trim();
    }

    private static String literal(KtExpression expr) {
        if (expr instanceof KtStringTemplateExpression) {
            KtStringTemplateExpression s = (KtStringTemplateExpression) expr;
            // Templates (`$x`) are not literals.
            if (s.hasInterpolation()) return null;
            StringBuilder sb = new StringBuilder();
            for (PsiElement e = s.getFirstChild(); e != null; e = e.getNextSibling()) {
                String t = e.getText();
                if (e.getNode().getElementType() == KtTokens.OPEN_QUOTE
                    || e.getNode().getElementType() == KtTokens.CLOSING_QUOTE) {
                    continue;
                }
                sb.append(t);
            }
            return sb.toString();
        }
        if (expr instanceof KtConstantExpression) {
            return expr.getText();
        }
        return null;
    }

    // `assertEquals(<literal>, ...)` as the only assertion of a test.
    private static String expectedLiteral(KtNamedFunction fn) {
        KtExpression be = fn.getBodyExpression();
        if (be == null) return null;
        List<KtCallExpression> assertions = new ArrayList<>();
        for (KtCallExpression call :
            PsiTreeUtil.findChildrenOfType(be, KtCallExpression.class)) {
            String callee = call.getCalleeExpression() == null
                ? ""
                : call.getCalleeExpression().getText();
            if (callee.startsWith("assert") || callee.equals("check")
                || callee.equals("require") || callee.equals("fail")) {
                assertions.add(call);
            }
        }
        if (assertions.size() != 1) return null;
        KtCallExpression call = assertions.get(0);
        if (!"assertEquals".equals(call.getCalleeExpression().getText())) return null;
        List<KtValueArgument> args = new ArrayList<>(call.getValueArguments());
        if (args.size() < 2) return null;
        // The assertion must be a direct statement of the test body.
        if (call.getParent() == null
            || !(call.getParent().getParent() == be
                || call.getParent() == be)) {
            return null;
        }
        return literal(args.get(0).getArgumentExpression());
    }

    private void span(StringBuilder sb, PsiElement e) {
        sb.append(",\"start\":").append(b(e.getTextRange().getStartOffset()));
        sb.append(",\"end\":").append(b(e.getTextRange().getEndOffset()));
    }

    private int b(int charOffset) {
        if (charOffset < 0) return -1;
        return byteOffsets[Math.min(charOffset, byteOffsets.length - 1)];
    }

    private void computeByteOffsets(String s) {
        byteOffsets = new int[s.length() + 1];
        int bytes = 0;
        for (int i = 0; i < s.length(); i++) {
            byteOffsets[i] = bytes;
            char c = s.charAt(i);
            if (c < 0x80) {
                bytes += 1;
            } else if (c < 0x800) {
                bytes += 2;
            } else if (Character.isHighSurrogate(c) && i + 1 < s.length()) {
                bytes += 4;
                byteOffsets[++i] = bytes;
            } else {
                bytes += 3;
            }
        }
        byteOffsets[s.length()] = bytes;
    }

    private static int[] lineColumn(String s, int offset) {
        int line = 1;
        int col = 1;
        for (int i = 0; i < Math.min(offset, s.length()); i++) {
            if (s.charAt(i) == '\n') {
                line++;
                col = 1;
            } else {
                col++;
            }
        }
        return new int[] {line, col};
    }

    private static String quote(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.append('"').toString();
    }
}
