#!/usr/bin/env python3
"""
Generate CFFI bindings from llama.cpp header files.

This script reads the llama.h header file and generates Python CFFI bindings
automatically. It parses the C declarations and creates a _cffi_bindings.py
file that can be used to interface with the llama.cpp shared library.
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.resolve()


def find_header_files(vendor_path: Path) -> dict:
    """Find relevant header files in the vendor directory."""
    headers = {}

    include_path = vendor_path / "include"
    if include_path.exists():
        llama_h = include_path / "llama.h"
        if llama_h.exists():
            headers["llama.h"] = llama_h

    llama_h_root = vendor_path / "llama.h"
    if llama_h_root.exists() and "llama.h" not in headers:
        headers["llama.h"] = llama_h_root

    ggml_h = vendor_path / "ggml" / "include" / "ggml.h"
    if ggml_h.exists():
        headers["ggml.h"] = ggml_h

    ggml_cpu_h = vendor_path / "ggml" / "include" / "ggml-cpu.h"
    if ggml_cpu_h.exists():
        headers["ggml-cpu.h"] = ggml_cpu_h

    ggml_opt_h = vendor_path / "ggml" / "include" / "ggml-opt.h"
    if ggml_opt_h.exists():
        headers["ggml-opt.h"] = ggml_opt_h

    for name in ("ggml-backend.h", "ggml-rpc.h"):
        path = vendor_path / "ggml" / "include" / name
        if path.exists():
            headers[name] = path

    mtmd_dir = vendor_path / "tools" / "mtmd"
    for name in ("mtmd.h", "mtmd-helper.h"):
        path = mtmd_dir / name
        if path.exists():
            headers[name] = path

    return headers


def preprocess_header(content: str) -> str:
    """
    Preprocess the header content to make it CFFI-compatible.

    This removes compiler-specific attributes, macros, and other
    elements that CFFI cannot parse directly.
    """
    # C joins continued physical lines before interpreting directives/comments.
    content = re.sub(r'\\\r?\n', '', content)
    content = re.sub(r'#include\s*[<"][^>"]+[>"]', '', content)

    def _unwrap_deprecated_macros(text: str) -> str:
        """Rewrite DEPRECATED(<decl>, <hint>) to just <decl>.

        llama.h uses two styles:
        - LLAMA_API DEPRECATED(ret_t fn(args), "hint");
        - DEPRECATED(LLAMA_API ret_t fn(args), "hint");

        For CFFI we want the raw declaration, without the deprecation wrapper.
        """

        needle = "DEPRECATED("
        i = 0
        out: list[str] = []

        while True:
            j = text.find(needle, i)
            if j < 0:
                out.append(text[i:])
                break

            out.append(text[i:j])
            k = j + len(needle)

            depth = 1
            start_args = k
            while k < len(text) and depth > 0:
                ch = text[k]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                k += 1

            if depth != 0:
                # Unbalanced; give up safely.
                out.append(text[j:])
                break

            end_args = k - 1  # index of matching ')'
            args = text[start_args:end_args]

            # Split into first arg + rest by comma at depth 0.
            arg0_end = None
            paren_depth = 0
            for idx, ch in enumerate(args):
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if paren_depth > 0:
                        paren_depth -= 1
                elif ch == "," and paren_depth == 0:
                    arg0_end = idx
                    break

            if arg0_end is None:
                # No comma; keep original call.
                out.append(text[j:k])
            else:
                decl = args[:arg0_end].strip()
                out.append(decl)

            i = k

        return "".join(out)

    content = re.sub(r'#\s*if.*?#\s*endif', '', content, flags=re.DOTALL)
    content = re.sub(r'#\s*ifdef.*?#\s*endif', '', content, flags=re.DOTALL)
    content = re.sub(r'#\s*ifndef.*?#\s*endif', '', content, flags=re.DOTALL)
    content = re.sub(r'#\s*define\s+\w+\s*\n', '', content)
    content = re.sub(r'#\s*define\s+\w+\([^)]*\)[^\n]*\n', '', content)
    content = re.sub(r'#\s*undef\s+\w+', '', content)
    content = re.sub(r'#\s*pragma[^\n]*\n', '', content)
    content = re.sub(r'#\s*error[^\n]*\n', '', content)
    content = re.sub(r'#\s*warning[^\n]*\n', '', content)

    content = re.sub(r'LLAMA_API\s+', '', content)
    content = re.sub(r'MTMD_API\s+', '', content)
    content = re.sub(r'GGML_API\s+', '', content)
    content = re.sub(r'GGML_BACKEND_API\s+', '', content)
    content = re.sub(r'__attribute__\s*\(\([^)]*\)\)', '', content)
    content = re.sub(r'__declspec\s*\([^)]*\)', '', content)
    content = re.sub(r'GGML_CALL\s*', '', content)
    content = re.sub(r'GGML_RESTRICT\s*', '', content)
    content = re.sub(r'LLAMA_DEPRECATED\s*', '', content)
    content = re.sub(r'GGML_DEPRECATED\s*', '', content)

    content = _unwrap_deprecated_macros(content)

    # Keep ggml referenced types intact where possible; missing enums/typedefs are
    # resolved from the vendored ggml headers during generation.

    content = re.sub(r'\bextern\s+"C"\s*\{', '', content)
    content = re.sub(r'\}\s*//\s*extern\s+"C"', '', content)

    content = re.sub(r'//[^\n]*\n', '\n', content)
    content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)

    # Numeric/object-like defines can precede a function with no intervening
    # semicolon. Do not let a directive become part of its return type when
    # extract_functions scans top-level C declarations.
    content = re.sub(r'^[ \t]*#[^\n]*(?:\n|$)', '\n', content, flags=re.MULTILINE)

    content = re.sub(r'\n\s*\n\s*\n+', '\n\n', content)

    return content


def extract_enums(content: str, constants: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract enum definitions from header content."""
    enums: list[str] = []
    known_names: set[str] = set()

    enum_pattern = r'enum\s+(\w+)\s*\{([^}]+)\}'

    for match in re.finditer(enum_pattern, content):
        enum_name = match.group(1)
        enum_body = match.group(2)

        enum_def = f"enum {enum_name} {{\n"

        members: list[str] = []
        for line in re.sub(r'//[^\n]*', '', enum_body).split(','):
            line = line.strip()
            if line and not line.startswith('//'):
                line = re.sub(r'//.*$', '', line).strip()
                if line:
                    # Normalize to a single enumerator per line.
                    # Keep a trailing comma (or add one) to ensure valid C syntax.
                    had_trailing_comma = line.rstrip().endswith(',')
                    if had_trailing_comma:
                        line = line.rstrip().rstrip(',').rstrip()

                    # CFFI evaluates integer expressions and enum aliases. Resolve
                    # numeric header macros; never silently renumber an initializer.
                    m_init = re.match(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<rhs>[^,}]+)", line)
                    if m_init:
                        rhs = m_init.group("rhs").strip()
                        rhs = re.sub(r'\b[A-Za-z_][A-Za-z0-9_]*\b',
                                     lambda match: (constants or {}).get(match[0], match[0]), rhs)
                        unknown = set(re.findall(r'\b[A-Za-z_]\w*\b', rhs)) - known_names
                        if unknown:
                            raise ValueError('Unresolved enum initializer: ' + ', '.join(sorted(unknown)))
                        line = f"{m_init.group('name')} = {rhs}"
                    name = re.match(r'[A-Za-z_]\w*', line)
                    if name:
                        known_names.add(name[0])
                    # Always emit a comma; it's valid even on the last entry.
                    if not line.endswith(','):
                        line = line + ','
                    members.append(f"    {line}")

        enum_def += '\n'.join(members)
        enum_def += "\n};"
        enums.append(enum_def)

    return enums


def extract_enums_map(content: str, constants: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Extract enum definitions keyed by enum name."""
    out: dict[str, str] = {}
    for enum_def in extract_enums(content, constants):
        m = re.match(r"^enum\s+([A-Za-z_][A-Za-z0-9_]*)\b", enum_def.strip())
        if m:
            out[m.group(1)] = enum_def
    return out


def extract_named_struct_decls_map(content: str) -> Dict[str, str]:
    """Extract `struct name { ... };` declarations keyed by name."""
    out: dict[str, str] = {}
    for struct_def in extract_named_struct_decls(content):
        m = re.match(r"^struct\s+([A-Za-z_][A-Za-z0-9_]*)\b", struct_def.strip())
        if m:
            out[m.group(1)] = struct_def
    return out


def extract_structs(content: str) -> List[str]:
    """Extract struct definitions from header content."""
    structs: List[str] = []

    i = 0
    needle = "typedef struct"
    while True:
        start = content.find(needle, i)
        if start < 0:
            break

        brace_open = content.find("{", start)
        if brace_open < 0:
            break

        depth = 0
        j = brace_open
        while j < len(content):
            ch = content[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1

        if j >= len(content):
            break

        brace_close = j
        semi = content.find(";", brace_close)
        if semi < 0:
            break

        after = content[brace_close + 1 : semi]
        m_name = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*$", after.strip())
        if not m_name:
            i = semi + 1
            continue
        struct_name = m_name.group(1)

        struct_body = content[brace_open + 1 : brace_close]
        struct_def = f"typedef struct {struct_name} {{\n"
        for line in struct_body.split("\n"):
            line = line.strip()
            if line and not line.startswith("//"):
                line = re.sub(r"//.*$", "", line).strip()
                if line:
                    struct_def += f"    {line}\n"
        struct_def += f"}} {struct_name};"
        structs.append(struct_def)

        i = semi + 1

    return structs


def extract_named_struct_decls(content: str) -> List[str]:
    """Extract `struct name { ... };` declarations from header content."""
    structs: List[str] = []

    for m in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", content):
        struct_name = m.group(1)
        brace_open = content.find("{", m.start())
        if brace_open < 0:
            continue

        depth = 0
        j = brace_open
        while j < len(content):
            ch = content[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1

        if j >= len(content):
            continue

        brace_close = j
        tail = content[brace_close : brace_close + 4]
        if ";" not in tail:
            # require closing '};' right after the block (allow whitespace/newlines)
            post = content[brace_close : brace_close + 50]
            if not re.match(r"\}\s*;", post):
                continue

        struct_body = content[brace_open + 1 : brace_close]
        struct_def = f"struct {struct_name} {{\n"
        for line in struct_body.split("\n"):
            line = line.strip()
            if line and not line.startswith("//"):
                line = re.sub(r"//.*$", "", line).strip()
                if line:
                    struct_def += f"    {line}\n"
        struct_def += "};"
        structs.append(struct_def)

    return structs


def extract_typedefs(content: str) -> List[str]:
    """Extract non-struct typedef statements from header content."""
    typedefs: List[str] = []

    # Include typedefs that reference structs (e.g. `typedef struct foo * foo_t;` or
    # `typedef struct foo (*cb_t)(...);`) but exclude typedefs that contain an inline
    # struct body (`{ ... }`), which are handled elsewhere.
    typedef_pattern = r"^\s*typedef\s+[^;{]+;\s*$"
    for match in re.finditer(typedef_pattern, content, re.MULTILINE):
        typedefs.append(match.group(0).strip())

    return typedefs


def _typedef_name(typedef_stmt: str) -> Optional[str]:
    """Best-effort extraction of the declared typedef name."""
    s = typedef_stmt.strip()

    # Function pointer typedefs: `typedef <ret> (*name)(<args>);`
    m_fp = re.match(
        r"^typedef\s+.+?\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\([^;]*\)\s*;\s*$",
        s,
    )
    if m_fp:
        return m_fp.group(1)

    # Regular typedefs: `typedef <type> name;`
    m = re.match(r"^typedef\s+.+?\b([A-Za-z_][A-Za-z0-9_]*)\s*;\s*$", s)
    if m:
        return m.group(1)

    return None


def extract_functions(content: str) -> List[str]:
    """Extract top-level function declarations from preprocessed C content."""
    functions: list[str] = []
    statement_start = 0
    paren_depth = 0
    brace_depth = 0

    for index, char in enumerate(content):
        if char == "(":
            paren_depth += 1
        elif char == ")":
            paren_depth = max(0, paren_depth - 1)
        elif char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth = max(0, brace_depth - 1)
        elif char == ";" and paren_depth == 0 and brace_depth == 0:
            statement = content[statement_start : index + 1].strip()
            statement_start = index + 1
            if not statement or statement.startswith("typedef "):
                continue
            if "(" not in statement or ")" not in statement:
                continue
            if "{" in statement or "}" in statement:
                continue

            # The C++-only memory-usage declaration is intentionally not part
            # of the ABI surface generated for CFFI.
            if "std::" in statement or "::" in statement:
                continue
            functions.append(statement)

    return functions


def generate_cdef(headers: dict) -> str:
    """
    Generate CFFI cdef string from header files.

    This is a simplified parser - for production use, consider using
    pycparser or a more robust C parser.
    """
    cdef_parts = []
    constants = {}
    ambiguous = set()
    for path in headers.values():
        if path is None or not Path(path).is_file():
            continue
        raw = Path(path).read_text(encoding='utf-8')
        for name, value in re.findall(
                r'^\s*#define\s+([A-Za-z_]\w*)\s+([-+]?(?:0x[0-9A-Fa-f]+|\d+))\s*(?://[^\n]*)?$',
                raw, re.MULTILINE):
            if name in ambiguous:
                continue
            if name in constants and constants[name] != value:
                # Unrelated platform macros can differ across #if branches.
                # Leave them unresolved; using one in an enum must fail closed.
                constants.pop(name)
                ambiguous.add(name)
                continue
            constants[name] = value

    prelude_typedef_names = {
        "llama_pos",
        "llama_token",
        "llama_seq_id",
        "llama_memory_t",
        "ggml_threadpool_t",
        "ggml_backend_dev_t",
        "ggml_backend_buffer_type_t",
        "ggml_backend_sched_eval_callback",
        "ggml_abort_callback",
        "ggml_log_callback",
        "ggml_opt_dataset_t",
        "ggml_opt_result_t",
        "ggml_opt_epoch_callback",
    }

    cdef_parts.append("""
// Basic types
typedef int32_t llama_pos;
typedef int32_t llama_token;
typedef int32_t llama_seq_id;

// Opaque structs
typedef struct llama_model llama_model;
typedef struct llama_vocab llama_vocab;
typedef struct llama_context llama_context;
typedef struct llama_sampler llama_sampler;

// Opaque handles
struct llama_memory_i;
typedef struct llama_memory_i * llama_memory_t;

// Opaque ggml types referenced by the llama public API
struct ggml_tensor;
typedef void * ggml_threadpool_t;
typedef void * ggml_backend_dev_t;
typedef void * ggml_backend_t;
typedef void * ggml_backend_reg_t;
typedef void * ggml_backend_buffer_type_t;
enum ggml_log_level {
    GGML_LOG_LEVEL_NONE = 0,
    GGML_LOG_LEVEL_DEBUG = 1,
    GGML_LOG_LEVEL_INFO = 2,
    GGML_LOG_LEVEL_WARN = 3,
    GGML_LOG_LEVEL_ERROR = 4,
    GGML_LOG_LEVEL_CONT = 5,
};
typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * tensor, bool ask, void * user_data);
typedef bool (*ggml_abort_callback)(void * data);
typedef void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data);
typedef void * ggml_opt_dataset_t;
typedef void * ggml_opt_result_t;
typedef void * ggml_opt_epoch_callback;
""")

    if "llama.h" in headers:
        with open(headers["llama.h"], encoding="utf-8", errors="ignore") as f:
            content = preprocess_header(f.read())

        # Discover ggml-related enums/typedefs referenced by llama.h but defined elsewhere.
        used_enum_names = set(re.findall(r"\benum\s+([A-Za-z_][A-Za-z0-9_]*)\b", content))
        defined_enum_names = set(re.findall(r"\benum\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", content))
        missing_enum_names = used_enum_names - defined_enum_names

        needed_tokens = set(re.findall(r"\bggml_[A-Za-z0-9_]+\b", content))

        typedefs = extract_typedefs(content)
        if typedefs:
            seen_typedef_names: set[str] = set()
            filtered_typedefs: list[str] = []
            for td in typedefs:
                name = _typedef_name(td)
                if name is None:
                    filtered_typedefs.append(td)
                    continue

                if name in prelude_typedef_names:
                    continue

                if name in seen_typedef_names:
                    continue
                seen_typedef_names.add(name)
                filtered_typedefs.append(td)

            if filtered_typedefs:
                cdef_parts.append("\n".join(filtered_typedefs))

        # Pull in missing enum definitions (e.g. ggml_type) from vendored ggml headers.
        if missing_enum_names:
            extra_enum_defs: list[str] = []
            for header_name, header_path in headers.items():
                if header_name == "llama.h":
                    continue
                if header_path is None or not Path(header_path).exists():
                    continue
                with open(header_path, encoding="utf-8", errors="ignore") as f:
                    h_content = preprocess_header(f.read())
                enums_map = extract_enums_map(h_content, constants)
                for enum_name in sorted(missing_enum_names):
                    enum_def = enums_map.get(enum_name)
                    if enum_def and enum_def not in extra_enum_defs:
                        extra_enum_defs.append(enum_def)

            if extra_enum_defs:
                cdef_parts.append("\n\n".join(extra_enum_defs))

        # Pull in ggml typedefs used by llama.h (most are already in the prelude).
        defined_typedef_names = set(prelude_typedef_names)
        defined_typedef_names.update({n for n in map(_typedef_name, typedefs) if n})

        extra_typedefs: list[str] = []
        extra_struct_names: set[str] = set()

        for header_name, header_path in headers.items():
            if header_name == "llama.h":
                continue
            if header_path is None or not Path(header_path).exists():
                continue
            with open(header_path, encoding="utf-8", errors="ignore") as f:
                h_content = preprocess_header(f.read())

            for td in extract_typedefs(h_content):
                name = _typedef_name(td)
                if not name:
                    continue
                if name in defined_typedef_names:
                    continue
                if name not in needed_tokens:
                    continue
                if td not in extra_typedefs:
                    extra_typedefs.append(td)
                    for sm in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\b", td):
                        extra_struct_names.add(sm.group(1))

        # Add dependent struct definitions for extracted typedefs (best-effort).
        if extra_struct_names:
            extra_struct_defs: list[str] = []
            for header_name, header_path in headers.items():
                if header_name == "llama.h":
                    continue
                if header_path is None or not Path(header_path).exists():
                    continue
                with open(header_path, encoding="utf-8", errors="ignore") as f:
                    h_content = preprocess_header(f.read())
                structs_map = extract_named_struct_decls_map(h_content)
                for struct_name in sorted(extra_struct_names):
                    struct_def = structs_map.get(struct_name)
                    if struct_def and struct_def not in extra_struct_defs:
                        extra_struct_defs.append(struct_def)
            if extra_struct_defs:
                cdef_parts.append("\n\n".join(extra_struct_defs))

        if extra_typedefs:
            cdef_parts.append("\n".join(extra_typedefs))

        enums = extract_enums(content, constants)
        if enums:
            cdef_parts.append("\n\n".join(enums))

        structs = extract_structs(content)
        if structs:
            cdef_parts.append("\n\n".join(structs))

        named_structs = extract_named_struct_decls(content)
        if named_structs:
            cdef_parts.append("\n\n".join(named_structs))

        functions = extract_functions(content)
        if functions:
            cdef_parts.append("\n".join(functions))

    # mtmd is a separate upstream shared library, but its public declarations
    # are part of the same ABI contract.  They are intentionally parsed from
    # the exact bundled headers instead of being copied into this generator.
    for header_name in ("mtmd.h", "mtmd-helper.h"):
        header_path = headers.get(header_name)
        if header_path is None:
            continue
        with open(header_path, encoding="utf-8", errors="ignore") as f:
            content = preprocess_header(f.read())

        typedefs = extract_typedefs(content)
        if typedefs:
            seen_typedef_names: set[str] = set()
            filtered_typedefs: list[str] = []
            for td in typedefs:
                name = _typedef_name(td)
                if name and name in prelude_typedef_names:
                    continue
                if name and name in seen_typedef_names:
                    continue
                if name:
                    seen_typedef_names.add(name)
                filtered_typedefs.append(td)
            if filtered_typedefs:
                cdef_parts.append("\n".join(filtered_typedefs))

        enums = extract_enums(content, constants)
        if enums:
            cdef_parts.append("\n\n".join(enums))

        structs = extract_structs(content)
        if structs:
            cdef_parts.append("\n\n".join(structs))

        named_structs = extract_named_struct_decls(content)
        if named_structs:
            cdef_parts.append("\n\n".join(named_structs))

        functions = extract_functions(content)
        if functions:
            cdef_parts.append("\n".join(functions))

    backend_functions = {
        "ggml_backend_dev_count", "ggml_backend_dev_get", "ggml_backend_dev_by_name",
        "ggml_backend_dev_name", "ggml_backend_dev_description", "ggml_backend_dev_memory",
        "ggml_backend_dev_type", "ggml_backend_reg_dev_count", "ggml_backend_reg_dev_get",
        "ggml_backend_register",
    }
    for header_name in ("ggml-backend.h", "ggml-rpc.h"):
        path = headers.get(header_name)
        if path is None:
            continue
        content = preprocess_header(path.read_text(encoding="utf-8"))
        if header_name == "ggml-backend.h":
            cdef_parts.append(extract_enums_map(content, constants)["ggml_backend_dev_type"])
        if header_name == "ggml-rpc.h":
            cdef_parts.extend(re.findall(
                r"^#define\s+(?:RPC_PROTO_\w+|GGML_RPC_MAX_SERVERS)\s+\d+[^\S\n]*$",
                path.read_text(encoding="utf-8"), re.MULTILINE))
            cdef_parts.extend(extract_structs(content))
        for declaration in extract_functions(content):
            match = re.search(r"\b(ggml_\w+)\s*\(", declaration)
            if match and (match.group(1) in backend_functions or header_name == "ggml-rpc.h"):
                cdef_parts.append(declaration)

    return "\n".join(cdef_parts)


def generate_bindings_file(
    project_root: Path,
    vendor_path: Path,
    output_path: Path,
    commit_sha: Optional[str] = None,
    timestamp: Optional[str] = None,
):
    """Generate the _cffi_bindings.py file."""
    headers = find_header_files(vendor_path)

    cdef_text = generate_cdef(headers) if headers else ""

    mtmd_symbols: list[str] = []
    for header_name in ("mtmd.h", "mtmd-helper.h"):
        header_path = headers.get(header_name)
        if header_path is None:
            continue
        with open(header_path, encoding="utf-8", errors="ignore") as f:
            mtmd_content = preprocess_header(f.read())
        for declaration in extract_functions(mtmd_content):
            before = declaration.split("(", 1)[0]
            identifiers = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", before)
            if identifiers and identifiers[-1] not in mtmd_symbols:
                mtmd_symbols.append(identifiers[-1])

    if not headers:
        print("Warning: No header files found in vendor directory")
        print("Using default bindings template")

    template = '''"""
CFFI ABI bindings for llama.cpp

This module is auto-generated by scripts/gen_bindings.py
DO NOT EDIT MANUALLY - changes will be overwritten on next sync.

Generated: {timestamp}
llama.cpp commit: {commit_sha}
"""

import os
import platform
from pathlib import Path

from cffi import FFI

ffi = FFI()

_LLAMA_H_CDEF = """
{cdef_text}
"""

ffi.cdef(_LLAMA_H_CDEF)

MTMD_REQUIRED_SYMBOLS = {mtmd_required_symbols}


def _find_library():
    """Find the llama shared library."""
    lib_dir = Path(__file__).parent

    system = platform.system().lower()

    if system == "windows":
        lib_names = ["llama.dll", "libllama.dll"]
    elif system == "darwin":
        lib_names = ["libllama.dylib", "libllama.so"]
    else:
        lib_names = ["libllama.so"]

    for lib_name in lib_names:
        lib_path = lib_dir / lib_name
        if lib_path.exists():
            return str(lib_path)

    env_path = os.environ.get("LLAMA_CPP_LIB")
    if env_path and os.path.exists(env_path):
        return env_path

    search_paths = []
    if system == "linux":
        search_paths = [
            "/usr/local/lib",
            "/usr/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
        ]
    elif system == "darwin":
        search_paths = [
            "/usr/local/lib",
            "/opt/homebrew/lib",
        ]
    elif system == "windows":
        search_paths = [
            os.path.join(os.environ.get("ProgramFiles", ""), "llama.cpp", "bin"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "llama.cpp", "bin"),
        ]

    for search_path in search_paths:
        for lib_name in lib_names:
            lib_path = os.path.join(search_path, lib_name)
            if os.path.exists(lib_path):
                return lib_path

    return None


def _find_mtmd_library():
    """Find the mtmd shared library bundled with this package."""
    lib_dir = Path(__file__).parent
    system = platform.system().lower()

    if system == "windows":
        lib_names = ["mtmd.dll", "libmtmd.dll"]
    elif system == "darwin":
        lib_names = ["libmtmd.dylib", "libmtmd.so"]
    else:
        lib_names = ["libmtmd.so"]

    for lib_name in lib_names:
        lib_path = lib_dir / lib_name
        if lib_path.exists():
            return str(lib_path)

    env_path = os.environ.get("LLAMA_CPP_MTMD_LIB")
    if env_path and os.path.exists(env_path):
        return env_path

    return None


def _configure_runtime_for_library(lib_path):
    """Configure dependent-library lookup without changing global stdout behavior."""
    if platform.system().lower() == "windows":
        lib_dir = str(Path(lib_path).parent)
        from llama_cpp_py_sync._windows_runtime import retain_openmp_runtime

        retain_openmp_runtime(lib_dir)
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(lib_dir)
        except Exception:
            pass
        try:
            os.environ["PATH"] = lib_dir + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass
    elif platform.system().lower() == "darwin":
        lib_dir = Path(lib_path).parent
        icd_path = lib_dir / "MoltenVK_icd.json"
        if icd_path.exists() and not os.environ.get("VK_ICD_FILENAMES"):
            os.environ["VK_ICD_FILENAMES"] = str(icd_path)


def _load_library():
    """Load the llama shared library."""
    lib_path = _find_library()

    if lib_path is None:
        raise RuntimeError(
            "Could not find llama.cpp shared library. "
            "Please ensure the library is installed or set LLAMA_CPP_LIB environment variable."
        )

    try:
        _configure_runtime_for_library(lib_path)
        return ffi.dlopen(lib_path)
    except OSError as e:
        raise RuntimeError(f"Failed to load llama.cpp library from {{lib_path}}: {{e}}") from e


def _load_mtmd_library():
    """Load and fail closed if the bundled mtmd ABI is incomplete."""
    lib_path = _find_mtmd_library()
    if lib_path is None:
        raise RuntimeError(
            "Could not find the mtmd shared library bundled with llama.cpp. "
            "Install a multimodal-enabled wheel or set LLAMA_CPP_MTMD_LIB explicitly."
        )

    try:
        _configure_runtime_for_library(lib_path)
        lib = ffi.dlopen(lib_path)
    except OSError as e:
        raise RuntimeError(f"Failed to load mtmd from {{lib_path}}: {{e}}") from e

    missing = [name for name in MTMD_REQUIRED_SYMBOLS if not hasattr(lib, name)]
    if missing:
        raise RuntimeError(
            "Installed mtmd library is incompatible with the generated bindings; "
            "missing required symbols: " + ", ".join(missing)
        )
    return lib


_lib = None
_mtmd_lib = None
_ggml_libraries = {{}}


def _get_ggml_library(name):
    if name in _ggml_libraries:
        return _ggml_libraries[name]
    core_path = _find_library()
    if core_path is None:
        raise RuntimeError("Could not locate the llama.cpp library directory")
    directory = Path(core_path).parent
    system = platform.system().lower()
    if system == "windows":
        candidates = [directory / (name + ".dll"), directory / ("lib" + name + ".dll")]
    elif system == "darwin":
        candidates = [directory / ("lib" + name + ".dylib")]
    else:
        candidates = [directory / ("lib" + name + ".so")]
        candidates.extend(sorted(directory.glob("lib" + name + ".so.*")))
    path = next((path for path in candidates if path.is_file()), None)
    if path is None:
        raise RuntimeError("Missing bundled native library: " + name)
    _configure_runtime_for_library(str(path))
    library = ffi.dlopen(str(path))
    _ggml_libraries[name] = library
    return library


def get_backend_lib():
    """Load the backend registry library matching the selected llama library."""
    return _get_ggml_library("ggml")


def get_backend_base_lib():
    """Load the backend device API matching the selected llama library."""
    return _get_ggml_library("ggml-base")


def get_rpc_lib():
    """Load the RPC library matching the selected llama library."""
    return _get_ggml_library("ggml-rpc")


def get_lib():
    """Get the loaded llama library, loading it if necessary."""
    global _lib
    if _lib is None:
        _lib = _load_library()
    return _lib


def get_mtmd_lib():
    """Get the separately packaged mtmd library after ABI validation."""
    global _mtmd_lib
    if _mtmd_lib is None:
        # Load llama first because libmtmd links against the same in-package ABI.
        get_lib()
        _mtmd_lib = _load_mtmd_library()
    return _mtmd_lib


def get_binding_health(require_mtmd=False):
    """Return native-library health information without exposing diagnostics."""
    health = {{"llama": False, "mtmd": False, "missing_mtmd_symbols": []}}
    try:
        get_lib()
        health["llama"] = True
    except RuntimeError:
        if require_mtmd:
            raise
        return health

    try:
        get_mtmd_lib()
        health["mtmd"] = True
    except RuntimeError as exc:
        if require_mtmd:
            raise
        message = str(exc)
        if "missing required symbols:" in message:
            health["missing_mtmd_symbols"] = [
                item.strip() for item in message.split("missing required symbols:", 1)[1].split(",")
                if item.strip()
            ]
    return health


def get_ffi():
    """Get the CFFI FFI instance."""
    return ffi
'''

    timestamp = timestamp or datetime.utcnow().isoformat()
    commit_sha = commit_sha or "unknown"

    output_content = template.format(
        timestamp=timestamp,
        commit_sha=commit_sha,
        cdef_text=cdef_text,
        mtmd_required_symbols=repr(tuple(mtmd_symbols)),
    )

    output_content = "\n".join(line.rstrip() for line in output_content.splitlines()) + "\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_content)

    manifest_path = output_path.parent / "native_manifest.json"
    manifest = {
        "llama_cpp_commit": commit_sha,
        "mtmd_abi": "tools/mtmd/mtmd.h and tools/mtmd/mtmd-helper.h C API",
        "libraries": {
            "core": "libllama",
            "multimodal": "libmtmd",
            "dependencies": "libggml-*",
        },
        "backend_variants": ["cpu", "metal", "cuda", "vulkan"],
        "platform_names": {
            "linux": ["libllama.so*", "libmtmd.so*", "libggml-*.so*"],
            "macos": ["libllama*.dylib", "libmtmd*.dylib", "libggml-*.dylib"],
            "windows": ["*llama*.dll", "*mtmd*.dll", "ggml-*.dll"],
        },
        "sbom_components": [
            {"name": "llama.cpp", "license": "MIT"},
            {"name": "stb_image", "license": "Public Domain"},
            {"name": "miniaudio", "license": "Public Domain or MIT-0"},
        ],
    }
    patch_paths = sorted((project_root / "patches").glob("*.patch"))
    if patch_paths:
        import hashlib
        manifest["native_patches"] = [
            {"name": patch.stem, "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
            for patch in patch_paths
        ]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Reuse upstream's Python reference; never maintain a private phonemizer.
    helper = vendor_path / "scripts" / "chat_tts_norm.py"
    if helper.is_file():
        import hashlib
        original = helper.read_bytes().replace(b"\r\n", b"\n")
        # This alias is evaluated even with postponed annotations on Python 3.8.
        alias = b"\nSegment = tuple[int, int, int, list[tuple[int, int]]]\n"
        data = original
        if alias in original:
            imports = b"from typing import Any, Callable\n"
            if imports not in original:
                raise ValueError("Review the upstream TTS type imports for Python 3.8")
            data = original.replace(imports, b"from typing import Any, Callable, List, Tuple\n")
            data = data.replace(alias, b"\nSegment = Tuple[int, int, int, List[Tuple[int, int]]]\n")
        (output_path.parent / "_upstream_tts_norm.py").write_bytes(data)
        (output_path.parent / "tts_helper_provenance.json").write_text(json.dumps({
            "llama_cpp_commit": commit_sha, "source": "scripts/chat_tts_norm.py",
            "upstream_sha256": hashlib.sha256(original).hexdigest(),
            "sha256": hashlib.sha256(data).hexdigest(), "license": "MIT",
        }, indent=2) + "\n", encoding="utf-8")

    print(f"Generated bindings at: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate CFFI bindings from llama.cpp headers"
    )
    parser.add_argument(
        "--vendor-path",
        type=Path,
        default=None,
        help="Path to vendor/llama.cpp directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for generated bindings"
    )
    parser.add_argument(
        "--commit-sha",
        type=str,
        default=None,
        help="Commit SHA to record in generated file"
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Override generated timestamp (use existing banner to avoid diffs)"
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root directory"
    )

    args = parser.parse_args()

    project_root = args.project_root or get_project_root()
    vendor_path = args.vendor_path or (project_root / "vendor" / "llama.cpp")
    output_path = args.output or (project_root / "src" / "llama_cpp_py_sync" / "_cffi_bindings.py")

    import subprocess
    import sys
    subprocess.run([sys.executable, str(Path(__file__).with_name("apply_native_patches.py")), str(vendor_path)], check=True)

    generate_bindings_file(
        project_root=project_root,
        vendor_path=vendor_path,
        output_path=output_path,
        commit_sha=args.commit_sha,
        timestamp=args.timestamp,
    )


if __name__ == "__main__":
    main()
