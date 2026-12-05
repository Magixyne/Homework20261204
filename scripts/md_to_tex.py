#!/usr/bin/env python
"""把 report/research_report.md 转成可用 XeLaTeX 编译的 .tex。

只覆盖这份报告用到的 Markdown 子集：标题、段落、无序/有序列表、管道表格、
围栏代码块、引用块、图片、行内与行间数学。中文正文交给 ctex 处理。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report" / "research_report.md"
TARGET = ROOT / "report" / "research_report.tex"

PREAMBLE = r"""% 由 scripts/md_to_tex.py 从 research_report.md 生成，请勿手工编辑。
% 编译：xelatex research_report.tex
\documentclass[UTF8, a4paper, 11pt, fontset=fandol]{ctexart}
\usepackage[margin=2.0cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,tabularx,array}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{fancyvrb}
\usepackage{fvextra}
\usepackage{caption}
\usepackage[colorlinks=true, linkcolor=blue!45!black, urlcolor=blue!45!black,
            citecolor=blue!45!black]{hyperref}
\graphicspath{{../outputs/figures/}{outputs/figures/}}
\captionsetup{font=small, labelsep=quad}
\setlist{itemsep=2pt, topsep=4pt, parsep=0pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.15}
\pagestyle{plain}
\setlength{\emergencystretch}{2.5em}
\hypersetup{pdftitle={好评返现与水军过滤：LightGBM + Isolation Forest 实战研究},
            pdfauthor={课程项目研究报告 · 集成学习方向}}
\begin{document}
"""

ENDING = r"""
\end{document}
"""

TOKEN = re.compile(
    r"(\$\$.+?\$\$|\$.+?\$|\*\*.+?\*\*|(?<!\*)\*[^*\n]+?\*(?!\*)|`[^`\n]+?`"
    r"|\[[^\]\n]+?\]\([^)\n]+?\))",
    re.S,
)
BULLET = re.compile(r"^\s*[-*]\s+")
ORDERED = re.compile(r"^\s*\d+\.\s+")


def smart_quotes(text: str) -> str:
    """把成对的 ASCII 直引号换成中文弯引号。"""
    out, opening = [], True
    for char in text:
        if char == '"':
            out.append("\u201c" if opening else "\u201d")
            opening = not opening
        else:
            out.append(char)
    return "".join(out)


def escape(text: str) -> str:
    """转义 LaTeX 保留字符（数学片段不会走到这里）。"""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    text = text.replace(r"\|", "\x00")
    text = smart_quotes(text)
    escaped = "".join(replacements.get(char, char) for char in text)
    return escaped.replace("\x00", "|")


def inline(text: str) -> str:
    """把一段行内 Markdown 转成 LaTeX。"""
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("$$") and part.endswith("$$"):
            out.append(part)
        elif part.startswith("$") and part.endswith("$"):
            out.append(part)
        elif part.startswith("**") and part.endswith("**"):
            out.append(r"\textbf{" + inline(part[2:-2]) + "}")
        elif part.startswith("`") and part.endswith("`"):
            out.append(r"\texttt{" + escape(part[1:-1]) + "}")
        elif part.startswith("[") and "](" in part:
            label, url = re.fullmatch(r"\[(.*?)\]\((.*?)\)", part).groups()
            if url.startswith("http"):
                out.append(r"\href{" + url + "}{" + inline(label) + "}")
            else:
                out.append(inline(label) + r"（\texttt{" + escape(url) + "}）")
        elif part.startswith("*") and part.endswith("*"):
            out.append(r"\emph{" + inline(part[1:-1]) + "}")
        else:
            out.append(escape(part))
    return "".join(out)


def parse(lines):
    """把 Markdown 行拆成块。"""
    blocks, index = [], 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            language = line[3:].strip()
            index += 1
            code = []
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            index += 1
            blocks.append(("code", language, code))
        elif line.lstrip().startswith("$$"):
            math = []
            while index < len(lines):
                chunk = lines[index].strip()
                index += 1
                math.append(chunk)
                if chunk.endswith("$$") and (len(math) > 1 or chunk != "$$"):
                    break
            blocks.append(("math", math))
        elif line.lstrip().startswith("!["):
            blocks.append(("image", line.strip()))
            index += 1
        elif line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                rows.append(lines[index])
                index += 1
            blocks.append(("table", rows))
        elif line.startswith("#"):
            blocks.append(("heading", line.strip()))
            index += 1
        elif line.startswith(">"):
            quote = []
            while index < len(lines) and lines[index].startswith(">"):
                quote.append(lines[index].lstrip(">").strip())
                index += 1
            blocks.append(("quote", quote))
        elif BULLET.match(line):
            items = []
            while index < len(lines) and BULLET.match(lines[index]):
                items.append(BULLET.sub("", lines[index]).strip())
                index += 1
            blocks.append(("ul", items))
        elif ORDERED.match(line):
            items = []
            while index < len(lines) and ORDERED.match(lines[index]):
                items.append(ORDERED.sub("", lines[index]).strip())
                index += 1
            blocks.append(("ol", items))
        elif line.strip() in ("---", "***"):
            blocks.append(("hr",))
            index += 1
        else:
            if not line.strip():
                index += 1
                continue
            paragraph = []
            while index < len(lines) and lines[index].strip():
                current = lines[index]
                if current.startswith(("```", "|", "#", ">", "$$")):
                    break
                if BULLET.match(current) or ORDERED.match(current):
                    break
                paragraph.append(current.strip())
                index += 1
            if paragraph:
                blocks.append(("p", " ".join(paragraph)))
    return blocks


def split_row(row: str):
    """按未转义的竖线切分表格行。"""
    cells = re.split(r"(?<!\\)\|", row.strip().strip("|"))
    return [cell.strip() for cell in cells]


def display_width(text: str) -> int:
    """中文按两个字符宽估算。"""
    return sum(2 if ord(char) > 127 else 1 for char in text)


def table_columns(rows):
    """猜每一列的排版方式：数字右对齐，短文本左对齐，长文本占满剩余宽度。"""
    numeric_cell = re.compile(r"^[<>~±]*-?\d+(?:\.\d+)?(?:\s*±\s*\d+(?:\.\d+)?)?\s*%?$")
    body = [split_row(row) for row in rows if not set(row) <= set("|-: ")]
    widths = []
    for column in range(max(len(row) for row in body)):
        cells = [row[column] for row in body if len(row) > column]
        numeric = sum(bool(numeric_cell.fullmatch(cell)) for cell in cells)
        if cells and numeric >= 0.6 * len(cells):
            widths.append("r")
        elif cells and max(display_width(cell) for cell in cells) <= 14:
            widths.append("l")
        else:
            widths.append("X")
    if "X" not in widths:
        widths[max(range(len(widths)), key=lambda column: len(body[0][column]))] = "X"
    # 列太多的表（例如 5 折的 “0.9939 ± 0.0075”）硬排会超出版心，
    # 让较宽的几列改成可伸缩的 X。
    widths_of = [[display_width(row[column]) for row in body if len(row) > column]
                 for column in range(len(widths))]
    wide_numbers = any(max(values, default=0) > 11 for values in widths_of)
    if wide_numbers:
        # “0.9521 ± 0.0127” 这种单元格两行居中排比强行压一行好看
        return ["l"] + ["X"] * (len(widths) - 1), True
    total = sum(max(values, default=0) for values in widths_of)
    while total > 95:
        candidates = [i for i, w in enumerate(widths) if w != "X" and max(widths_of[i], default=0) > 8]
        if not candidates:
            break
        widest = max(candidates, key=lambda i: max(widths_of[i], default=0))
        widths[widest] = "X"
        total = sum(max(values, default=0) if widths[i] != "X" else 10 for i, values in enumerate(widths_of))
    return widths, False


def render_math(block):
    body = "\n".join(block[1]).strip()
    if body.startswith("$$") and body.endswith("$$"):
        body = body[2:-2]
    body = "\n".join(line for line in body.splitlines() if line.strip())
    return "\\[\n" + body + "\n\\]"


def render_table(rows):
    parsed = [split_row(row) for row in rows]
    body = [row for row in parsed if not set("".join(row)) <= set("|-: ")]
    header, body = body[0], body[1:]
    widths, wide_numbers = table_columns(rows)
    if wide_numbers:
        # “0.9521 ± 0.0127” 这类七列表：用 tabularx 均分列宽，字号降一档
        spec = "l" + "X" * (len(widths) - 1)
        begin = "{\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{tabularx}{\\textwidth}{" + spec + "}"
        out = [begin, r"\toprule",
               " & ".join(r"\textbf{" + inline(cell) + "}" for cell in header) + r" \\",
               r"\midrule"]
        for row in body:
            cells = [inline(cell) for cell in row] + [""] * (len(widths) - len(row))
            out.append(" & ".join(cells) + r" \\")
        out += [r"\bottomrule", r"\end{tabularx}}"]
        return "\n".join(out)
    if False:
        natural = "l" + "r" * (len(widths) - 1)
        lines = [r"{\footnotesize\begin{center}", r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
                 r"\begin{tabular}{" + natural + "}", r"\toprule",
                 " & ".join(r"\textbf{" + inline(cell) + "}" for cell in header) + r" \\", r"\midrule"]
        for row in body:
            cells = [inline(cell) for cell in row] + [""] * (len(widths) - len(row))
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}}"]
        return "\n".join(lines)
    column_spec = "".join(widths)
    if "X" in column_spec:
        begin, end = r"{\small\begin{tabularx}{\textwidth}{" + column_spec + "}", r"\end{tabularx}}"
    else:
        begin, end = r"{\small\begin{center}\begin{tabular}{" + column_spec + "}", r"\end{tabular}\end{center}}"
    out = [begin, r"\toprule",
           " & ".join(r"\textbf{" + inline(cell) + "}" for cell in header) + r" \\",
           r"\midrule"]
    for row in body:
        cells = [inline(cell) for cell in row] + [""] * (len(widths) - len(row))
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", end]
    return "\n".join(out)


def render(block):
    kind = block[0]
    if kind == "p":
        return inline(block[1])
    if kind == "image":
        return figure(block[1]) or inline(block[1])
    if kind == "heading":
        level = len(block[1]) - len(block[1].lstrip("#"))
        text = block[1].lstrip("#").strip()
        # 保留 Markdown 里的手写编号（正文的 §3.1、表 8 都按这套编号引用），
        # 所以用带星号的标题，再手工登记目录和页眉。
        kind = {2: "section", 3: "subsection", 4: "subsubsection"}.get(level, "subsubsection")
        rendered = inline(text)
        entry = f"\\addcontentsline{{toc}}{{{kind}}}{{{rendered}}}"
        return f"\\{kind}*{{{rendered}}}\n{entry}"
    if kind == "ul":
        return "\\begin{itemize}\n" + "\n".join(r"\item " + inline(item) for item in block[1]) + "\n\\end{itemize}"
    if kind == "ol":
        start = block[2] if len(block) > 2 else 1
        option = "" if start == 1 else f"[start={start}]"
        return ("\\begin{enumerate}" + option + "\n"
                + "\n".join(r"\item " + inline(item) for item in block[1])
                + "\n\\end{enumerate}")
    if kind == "quote":
        body = " \\\\ ".join(inline(line) for line in block[1] if line)
        return "\\begin{quote}\n" + body + "\n\\end{quote}"
    if kind == "code":
        body = "\n".join(block[2])
        return ("\\begin{Verbatim}[fontsize=\\footnotesize, frame=single, numbers=left,\n"
            "  xleftmargin=2em, breaklines=true, breakanywhere=true]\n" + body + "\n\\end{Verbatim}")
    if kind == "math":
        return render_math(block)
    if kind == "table":
        return render_table(block[1])
    if kind == "hr":
        return "\\medskip\\hrule\\medskip"
    return ""


def figure(text):
    """图片就地排版，不浮动（否则会和正文引用处隔出大片空白）。"""
    match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", text.strip())
    if not match:
        return None
    caption, path = match.groups()
    return ("\\begin{center}\n"
            f"\\includegraphics[width=0.92\\textwidth]{{{Path(path).name}}}\n"
            "\\end{center}")


def main() -> None:
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    blocks = parse(lines)
    title = next((block[1].lstrip("#").strip() for block in blocks if block[0] == "heading"), "研究报告")
    author = next((block[1][0] for block in blocks if block[0] == "quote"), "")
    body = []
    skip_next_quote = True
    for block in blocks:
        if block[0] == "heading" and block[1].lstrip("#").strip() == title:
            continue
        if block[0] == "quote" and skip_next_quote:
            skip_next_quote = False
            continue
        skip_next_quote = False
        if block[0] == "p":
            picture = figure(block[1])
            body.append(picture if picture else render(block))
        elif block[0] == "ol":
            # 代码块把有序列表切成两段时，接着上一段继续编号
            previous = [item for item in body if item.strip()]
            if len(previous) >= 2 and previous[-1].startswith("\\begin{Verbatim}") \
                    and previous[-2].lstrip().startswith("\\begin{enumerate}"):
                count = previous[-2].count("\\item ")
                block = (block[0], block[1], count + 1)
            body.append(render(block))
        else:
            body.append(render(block))
    document = (PREAMBLE
                + f"\\title{{{inline(title)}}}\n\\author{{{inline(author)}}}\n\\date{{}}\n"
                + "\\maketitle\n\\tableofcontents\n\n"
                + "\n\n".join(part for part in body if part)
                + ENDING)
    TARGET.write_text(document, encoding="utf-8")
    print(f"{SOURCE.relative_to(ROOT)} -> {TARGET.relative_to(ROOT)} ({len(document)} bytes)")


if __name__ == "__main__":
    main()
