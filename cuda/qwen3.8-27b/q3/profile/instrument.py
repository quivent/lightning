"""Generate the instrumented Qwen CUDA source from its uninstrumented source directory."""

from pathlib import Path
import sys

c, dst = map(Path, sys.argv[1:])
s = (c / "turn.cu").read_text()


def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


sub(
    "    while (pos < end) {",
    """    unsigned long long stamp;
    auto mark = [&](unsigned slot) {
        if (!g && !tid) {
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            ((unsigned long long *)(stats + 8))[slot] += now - stamp;
            stamp = now;
        }
    };
    if (!g && !tid) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp));
    while (pos < end) {
        mark(0);""",
)
sub(
    "            if (!full) {",
    "            if (!draft) mark(0);\n            if (!full) {",
)
sub(
    "                WAIT();\n                for (uint i = g * 1024",
    "                WAIT();\n                mark(1);\n                for (uint i = g * 1024",
)
sub(
    "                WAIT();\n                ROWS(job, 3u * 28u)",
    "                WAIT();\n                if (!draft) mark(1);\n                ROWS(job, 3u * 28u)",
)
sub(
    "            ROWS(r, hidden) put(a, r, project(Out",
    "            if (!draft) mark(2);\n            ROWS(r, hidden) put(a, r, project(Out",
)
sub(
    "            norm(x, h, sw(PostNorm)",
    "            if (!draft) mark(3);\n            norm(x, h, sw(PostNorm)",
)
sub(
    "            ROWS(r, hidden) put(down",
    "            if (!draft) mark(4);\n            ROWS(r, hidden) put(down",
)
sub(
    "        };\n        for (uint l = 0;",
    "            if (!draft) mark(5);\n        };\n        for (uint l = 0;",
)
sub(
    "        if (pos + 3 >= length)",
    "        if (!tid && !g && pos + 3 >= length) ++stats[2];\n        if (pos + 3 >= length)",
)
sub(
    "        WAIT();\n        if (!tid) {\n            uint n = 0",
    "        WAIT();\n        mark(6);\n        if (!tid) {\n            uint n = 0",
)
sub(
    "#ifdef QWEN_NATIVE_MTP\n        if (guessing",
    "        mark(0);\n#ifdef QWEN_NATIVE_MTP\n        if (guessing",
)
sub("        pos += advance;", "        mark(7);\n        pos += advance;")
dst.write_text(s)
