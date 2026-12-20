#!/usr/bin/env python3
"""Generate the s9785 probe of docs/roadmap/goto-symex-verification-plan.md
section 16.6: stores through an integer-derived pointer into a struct of M
members (#9785), so symex and solver times can be compared across runs.

  scripts/perf/s9785_probe.py --members 128 --kind int > s9785_int_128_8.c
  esbmc s9785_int_128_8.c --no-pointer-check --no-bounds-check \\
      --no-align-check --no-slice --unwind 1 --smt-formula-only

--kind int has `unsigned int` members; --kind arr has `unsigned int[2]`
members. The final read is at a nondet member, and the assertion is
`r != 0x12345678u || nondet_int()`, so it is not provable from the stores
alone.
"""

import argparse


def generate(members, stores, kind):
    if kind == "int":
        fields = "".join(f"  unsigned int m{k};\n" for k in range(members))
    else:
        fields = "".join(f"  unsigned int m{k}[2];\n" for k in range(members))
    width = 4 if kind == "int" else 8
    lines = [
        "#include <stdint.h>",
        "",
        "int nondet_int();",
        "unsigned int nondet_uint();",
        "",
        f"struct port\n{{\n{fields}}};",
        "",
        "static struct port ports[1];",
        "",
        "int main()",
        "{",
        "  int i = nondet_int();",
        "  __ESBMC_assume(i <= 0);",
        "  unsigned long base = (unsigned long)ports + i * sizeof(struct port);",
        "  unsigned int s = nondet_uint();",
    ]
    for _ in range(stores):
        lines.append(f"  *((unsigned int *)(base + 4 * (1 + s % {members - 1}))) = s;")
    lines += [
        f"  unsigned int k = nondet_uint() % {members};",
        "  unsigned int r = *((unsigned int *)((unsigned long)ports + "
        f"k * {width}));",
        "  __ESBMC_assert(r != 0x12345678u || nondet_int(), \"read\");",
        "  return 0;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--members", type=int, required=True)
    p.add_argument("--stores", type=int, default=8)
    p.add_argument("--kind", choices=("int", "arr"), default="int")
    args = p.parse_args()
    if args.members < 2:
        p.error("--members must be at least 2")
    print(generate(args.members, args.stores, args.kind), end="")


if __name__ == "__main__":
    main()
