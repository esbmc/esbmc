---
title: Java and Kotlin
weight: 125
---

ESBMC verifies Kotlin and Java programs through Jimple, the intermediate
representation of the [Soot](https://soot-oss.github.io/soot/) framework
([ESBMC-Jimple, ISSTA 2022](https://doi.org/10.1145/3533767.3543294)). ESBMC
does not read `.kt`, `.java` or `.class` files: its input is Jimple converted to
JSON, in a file whose name ends in `.jimple`.

## Building

The Jimple frontend is off by default. Build ESBMC with
`-DENABLE_JIMPLE_FRONTEND=On` (see the [Build Guide](/docs/development/building)).
Without it, ESBMC stops on a `.jimple` file with
`ERROR: frontend for Jimple was not built on this version of ESBMC`.

## Producing the input

The JSON comes from [jimple2json](https://github.com/rafaelsamenezes/jimple2json),
a separate Haskell tool. For a Kotlin file `Original.kt` the steps, from that
tool's README, are:

```sh
kotlinc -include-runtime -d output.jar Original.kt
jar xf output.jar
java -cp soot-4.3.0-jar-with-dependencies.jar soot.Main -cp . -pp -f jimple \
  OriginalKt -write-local-annotations -p jb use-original-names:true \
  -keep-line-number -print-tags-in-output
stack exec jimple-exe sootOutput/OriginalKt.jimple
```

Kotlin puts the top-level functions of `Original.kt` in a class named
`OriginalKt`, which is the class Soot is given. For Java, compile with `javac`
and pass Soot the class name. jimple2json writes its result next to its input,
as `OriginalKt.jimple.json`. ESBMC picks the frontend by file extension, so
rename that file to end in `.jimple`; ESBMC rejects a `.json` file with
`failed to figure out type of file`.

## Running

```kotlin
fun fourty_two(): Int
{
    return 41;
}
fun main() {
    val number = fourty_two();
    assert(number == 42);
}
```

```sh
esbmc main.jimple
```

ESBMC verifies the program from its `main` function. A Kotlin `assert`
that fails throws an `AssertionError`, and ESBMC reports the throw:

```
Violated property:
  file OriginalKt.jimple function main_0
  throw with no active exception
  c:@__ESBMC_exc_typeid != 0
```

With `return 42;` the result is `VERIFICATION SUCCESSFUL`. Locations name the
class rather than the input file, and the property table gives `line 0`.

## What is covered

The tests in `regression/jimple` cover integer arithmetic, comparisons and
casts, branches and loops, calls to static and virtual methods, one- and
two-dimensional arrays (`IntArray`, `newarray`, `lengthof`), sorting an array,
and Kotlin's `assert`. The original Kotlin source of each `kt-*` test is its
`original.kt`.

A call to a method of `org.sosy_lab.sv_benchmarks.Verifier`, the class
SV-COMP's Java tasks use for their inputs, gives a nondeterministic value.
Calls into `kotlin.jvm.internal.Intrinsics` and `java.lang.Runtime` are
dropped, as are call statements into `java.lang.Object`, `java.util.Random`,
`java.lang.String` and `java.lang.AssertionError`.
