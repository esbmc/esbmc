//! Compares the classes of `classes.rs` with std's methods, for every `char`.
//! Link it with the runtime:
//!
//!     rustc --edition=2021 -O --crate-name esbmc --crate-type rlib \
//!       src/rust-frontend/runtime.rs --out-dir build/oracle
//!     rustc --edition=2021 -O --extern esbmc=build/oracle/libesbmc.rlib \
//!       regression/rust-frontend/oracle/char_classes.rs -o build/oracle/char_classes
//!     build/oracle/char_classes
//!
//! With the argument `tables` it writes the tables of std instead, for `classes.rs`.

use esbmc::unicode;

type Class = (&'static str, fn(char) -> bool, fn(char) -> bool);

// core looks up only characters after the last ASCII one.
const FIRST: char = '\u{80}';
const CLASSES: [Class; 4] = [
    ("alphabetic", char::is_alphabetic, unicode::alphabetic),
    ("numeric", char::is_numeric, unicode::numeric),
    ("lowercase", char::is_lowercase, unicode::lowercase),
    ("uppercase", char::is_uppercase, unicode::uppercase),
];

fn ranges(class: fn(char) -> bool) -> Vec<(u32, u32, u32)> {
    let mut ranges: Vec<(u32, u32, u32)> = Vec::new();
    for c in (FIRST..=char::MAX).filter(|&c| class(c)).map(u32::from) {
        match ranges.last_mut() {
            Some((_, last, 1)) if *last + 1 == c => *last = c,
            Some((first, last, step)) if *last + 2 == c && (*step == 2 || first == last) => {
                (*last, *step) = (c, 2);
            }
            _ => ranges.push((c, c, 1)),
        }
    }
    ranges
}

fn write_ranges(ranges: &[(u32, u32, u32)], of_step: u32) {
    let mut line = String::from("   ");
    for &(first, last, _) in ranges.iter().filter(|&&(_, _, step)| step == of_step) {
        let range = format!(" {first:#x} {last:#x},");
        if line.len() + range.len() > 100 {
            println!("{line}");
            line.truncate(3);
        }
        line += &range;
    }
    println!("{}", line.trim_end());
}

fn write_tables() {
    for (name, class, _) in CLASSES {
        let ranges = ranges(class);
        println!("#[rustfmt::skip]\nclass! {{ {name}:");
        write_ranges(&ranges, 1);
        println!("    every second:");
        write_ranges(&ranges, 2);
        println!("}}");
    }
}

fn main() {
    if std::env::args()
        .nth(1)
        .is_some_and(|argument| argument == "tables")
    {
        return write_tables();
    }
    for (name, class, model) in CLASSES {
        for c in FIRST..=char::MAX {
            assert_eq!(model(c), class(c), "{name} {c:?}");
        }
        println!("{name}: {} characters agree", (FIRST..=char::MAX).count());
    }
}
