//! Compares the classes and case mappings of `classes.rs` with std's methods, for every `char`.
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

type Mapping = (&'static str, fn(char) -> [char; 3], fn(char) -> [char; 3]);

const MAPPINGS: [Mapping; 2] = [
    ("to_lower", |c| mapped(c.to_lowercase()), unicode::to_lower),
    ("to_upper", |c| mapped(c.to_uppercase()), unicode::to_upper),
];

// As core's tables have it: followed by `\0` if it is shorter.
fn mapped(characters: impl Iterator<Item = char>) -> [char; 3] {
    let mut all = ['\0'; 3];
    for (i, c) in characters.enumerate() {
        all[i] = c;
    }
    all
}

// First, last, step and what the characters have in common.
type Range<T> = (u32, u32, u32, T);

fn ranges<T: PartialEq>(characters: impl Iterator<Item = (char, T)>) -> Vec<Range<T>> {
    let mut ranges: Vec<Range<T>> = Vec::new();
    for (c, common) in characters.map(|(c, common)| (u32::from(c), common)) {
        match ranges.last_mut() {
            Some((_, last, 1, of)) if *last + 1 == c && *of == common => *last = c,
            Some((first, last, step, of))
                if *last + 2 == c && (*step == 2 || first == last) && *of == common =>
            {
                (*last, *step) = (c, 2);
            }
            _ => ranges.push((c, c, 1, common)),
        }
    }
    ranges
}

// The offset of the first character, and the other two.
fn mapping_ranges(mapping: fn(char) -> [char; 3]) -> Vec<Range<(i32, char, char)>> {
    let changed = ('\0'..=char::MAX).filter(|&c| mapping(c) != [c, '\0', '\0']);
    ranges(changed.map(|c| {
        let [first, second, third] = mapping(c);
        (c, (first as i32 - c as i32, second, third))
    }))
}

fn write_ranges<T>(ranges: &[Range<T>], listed: impl Fn(u32, &T) -> Option<String>) {
    let mut line = String::from("   ");
    for (first, last, step, common) in ranges {
        let Some(rest) = listed(*step, common) else {
            continue;
        };
        let range = format!(" {first:#x} {last:#x}{rest},");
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
        let ranges = ranges((FIRST..=char::MAX).filter(|&c| class(c)).map(|c| (c, ())));
        let of_step = |wanted| move |step, _: &()| (step == wanted).then(String::new);
        println!("#[rustfmt::skip]\nclass! {{ {name}:");
        write_ranges(&ranges, of_step(1));
        println!("    every second:");
        write_ranges(&ranges, of_step(2));
        println!("}}");
    }
    for (name, mapping, _) in MAPPINGS {
        let ranges = mapping_ranges(mapping);
        let of_step = |wanted| {
            move |step, &(offset, second, _): &(i32, char, char)| {
                (step == wanted && second == '\0').then(|| format!(" {offset}"))
            }
        };
        println!("#[rustfmt::skip]\nmapping! {{ {name}:");
        write_ranges(&ranges, of_step(1));
        println!("    every second:");
        write_ranges(&ranges, of_step(2));
        println!("    to several:");
        write_ranges(&ranges, |_, &(offset, second, third)| {
            let rest = [second, third].map(char::escape_unicode);
            (second != '\0').then(|| format!(" {offset} '{}' '{}'", rest[0], rest[1]))
        });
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
    for (name, mapping, model) in MAPPINGS {
        for c in '\0'..=char::MAX {
            assert_eq!(model(c), mapping(c), "{name} {c:?}");
        }
        println!("{name}: {} characters agree", ('\0'..=char::MAX).count());
    }
}
