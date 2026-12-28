use std::fmt;

struct I;
impl fmt::Debug for I {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        map.entry(&1u8, &2u8).finish()?;
        map.entry(&3u8, &4u8).finish()
    }
}
struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entry(&I, &I).finish()
    }
}
fn main() {
    let s = format!("{M:#?}");
    let inner = "{\n        1: 2,\n    }    3: 4,\n    }";
    let rest = s
        .strip_prefix("{\n    ")
        .and_then(|s| s.strip_prefix(inner));
    let rest = rest.and_then(|s| s.strip_prefix(": "));
    assert!(rest.and_then(|s| s.strip_prefix(inner)) == Some(",\n    }"));
}
