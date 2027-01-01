// The search is never `Every`, so the loop of that arm never runs.
enum Search {
    Every { step: usize },
    Byte { at: usize },
}

fn run(search: &mut Search, text: &[u8; 3]) -> usize {
    let mut found = 0;
    for _ in 0..3 {
        match search {
            Search::Every { step } => {
                let mut i = 0;
                while text[i % 3] != 0 {
                    i += *step;
                    found = i;
                }
            }
            Search::Byte { at } => {
                if text[*at % 3] == b'a' {
                    found += 1;
                }
                *at += 1;
            }
        }
    }
    found
}

fn main() {
    let text = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let start = esbmc::any_usize();
    esbmc::assume(start <= 1);
    let mut search = Search::Byte { at: start };
    assert!(run(&mut search, &text) <= 3);
}
