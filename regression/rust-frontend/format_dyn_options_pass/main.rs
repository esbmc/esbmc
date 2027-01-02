use std::fmt::{Display, LowerHex};

fn main() {
    let text: &dyn Display = &"ab";
    assert!(format!("<{text:>4}>") == "<  ab>");
    let number: &dyn LowerHex = &10u8;
    let text = format!("<{number:#06x}>");
    assert!(text == "<0x000a>");
}
