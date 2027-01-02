// SPDX-License-Identifier: MIT
// #12871: an unchecked uint8 wraps at 8 bits, not after promotion to int.
pragma solidity ^0.8.0;
contract C {
    function add(uint8 a) public pure { unchecked { assert(a + 1 != 0); } }
    function sub(uint8 a) public pure { unchecked { assert(a - 1 != 255); } }
}
