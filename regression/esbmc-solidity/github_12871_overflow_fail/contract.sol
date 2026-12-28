// SPDX-License-Identifier: MIT
// #12871: the overflow is reported, and the assertion after it is not reached.
pragma solidity ^0.8.0;
contract C {
    function f(uint8 a) public pure {
        uint8 b = a + 1;
        assert(b > a);
    }
}
