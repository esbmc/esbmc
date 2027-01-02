// SPDX-License-Identifier: MIT
// a - b below zero wraps in unchecked arithmetic; in Solidity >=0.8 it
// reverts, and the unsigned underflow-only check reports it.
pragma solidity ^0.8.0;

contract C {
    function g(uint8 a, uint8 b) public pure returns (uint8) {
        uint8 c = a - b;
        return c;
    }
}
