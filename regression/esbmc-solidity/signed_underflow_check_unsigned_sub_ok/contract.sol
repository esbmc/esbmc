// SPDX-License-Identifier: MIT
// The signed flag does not check an unsigned subtraction; the revert in
// Solidity >=0.8 is an assumption, not a claim.
pragma solidity ^0.8.0;

contract C {
    function g(uint8 a, uint8 b) public pure returns (uint8) {
        uint8 c = a - b;
        return c;
    }
}
