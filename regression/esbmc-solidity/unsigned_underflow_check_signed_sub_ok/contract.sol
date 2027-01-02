// SPDX-License-Identifier: MIT
// The unsigned flag does not check a signed subtraction; the revert in
// Solidity >=0.8 is an assumption, not a claim.
pragma solidity ^0.8.0;

contract C {
    function g(int256 a, int256 b) public pure returns (int256) {
        int256 c = a - b;
        return c;
    }
}
