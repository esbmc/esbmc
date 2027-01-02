// SPDX-License-Identifier: MIT
// a - b below the int256 minimum reverts in Solidity >=0.8, and the
// underflow-only check reports it.
pragma solidity ^0.8.0;

contract C {
    function g(int256 a, int256 b) public pure returns (int256) {
        int256 c = a - b;
        return c;
    }
}
