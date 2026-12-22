// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    enum E { A, B, C, D }

    function test() public pure {
        assert(uint(type(E).min) == 0);
        assert(uint(type(E).max) == 99);
    }
}
