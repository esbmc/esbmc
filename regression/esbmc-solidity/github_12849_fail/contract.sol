// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    modifier m(bool skip) {
        if (skip) return;
        _;
        return;
    }

    function f(bool skip) internal m(skip) returns (uint) { return 42; }

    function test() public {
        assert(f(false) == 42);
        assert(f(true) == 42);
    }
}
