// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function g(uint[3] memory a) external pure { a[0] = 1; }

    function test() public view {
        uint[3] memory a;
        this.g(a);
        assert(a[0] == 0);
    }
}
