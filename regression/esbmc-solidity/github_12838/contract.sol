// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint constant N = 2 * 2;
    uint[2**3] ids;

    function test() public view {
        uint[N] memory x;
        uint[N * 2 + 1] memory y;
        assert(x.length == 4 && y.length == 9);
        assert(y[8] == 0);
        assert(ids.length == 8);
    }
}
