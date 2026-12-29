// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint8[2] data;

    function test(bool c) public {
        uint8[2] memory x;
        uint8[2] memory y;
        y[0] = 3;
        data = c ? x : y;
        assert(data[0] == (c ? 0 : 3));
    }
}
