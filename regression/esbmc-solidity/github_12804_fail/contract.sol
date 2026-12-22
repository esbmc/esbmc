// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint256[4] data1;
    uint256[2] data2;
    uint8[2] narrow;

    function test() public {
        data1[3] = 4;
        data1[1] = 9;
        data2[1] = 8;
        narrow[0] = 5;
        data1 = data2;
        assert(data1[1] == 8);
        assert(data1[3] == 0);
        assert(data1[2] == 1);
        data1 = narrow;
        assert(data1[0] == 5);
        assert(data1[1] == 0);
    }
}
