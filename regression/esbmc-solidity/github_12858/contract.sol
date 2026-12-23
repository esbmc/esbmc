// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test() public pure {
        uint32 x = 0x1234_ab;
        bytes2 b = 0x12_34;
        assert(b == 0x1234);
        assert(x == 0x1234ab);
    }
}
