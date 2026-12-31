// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test(bytes1 y) public pure {
        bytes memory d = new bytes(1);
        assert(uint8(d[0]) == 0);
        uint8 z = uint8(y);
        uint16 w = uint16(uint8(bytes1(0x12))) + 1;
        assert(z <= 255);
        assert(w == 0x13);
    }
}
