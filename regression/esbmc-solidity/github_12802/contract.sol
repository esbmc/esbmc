// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    constructor() {
        bytes memory b = abi.encode(uint256(0x0102));
        bytes memory p = abi.encodePacked(uint16(0x0304), true);
        assert(p.length == 3);
        assert(b.length == 32);
        assert(b[30] == 0x01);
        assert(b[31] == 0x02);
    }
}
