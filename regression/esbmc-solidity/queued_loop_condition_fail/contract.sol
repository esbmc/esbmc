// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    constructor() {
        bytes2 b = 0x0001;
        uint i;
        while (b < bytes2(0x0003)) { b = bytes2(uint16(b) + 1); i++; }
        assert(i == 2);
        i = 0;
        do { i++; if (i == 1) continue; } while (bytes1(uint8(i)) != 0x03);
        assert(i == 3);
        for (i = 0; bytes1(uint8(i)) < 0x02; i++) { if (i == 0) continue; }
        assert(i != 2);
    }
}
