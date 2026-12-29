// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test() public pure {
        bytes1 b = hex"ff";
        bytes2 c = "\xef\x01";
        assert(b == 0xff);
        assert(c == 0xef01);
    }
}
