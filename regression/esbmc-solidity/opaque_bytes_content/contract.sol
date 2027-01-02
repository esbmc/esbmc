// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test() public {
        bytes memory b = msg.data;
        (bool ok, bytes memory d) = address(1).call("");
        if (b.length == 1) assert(uint8(b[0]) <= 255);
        if (ok && b.length == 1) { assert(d.length >= 0); }
    }
}
