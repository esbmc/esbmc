// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function f() internal returns (bool, bytes memory) {
        return address(this).call("");
    }

    function test() public {
        (bool ok, bytes memory data) = f();
        assert(data.length >= 0);
        assert(ok || !ok);
    }
}
