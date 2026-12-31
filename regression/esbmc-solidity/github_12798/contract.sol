// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {}

contract H {
    function check() public {
        C a = new C();
        C b = new C();
        C c = new C();
        assert(address(a) != address(b));
        assert(address(a) != address(c));
        assert(address(b) != address(c));
    }
}
