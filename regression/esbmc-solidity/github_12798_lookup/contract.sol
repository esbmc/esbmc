// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {}

contract H {
    function check() public {
        new C();
        C b = new C();
        new C();
        address p = address(b);
        assert(p.balance == address(b).balance);
    }
}
